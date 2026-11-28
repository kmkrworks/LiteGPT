"""Write the "Compute: time, throughput and memory" section of docs/training.md from the run records. Nothing is typed by hand.

    python -m scripts.training_stats            # rewrites the section between its markers
    python -m scripts.training_stats --check    # exit 1 if the committed section differs from a fresh build

Wall-clock: from each training run's first `start` event to its last metric row. "Active" adds up the gaps between metric rows
(logged every 10 steps) and leaves out any gap over 20 minutes, which only happens when a laptop run was stopped and resumed;
evaluations and checkpoint saves inside a run are counted. MFU: training FLOPs per token from LiteGPT.flops_per_token
(6N plus the attention term; "full" is the PaLM convention, "causal" halves the attention term) times the median throughput of
the logged training steps, against the bf16 matmul ceiling measured on the same GPU. The A100's datasheet figure (312 TFLOPS
dense bf16) is shown for reference.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "runs"
DOC = ROOT / "docs" / "training.md"
BEGIN, END = "<!-- compute:begin -->", "<!-- compute:end -->"
GAP_S = 20 * 60
A100_DATASHEET_TFLOPS = 312.0
GIB = 2 ** 30
LAPTOP_VRAM_BYTES = 16376 * 2 ** 20      # RTX 4090 Laptop GPU, as nvidia-smi reports it
PRETRAIN = "20261101T142254Z-train-m3-673cd85"

STAGES = [  # (label, hardware, run-name pattern)
    ("Design ladder and its learning-rate sweep (proxy models)", "RTX 4090 Laptop", r"-train-ladder-(?!smoke)"),
    ("Learning-rate sweep and RoPE test at full V2 size", "RTX 4090 Laptop", r"-train-m3lr-(?!smoke)|-train-m3-phase-test-"),
    ("Pretraining, 10.0B tokens", "A100 PCIe 40 GB", re.escape(PRETRAIN)),
    ("Chat fine-tuning, with its sweep and checks", "A100 PCIe 40 GB", r"-train-m4-(sft|speedcheck|final-pass)"),
    ("Text-to-data comparison fine-tunes, all four models", "A100 PCIe 40 GB", r"-train-m4-(t2d|billsum)-"),
]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def run_dirs(pattern: str) -> list[Path]:
    return sorted(p for p in RUNS.iterdir() if p.is_dir() and re.search(pattern, p.name) and (p / "metrics.jsonl").exists())


def timing(d: Path) -> dict:
    rows = [r for r in jl(d / "metrics.jsonl") if "t" in r]
    starts = [e["t"] for e in jl(d / "events.jsonl") if e.get("event") == "start"]
    ts = sorted(([starts[0]] if starts else []) + [r["t"] for r in rows])
    active = sum(b - a for a, b in zip(ts, ts[1:]) if b - a <= GAP_S)
    return {"elapsed_s": ts[-1] - ts[0] if len(ts) > 1 else 0.0, "active_s": active, "tokens": max((r.get("tokens", 0) for r in rows), default=0)}


def flops_per_token(seq_len: int) -> tuple[float, float]:
    import torch

    from litegpt.config import get_config
    from litegpt.model import LiteGPT
    with torch.device("meta"):
        m = LiteGPT(get_config("litegpt-v2-28l", block_size=max(seq_len, 2048)))
    return m.flops_per_token(seq_len, "full"), m.flops_per_token(seq_len, "causal")


def ceiling(pattern: str, key: str) -> float:
    d = sorted(p for p in RUNS.iterdir() if re.search(pattern, p.name))[-1]
    return load(next((d / "bench").glob("*.json")))[key]["tflops"]


def clock() -> float:
    return load(RUNS / PRETRAIN / "train_summary.json")["telemetry"]["sm_clock_mhz_mean_busy"]


def throughput_rows() -> list[dict]:
    a100 = ceiling(r"-bench-tune-throughput-", "ceiling")
    laptop = ceiling(r"-bench-train_mem-m0-", "matmul_ceiling")
    pre = jl(RUNS / PRETRAIN / "metrics.jsonl")
    ext = next(e["step"] for e in jl(RUNS / PRETRAIN / "events.jsonl") if e.get("event") == "context_extension")
    sweep = [r for d in run_dirs(r"-train-m3lr-(?!smoke|theta)") for r in jl(d / "metrics.jsonl") if "tok_per_s" in r]
    sft = jl(sorted(run_dirs(r"-train-m4-sft-0"))[-1] / "metrics.jsonl")
    cases = [("Pretraining, 2,048-token context", "A100", 2048, [r["tok_per_s"] for r in pre if r["step"] <= ext and "tok_per_s" in r], a100),
             ("Pretraining, 4,096-token context", "A100", 4096, [r["tok_per_s"] for r in pre if r["step"] > ext + 10 and "tok_per_s" in r], a100),
             ("Chat fine-tuning, 2,048-token rows", "A100", 2048, [r["tok_per_s"] for r in sft if "tok_per_s" in r], a100),
             ("Full-size learning-rate sweep, 2,048", "RTX 4090 Laptop", 2048, [r["tok_per_s"] for r in sweep], laptop)]
    out = []
    for label, gpu, seq, speeds, ceil in cases:
        full, causal = flops_per_token(seq)
        tps = statistics.median(speeds)
        out.append({"label": label, "gpu": gpu, "seq": seq, "tok_s": tps, "tflops_full": full * tps / 1e12, "tflops_causal": causal * tps / 1e12,
                    "ceiling": ceil, "datasheet": A100_DATASHEET_TFLOPS if gpu == "A100" else None, "gflop_per_token": full / 1e9})
    return out


def section() -> str:
    L = [BEGIN, "## Compute: time, throughput and memory", "",
         "Everything here is read from the run records by `scripts/training_stats.py`.", "",
         "**Wall-clock time.** Elapsed runs from a run's start to its last logged step. Active time leaves out gaps over 20 minutes, which occur "
         "only when a laptop run was stopped and resumed; evaluations and checkpoint saves during a run are counted.", "",
         "| Stage | GPU | Runs | Tokens trained | Active hours | Elapsed hours |", "|---|---|---:|---:|---:|---:|"]
    tot = {"RTX 4090 Laptop": 0.0, "A100 PCIe 40 GB": 0.0}
    for label, gpu, pat in STAGES:
        ts = [timing(d) for d in run_dirs(pat)]
        act, ela, tok = sum(t["active_s"] for t in ts) / 3600, sum(t["elapsed_s"] for t in ts) / 3600, sum(t["tokens"] for t in ts)
        tot[gpu] += act
        L.append(f"| {label} | {gpu} | {len(ts)} | {tok / 1e9:,.2f}B | {act:,.1f} | {ela:,.1f} |")
    L += ["", f"In total, {tot['RTX 4090 Laptop']:,.1f} active hours on the laptop GPU and {tot['A100 PCIe 40 GB']:,.1f} on the A100. "
              "Evaluation runs are not included.", ""]
    rows = throughput_rows()
    L += ["**Throughput and MFU.** Model FLOPs utilisation: training FLOPs per token (6 × parameters, plus the attention term) times the median "
          "measured throughput, divided by the bf16 matrix-multiply ceiling measured on the same GPU. \"Full\" counts the whole attention "
          "matrix (the PaLM convention); \"causal\" counts the half a causal model computes. The A100 PCIe card ran at its 250 W power limit "
          f"throughout pretraining, at a mean SM clock of {clock():,.0f} MHz against its 1,410 MHz boost clock, which is why its measured ceiling sits "
          "below the 312 TFLOPS datasheet figure.", "",
          "| Workload | GPU | Training GFLOP per token | Median tok/s | Achieved TFLOPS, full / causal | Measured ceiling, TFLOPS | MFU, full / causal | MFU against the datasheet |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        ds = f"{r['tflops_full'] / r['datasheet'] * 100:.0f}% / {r['tflops_causal'] / r['datasheet'] * 100:.0f}%" if r["datasheet"] else "not given"
        L.append(f"| {r['label']} | {r['gpu']} | {r['gflop_per_token']:.2f} | {r['tok_s']:,.0f} | {r['tflops_full']:.1f} / {r['tflops_causal']:.1f} | "
                 f"{r['ceiling']:.1f} | {r['tflops_full'] / r['ceiling'] * 100:.0f}% / {r['tflops_causal'] / r['ceiling'] * 100:.0f}% | {ds} |")
    L += ["", "Chat fine-tuning packs several conversations into each 2,048-token row with block-diagonal attention, and its throughput counts padding, "
              "so its attention FLOPs are overstated; it also ran without `torch.compile`.", ""]
    vb = sorted(p for p in RUNS.iterdir() if re.search(r"-bench-vram-breakdown-", p.name))
    if vb:
        v = load(vb[-1] / "bench" / "vram_breakdown.json")
        ok = [r for r in v["rows"] if "peak_allocated_bytes" in r]
        r1 = ok[0]
        L += ["**Training memory by component.** Measured with PyTorch's allocator on the laptop GPU, in the pretraining setup: `torch.compile`, "
              "bf16 autocast over fp32 master weights, fused AdamW, gradient clipping. One training step was measured after two warm-up steps.", "",
              "| Component | Size, GiB | What it is |", "|---|---:|---|",
              f"| Weights | {r1['weights_bytes'] / GIB:.2f} | {r1['params']:,} parameters in float32 |",
              f"| AdamW state | {r1['optimizer_state_bytes'] / GIB:.2f} | Two float32 moments per parameter |",
              f"| Gradients | {r1['gradients_bytes'] / GIB:.2f} | float32, one per parameter, alive from backward to the optimizer step |",
              "| Saved activations | grows with the batch | Kept from the forward pass for backward, including logits and bf16 weight copies |", "",
              "| Context | Micro-batch | Saved activations, GiB | Peak allocated in the step, GiB | Peak reserved, GiB |", "|---:|---:|---:|---:|---:|"]
        spilled = False
        for r in v["rows"]:
            if "peak_allocated_bytes" in r:
                over = r["peak_reserved_bytes"] > LAPTOP_VRAM_BYTES
                spilled |= over
                L.append(f"| {r['seq_len']:,} | {r['micro_batch']} | {r['saved_activations_bytes'] / GIB:.2f} | {r['peak_allocated_bytes'] / GIB:.2f} | "
                         f"{r['peak_reserved_bytes'] / GIB:.2f}{' *' if over else ''} |")
            else:
                L.append(f"| {r['seq_len']:,} | {r['micro_batch']} | {r['status']} on 16 GB | | |")
        if spilled:
            L += ["", "\\* More than the laptop GPU's 16 GB: this step only completed because Windows let the GPU spill into shared system memory."]
        pr = v["projection"]
        a100 = v["a100_nvidia_smi_peaks_mib"]
        if "2048" in pr:
            p = pr["2048"]
            L += ["", f"Fixed cost: {(r1['weights_bytes'] + r1['optimizer_state_bytes'] + r1['gradients_bytes']) / GIB:.2f} GiB for weights, AdamW state and gradients. "
                      f"Saved activations grow by about {p['saved_activations_per_sequence_bytes'] / GIB:.2f} GiB per 2,048-token sequence. "
                      f"A straight-line fit over the measured micro-batches projects the pretraining setting (micro-batch {p['micro_batch']} at 2,048) to "
                      f"{p['peak_allocated_bytes'] / GIB:.1f} GiB of peak allocated memory; the A100's `nvidia-smi` peak during pretraining was "
                      f"{a100['pretraining_run'] / 1024:.1f} GiB, which also counts the CUDA context and the allocator's cache. The projection is an estimate."]
            if "4096" in pr:
                q = pr["4096"]
                L.append("")
                L.append(f"At 4,096 tokens, micro-batch {q['micro_batch']} projects to {q['peak_allocated_bytes'] / GIB:.1f} GiB.")
        L.append("")
    L.append(END)
    return "\n".join(L) + "\n"


def main() -> int:
    s = DOC.read_text(encoding="utf-8").replace("\r\n", "\n")
    new = section()
    if BEGIN in s:
        out = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n", lambda _: new, s, flags=re.S)
    else:
        anchor = "## Running it unattended"
        assert s.count(anchor) == 1
        out = s.replace(anchor, new + "\n" + anchor)
    if "--check" in sys.argv:
        print("compute section is up to date" if out == s else "compute section is stale")
        return 0 if out == s else 1
    DOC.write_text(out, encoding="utf-8", newline="\n")
    print(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
