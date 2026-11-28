"""Training VRAM of LiteGPT V2 by component (EXP-M5-VRAM), measured with PyTorch's allocator.

    python -m benchmarks.vram_breakdown              # every point in a fresh process, then one record
    python -m benchmarks.vram_breakdown point --micro-batch 4 --seq-len 2048   # one point, prints JSON

Uses the pretraining setup: the litegpt-v2-28l preset, SDPA attention, torch.compile, bf16 autocast over fp32 master weights,
fused AdamW from configure_optimizers and gradient clipping at 1.0, on random tokens. After two warm-up steps (compile and the
AdamW state), one more step is measured: memory after the forward pass holds the saved activations, memory after backward holds
the gradients, and the step's peak is read from max_memory_allocated. Saved activations and the peak are fitted linearly in
micro-batch and projected to the pretraining settings. nvidia-smi peaks also count the CUDA context and the allocator cache, so
they sit above max_memory_allocated.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

POINTS = [(2048, 1), (2048, 2), (2048, 4), (2048, 8), (4096, 1), (4096, 2)]
PROJECT = {2048: 16, 4096: 8}            # the pretraining micro-batch at each sequence length
GIB = 2 ** 30


def tensor_bytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def point(micro_batch: int, seq_len: int) -> dict:
    import torch

    from litegpt.config import get_config
    from litegpt.model import LiteGPT
    torch.manual_seed(0)
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    start = torch.cuda.memory_allocated()
    cfg = get_config("litegpt-v2-28l", attention_backend="sdpa", block_size=max(seq_len, 2048))
    model = LiteGPT(cfg).to(dev)
    weights = torch.cuda.memory_allocated() - start
    opt = model.configure_optimizers(0.1, 2.4e-3, (0.9, 0.95), "cuda")
    fwd = torch.compile(model)
    x = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len), device=dev)
    y = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len), device=dev)

    def forward():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return fwd(x, y)[1]

    def finish(loss):
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(2):
        finish(forward())
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated() - start
    optimizer_state = tensor_bytes(t for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
    torch.cuda.reset_peak_memory_stats()
    loss = forward()
    torch.cuda.synchronize()
    after_forward = torch.cuda.memory_allocated() - start
    loss.backward()
    torch.cuda.synchronize()
    after_backward = torch.cuda.memory_allocated() - start
    grads = tensor_bytes(p.grad for p in model.parameters() if p.grad is not None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {"seq_len": seq_len, "micro_batch": micro_batch, "params": model.num_params(), "weights_bytes": weights,
            "optimizer_state_bytes": optimizer_state, "resident_before_step_bytes": before,
            "saved_activations_bytes": after_forward - before, "gradients_bytes": grads, "after_backward_bytes": after_backward,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() - start, "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}


def fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares line y = a + b x."""
    n, sx, sy = len(xs), sum(xs), sum(ys)
    sxx, sxy = sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys))
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return (sy - b * sx) / n, b


def cmd_all(a) -> int:
    from litegpt.records import create_run
    rows = []
    for seq_len, mb in POINTS:
        p = subprocess.run([sys.executable, "-m", "benchmarks.vram_breakdown", "point", "--micro-batch", str(mb), "--seq-len", str(seq_len)],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode == 0:
            row = json.loads(p.stdout.strip().splitlines()[-1])
        else:
            row = {"seq_len": seq_len, "micro_batch": mb, "status": "out of memory" if "OutOfMemory" in p.stderr else "error", "stderr": p.stderr[-800:]}
        print(json.dumps({k: (round(v / GIB, 3) if k.endswith("_bytes") else v) for k, v in row.items() if k != "stderr"}), flush=True)
        rows.append(row)
    projection = {}
    for seq_len, target in PROJECT.items():
        ok = [r for r in rows if r["seq_len"] == seq_len and "peak_allocated_bytes" in r]
        if len(ok) >= 2:
            xs = [r["micro_batch"] for r in ok]
            act, peak = fit(xs, [r["saved_activations_bytes"] for r in ok]), fit(xs, [r["peak_allocated_bytes"] for r in ok])
            projection[str(seq_len)] = {"micro_batch": target, "saved_activations_per_sequence_bytes": act[1],
                                        "saved_activations_bytes": act[0] + act[1] * target, "peak_allocated_bytes": peak[0] + peak[1] * target,
                                        "fitted_on_micro_batches": xs}
    rec = create_run("bench", "vram-breakdown", config={"experiment": "EXP-M5-VRAM", "points": POINTS, "projection_micro_batch": PROJECT,
                                                        "preset": "litegpt-v2-28l", "backend": "sdpa", "compile": True})
    rec.write_json("bench/vram_breakdown.json", {"rows": rows, "projection": projection,
                                                 "a100_nvidia_smi_peaks_mib": {"tuning_micro4_seq2048": 13535.1, "pretraining_run": 37219.5},
                                                 "note": __doc__.split("\n\n")[1].replace("\n", " ")})
    print("projection:", json.dumps({k: {kk: (round(vv / GIB, 2) if kk.endswith("_bytes") else vv) for kk, vv in v.items()} for k, v in projection.items()}))
    print("record:", rec.path.name, flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command")
    p = sub.add_parser("point")
    p.add_argument("--micro-batch", type=int, required=True)
    p.add_argument("--seq-len", type=int, required=True)
    a = ap.parse_args(argv)
    if a.command == "point":
        print(json.dumps(point(a.micro_batch, a.seq_len)), flush=True)
        return 0
    return cmd_all(a)


if __name__ == "__main__":
    sys.exit(main())
