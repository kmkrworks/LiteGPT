"""Compute section of docs/training.md (scripts/training_stats.py) and the VRAM fit (benchmarks/vram_breakdown.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import vram_breakdown as V  # noqa: E402
from scripts import training_stats as S  # noqa: E402


def test_active_time_leaves_out_long_gaps(tmp_path):
    (tmp_path / "events.jsonl").write_text(json.dumps({"t": 0.0, "event": "start"}) + "\n", encoding="utf-8")
    ts = [60.0, 120.0, 180.0, 180.0 + 3600.0, 180.0 + 3660.0]          # one 1-hour stop, as when a laptop run was resumed
    rows = "".join(json.dumps({"t": t, "tokens": 1000 * i, "loss": 1.0}) + "\n" for i, t in enumerate(ts, 1))
    (tmp_path / "metrics.jsonl").write_text(rows, encoding="utf-8")
    t = S.timing(tmp_path)
    assert t["elapsed_s"] == pytest.approx(3840.0) and t["active_s"] == pytest.approx(240.0) and t["tokens"] == 5000


def test_flops_per_token_matches_the_palm_convention():
    full, causal = S.flops_per_token(2048)
    attn = 12 * 28 * 12 * 64 * 2048
    assert full == pytest.approx(6 * 201_373_952 + attn) and causal == pytest.approx(6 * 201_373_952 + attn / 2)


def test_vram_fit_is_least_squares():
    a, b = V.fit([1, 2, 4, 8], [3.0, 5.0, 9.0, 17.0])
    assert a == pytest.approx(1.0) and b == pytest.approx(2.0)


def test_committed_compute_section_is_current():
    s = S.DOC.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert S.BEGIN in s and S.section() in s
