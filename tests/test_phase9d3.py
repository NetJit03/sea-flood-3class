"""Phase 9d.3: checkpoints are written atomically; an unreadable last.pt restarts the fold instead of crashing."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _cv():
    spec = importlib.util.spec_from_file_location("cv12", ROOT / "scripts" / "12_cv_v2.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_atomic_save_and_corrupt_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    cv = _cv()
    p = tmp_path / "last.pt"
    cv.atomic_save({"epoch": 3}, p)
    assert cv.try_load(p, torch.device("cpu"))["epoch"] == 3 and not (tmp_path / "last.pt.tmp").exists()
    p.write_bytes(b"PK\x03\x04 truncated")                     # what a disconnect mid-sync leaves
    assert cv.try_load(p, torch.device("cpu")) is None
    assert not p.exists() and (tmp_path / "last.pt.corrupt").exists()
