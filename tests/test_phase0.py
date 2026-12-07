import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config, load_events, set_seed, validate_events  # noqa: E402


def test_config_loads_and_input_sets_are_nested():
    cfg = load_config()
    sets = cfg["input_sets"]
    order = ["A", "B", "C", "D", "E"]
    for a, b in zip(order, order[1:]):
        assert set(sets[a]) < set(sets[b]), f"input set {a} must be a subset of {b}"
    assert cfg["classes"]["ignore_index"] == 255


def test_event_catalog_is_consistent():
    events = load_events()
    assert validate_events(events) == []


def test_validation_catches_split_leakage():
    events = load_events()
    bad = events.copy()
    idx = bad.index[bad["event_id"] == "TH_2025_SOUTH"][0]
    bad.loc[idx, "proposed_split"] = "train"
    assert any("leakage" in p for p in validate_events(bad))


def test_seed_is_reproducible():
    set_seed(42)
    a = np.random.rand(5)
    set_seed(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)
