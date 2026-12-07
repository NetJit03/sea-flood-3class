"""Phase 0 environment check.

Usage:
    python scripts/check_env.py                      # packages + GPU + config/catalog
    python scripts/check_env.py --gee-project ID     # also initialise Earth Engine
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PACKAGES = [
    ("numpy", "numpy"), ("pandas", "pandas"), ("yaml", "pyyaml"),
    ("ee", "earthengine-api"), ("rasterio", "rasterio"), ("geopandas", "geopandas"),
    ("torch", "torch"), ("segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("albumentations", "albumentations"), ("torchmetrics", "torchmetrics"),
    ("sklearn", "scikit-learn"), ("captum", "captum"), ("matplotlib", "matplotlib"),
]


def check_packages() -> bool:
    ok = True
    print(f"Python {sys.version.split()[0]} on {platform.platform()}")
    for module, pip_name in PACKAGES:
        try:
            m = importlib.import_module(module)
            print(f"  [ok]      {pip_name:30s} {getattr(m, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [MISSING] {pip_name:30s} -> pip install {pip_name}   ({type(exc).__name__})")
    return ok


def check_gpu() -> None:
    try:
        import torch
    except ImportError:
        print("GPU: torch not installed")
        return
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 1024**3:.1f} GB, CUDA {torch.version.cuda}")
    else:
        print("GPU: none (CPU only). On Colab: Runtime > Change runtime type > T4 GPU")


def check_config_and_catalog() -> bool:
    from src.utils import load_config, load_events, validate_events
    from src.utils.config import split_summary

    cfg = load_config()
    print(f"Config loaded: classes={cfg['classes']['names']}, input sets={list(cfg['input_sets'])}")
    if "YOUR-GEE-PROJECT-ID" in cfg["project"]["gee_project"]:
        print("  [todo] set project.gee_project in configs/config.yaml")

    events = load_events()
    problems = validate_events(events)
    print(f"Event catalog: {len(events)} AOIs, {events['event_id'].nunique()} events")
    print(events["status"].value_counts().to_string())
    print(split_summary(events).to_string())
    for p in problems:
        print(f"  [PROBLEM] {p}")
    return not problems


def check_seed() -> None:
    import numpy as np
    from src.utils import set_seed

    set_seed(42)
    a = np.random.rand(3)
    set_seed(42)
    b = np.random.rand(3)
    print(f"Seed reproducible: {bool(np.allclose(a, b))}")


def check_gee(project: str) -> bool:
    import ee

    try:
        ee.Initialize(project=project)
    except Exception as exc:  # noqa: BLE001
        print(f"GEE: initialise failed ({exc}). Run ee.Authenticate() first, then retry.")
        return False
    n = ee.ImageCollection("COPERNICUS/S1_GRD").filterDate("2019-09-19", "2019-09-21") \
        .filterBounds(ee.Geometry.Point(104.86, 15.24)).size().getInfo()
    print(f"GEE: ok (project={project}); S1 scenes over Ubon 19-21 Sep 2019: {n}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gee-project", default=None)
    args = ap.parse_args()

    print("=" * 60)
    pk = check_packages()
    print("-" * 60)
    check_gpu()
    print("-" * 60)
    cat = check_config_and_catalog()
    print("-" * 60)
    check_seed()
    gee = True
    if args.gee_project:
        print("-" * 60)
        gee = check_gee(args.gee_project)
    print("=" * 60)
    print("PHASE 0 CHECK:", "PASS" if (pk and cat and gee) else "SEE ITEMS ABOVE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
