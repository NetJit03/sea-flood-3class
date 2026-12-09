"""Cut a 1536 x 1536 window (stack + label) into 256 x 256 patches (6 x 6, no remainder)."""
from __future__ import annotations

import numpy as np
import rasterio

IGNORE, FLOOD = 255, 2


def patch_grid(h: int, w: int, size: int) -> list[tuple[int, int]]:
    return [(r, c) for r in range(0, h - size + 1, size) for c in range(0, w - size + 1, size)]


def select_patches(y: np.ndarray, size: int, min_valid_frac: float, is_train: bool,
                   keep_noflood_frac: float, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Valid patches (>= min_valid_frac labelled pixels). TRAIN only: keep a random
    `keep_noflood_frac` of patches without flood pixels (class balance). VAL/TEST keep every
    valid patch so the evaluated flood prevalence stays that of the sampled windows."""
    keep = []
    for r, c in patch_grid(*y.shape, size):
        p = y[r:r + size, c:c + size]
        if (p != IGNORE).mean() < min_valid_frac:
            continue
        if is_train and not (p == FLOOD).any() and rng.random() > keep_noflood_frac:
            continue
        keep.append((r, c))
    return keep


def window_to_arrays(stack_path: str, label_path: str, size: int, min_valid_frac: float,
                     is_train: bool, keep_noflood_frac: float, seed: int):
    with rasterio.open(stack_path) as s, rasterio.open(label_path) as l:
        x, y = s.read(), l.read(1)
        poly = l.read(2) if l.count >= 2 else (y == FLOOD).astype(np.uint8)
    rng = np.random.default_rng(seed)
    rc = select_patches(y, size, min_valid_frac, is_train, keep_noflood_frac, rng)
    if not rc:
        return None, None, [], None
    X = np.stack([x[:, r:r + size, c:c + size] for r, c in rc])
    Y = np.stack([y[r:r + size, c:c + size] for r, c in rc])
    P = np.stack([poly[r:r + size, c:c + size] for r, c in rc])
    return X, Y, rc, P
