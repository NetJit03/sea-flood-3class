"""In-memory patch store (int16) and the PyTorch dataset used for U-Net training/evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.features import channels_from_decoded, decode, s1_gain, s1_noise


class PatchStore:
    """All patches of one split kept as int16 in RAM (~1.3 MB per patch)."""

    def __init__(self, root: Path, split: str | list, aoi_ids: list[str] | None = None,
                 exclude_windows: set[str] | None = None):
        """split: one split name, or a list of (root, split) sources (v2 pool = v1 train/val/test + v2pool)."""
        sources = [(Path(root), split)] if isinstance(split, str) else [(Path(r), s) for r, s in split]
        xs, ys, ps, metas = [], [], [], []
        files = [f for r, sp in sources for f in sorted((r / sp).glob("*.npz"))]
        for f in files:
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            if aoi_ids is not None and meta["aoi_id"] not in aoi_ids:
                continue
            if exclude_windows and meta["name"] in exclude_windows:
                continue
            xs.append(z["X"]); ys.append(z["Y"])
            ps.append(z["P"] if "P" in z.files else (z["Y"] == 2).astype(np.uint8))
            metas += [meta] * len(z["Y"])
        if not xs:
            raise FileNotFoundError(f"no patches for split={split} in {root} (aoi filter={aoi_ids})")
        self.windows = np.array([m["name"] for m in metas])
        self.aoi = np.array([m["aoi_id"] for m in metas])
        self.X = np.concatenate(xs)
        self.Y = np.concatenate(ys)
        self.P = np.concatenate(ps)          # raw provider flood polygon (JRC sensitivity)
        self.meta = metas

    def __len__(self):
        return len(self.Y)

    def subset(self, idx) -> "PatchStore":
        """View with only the given patch indices (shares nothing mutable with the parent)."""
        sub = object.__new__(PatchStore)
        idx = np.asarray(idx)
        sub.X, sub.Y, sub.P = self.X[idx], self.Y[idx], self.P[idx]
        sub.meta = [self.meta[i] for i in idx]
        sub.windows, sub.aoi = self.windows[idx], self.aoi[idx]
        return sub

    def summary(self) -> dict:
        aois = sorted({m["aoi_id"] for m in self.meta})
        storms = sorted({m["storm_group"] for m in self.meta})
        windows = sorted({m["name"] for m in self.meta})
        return {"n_patches": len(self), "aois": aois, "storms": storms, "n_windows": len(windows),
                "pixels": {k: int((self.Y == v).sum()) for k, v in (("other", 0), ("permanent", 1), ("flood", 2))}}


try:
    import torch
    from torch.utils.data import Dataset

    class PatchDataset(Dataset):
        def __init__(self, store: PatchStore, band_names, cfg_export, channels, stats, augment: dict | None = None,
                     idx=None):
            """idx: optional patch indices into `store` (folds share one in-RAM store, no copies)."""
            self.s, self.bands, self.ex, self.ch, self.stats, self.aug = store, band_names, cfg_export, channels, stats, augment
            self.idx = np.arange(len(store)) if idx is None else np.asarray(idx)

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            j = self.idx[i]
            x, y = self.s.X[j], self.s.Y[j]
            if self.aug:
                rng = np.random.default_rng()                       # seeded per worker via worker_init_fn
                k = int(rng.integers(4))
                x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
                if rng.random() < 0.5:
                    x, y = x[:, :, ::-1], y[:, ::-1]
                d = decode(np.ascontiguousarray(x), self.bands, self.ex)
                if rng.random() < self.aug.get("p_noise", 0.8):
                    d = s1_noise(d, rng, self.aug.get("sigma_db", 0.5), self.aug.get("looks", 5.0))
                if rng.random() < self.aug.get("p_gain", 0.0):
                    d = s1_gain(d, rng, self.aug.get("gain_common_db", 1.0), self.aug.get("gain_indep_db", 0.3))
            else:
                d = decode(x, self.bands, self.ex)
            xin = channels_from_decoded(d, self.ch, self.stats)
            return torch.from_numpy(np.ascontiguousarray(xin)), torch.from_numpy(np.ascontiguousarray(y).astype(np.int64))
except ImportError:  # numpy-only environments (baselines) do not need torch
    pass
