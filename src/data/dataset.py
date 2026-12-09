"""In-memory patch store (int16) and the PyTorch dataset used for U-Net training/evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data.features import channels_from_decoded, decode, s1_noise


class PatchStore:
    """All patches of one split kept as int16 in RAM (~1.3 MB per patch)."""

    def __init__(self, root: Path, split: str, aoi_ids: list[str] | None = None):
        xs, ys, ps, metas = [], [], [], []
        for f in sorted((Path(root) / split).glob("*.npz")):
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            if aoi_ids is not None and meta["aoi_id"] not in aoi_ids:
                continue
            xs.append(z["X"]); ys.append(z["Y"])
            ps.append(z["P"] if "P" in z.files else (z["Y"] == 2).astype(np.uint8))
            metas += [meta] * len(z["Y"])
        if not xs:
            raise FileNotFoundError(f"no patches for split={split} in {root} (aoi filter={aoi_ids})")
        self.X = np.concatenate(xs)
        self.Y = np.concatenate(ys)
        self.P = np.concatenate(ps)          # raw provider flood polygon (JRC sensitivity)
        self.meta = metas

    def __len__(self):
        return len(self.Y)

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
        def __init__(self, store: PatchStore, band_names, cfg_export, channels, stats, augment: dict | None = None):
            self.s, self.bands, self.ex, self.ch, self.stats, self.aug = store, band_names, cfg_export, channels, stats, augment

        def __len__(self):
            return len(self.s)

        def __getitem__(self, i):
            x, y = self.s.X[i], self.s.Y[i]
            if self.aug:
                rng = np.random.default_rng()                       # seeded per worker via worker_init_fn
                k = int(rng.integers(4))
                x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
                if rng.random() < 0.5:
                    x, y = x[:, :, ::-1], y[:, ::-1]
                d = decode(np.ascontiguousarray(x), self.bands, self.ex)
                if rng.random() < self.aug.get("p_noise", 0.8):
                    d = s1_noise(d, rng, self.aug.get("sigma_db", 0.5), self.aug.get("looks", 5.0))
            else:
                d = decode(x, self.bands, self.ex)
            xin = channels_from_decoded(d, self.ch, self.stats)
            return torch.from_numpy(np.ascontiguousarray(xin)), torch.from_numpy(np.ascontiguousarray(y).astype(np.int64))
except ImportError:  # numpy-only environments (baselines) do not need torch
    pass
