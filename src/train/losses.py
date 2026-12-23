"""Weighted cross-entropy + soft Dice for class-imbalanced 3-class segmentation (ignore 255)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IGNORE = 255


def class_weights_inv_sqrt(Y: np.ndarray, k: int = 3) -> torch.Tensor:
    """Inverse square-root frequency over labelled TRAIN pixels, normalised to mean 1."""
    cnt = np.array([(Y == c).sum() for c in range(k)], dtype=np.float64)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    valid = (target != IGNORE).unsqueeze(1).float()
    prob = logits.softmax(1) * valid
    t = target.clone()
    t[t == IGNORE] = 0
    onehot = F.one_hot(t, logits.shape[1]).permute(0, 3, 1, 2).float() * valid
    inter = (prob * onehot).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    present = onehot.sum((0, 2, 3)) > 0                    # average over classes present in the batch
    return 1 - (dice[present].mean() if present.any() else dice.mean())


class CEDiceLoss(torch.nn.Module):
    def __init__(self, class_weights: torch.Tensor, ce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.register_buffer("w", class_weights)
        self.cw, self.dw = ce_weight, dice_weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, ignore_index=IGNORE)
        return self.cw * ce + self.dw * soft_dice_loss(logits, target)


# ---------------------------------------------------------------- Lovasz-softmax (Berman et al., CVPR 2018)
def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jac = 1.0 - inter / union
    if p > 1:
        jac[1:p] = jac[1:p] - jac[0:-1]
    return jac


def lovasz_softmax(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Convex surrogate of per-class IoU, averaged over classes present in the batch; ignores 255."""
    prob = logits.softmax(1)
    c = prob.shape[1]
    prob = prob.permute(0, 2, 3, 1).reshape(-1, c)
    t = target.reshape(-1)
    keep = t != IGNORE
    prob, t = prob[keep], t[keep]
    if t.numel() == 0:
        return logits.sum() * 0.0
    losses = []
    for k in range(c):
        fg = (t == k).float()
        if fg.sum() == 0:
            continue
        err = (fg - prob[:, k]).abs()
        err_sorted, perm = torch.sort(err, descending=True)
        losses.append(torch.dot(err_sorted, _lovasz_grad(fg[perm])))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


class CELovaszLoss(torch.nn.Module):
    """Weighted CE + Lovasz-softmax (Bereczky [formerly listed as Helleis] et al. 2022, IEEE JSTARS: CE+Lovasz raised IoU over CE)."""

    def __init__(self, class_weights: torch.Tensor, ce_weight: float = 1.0, lovasz_weight: float = 1.0):
        super().__init__()
        self.register_buffer("w", class_weights)
        self.cw, self.lw = ce_weight, lovasz_weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, ignore_index=IGNORE)
        return self.cw * ce + self.lw * lovasz_softmax(logits, target)
