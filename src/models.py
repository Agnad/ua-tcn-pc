"""Stochastic logit-noise-regularized focal loss objectives for UA-TCN-PC."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Class-weighted binary focal loss on logits."""

    def __init__(self, pos_weight: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_factor = torch.clamp(1.0 - p_t, min=1e-6).pow(self.gamma)
        weight = targets * self.pos_weight + (1.0 - targets) * 1.0
        return (weight * focal_factor * bce).mean()


def heteroscedastic_focal_loss(
    logits: torch.Tensor,
    log_var: torch.Tensor,
    targets: torch.Tensor,
    focal_fn: FocalLoss,
    n_samples: int = 4,
) -> torch.Tensor:
    """Stochastic logit-noise-regularized focal loss averaged in loss space."""
    std = torch.exp(0.5 * torch.clamp(log_var, -4.0, 2.0))
    total = 0.0
    for _ in range(n_samples):
        eps = torch.randn_like(logits)
        total = total + focal_fn(logits + std * eps, targets)
    loss = total / n_samples
    reg = 0.01 * (log_var ** 2).mean()
    return loss + reg
