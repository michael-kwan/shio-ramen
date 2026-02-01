"""Focal loss for binary classification.

Down-weights easy examples and focuses learning on hard-to-classify bouts.
Particularly useful for sumo where rank mismatches produce many "easy" bouts
that dominate standard BCE loss.

Reference: Lin et al., "Focal Loss for Dense Object Detection", 2017.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss with optional label smoothing.

    Args:
        alpha: Balancing factor for positive/negative classes. Default 0.25.
        gamma: Focusing parameter — higher values focus more on hard examples.
               gamma=0 recovers standard BCE. Default 2.0.
        label_smoothing: Smooth labels toward 0.5 by this amount. E.g., 0.05
                        maps {0,1} -> {0.05, 0.95}. Default 0.0 (no smoothing).
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: predicted probabilities in [0, 1], shape (N,)
            target: binary labels {0, 1}, shape (N,)
        """
        # Label smoothing
        if self.label_smoothing > 0:
            target = target * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        pred = pred.clamp(1e-7, 1 - 1e-7)

        # Standard BCE components
        bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)

        # Focal modulating factor
        p_t = target * pred + (1 - target) * (1 - pred)
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weighting
        alpha_t = target * self.alpha + (1 - target) * (1 - self.alpha)

        loss = alpha_t * focal_weight * bce
        return loss.mean()
