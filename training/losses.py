from __future__ import annotations

import torch
from torch.nn import functional as F


def safegraph_loss(
    prediction: torch.Tensor,
    labels: torch.Tensor,
    physics_energy: torch.Tensor,
    lambda_bce: float,
    lambda_phys: float,
    lambda_cal: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    bce = F.binary_cross_entropy(prediction, labels)
    normalized_energy = torch.clamp(physics_energy / 25.0, 0.0, 4.0)
    physics = torch.mean(prediction * normalized_energy)
    calibration = torch.abs(prediction.mean() - labels.mean())
    total = lambda_bce * bce + lambda_phys * physics + lambda_cal * calibration
    return total, {
        "bce": float(bce.detach()),
        "physics": float(physics.detach()),
        "calibration": float(calibration.detach()),
    }
