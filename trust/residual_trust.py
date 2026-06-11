from __future__ import annotations

import math


def residual_reliability(r_p: float, r_v: float, alpha: float = 0.1, quality: float = 1.0) -> float:
    return max(0.0, min(1.0, quality * math.exp(-alpha * (r_p * r_p + r_v * r_v))))
