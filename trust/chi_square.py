from __future__ import annotations

import math

import numpy as np


def chi_square_reliability(
    gap_v2v: float,
    rel_v_v2v: float,
    gap_sensor: float,
    rel_v_sensor: float,
    gap_variance: float,
    rel_v_variance: float,
    mode: str = "exp",
) -> float:
    z = np.array([gap_v2v - gap_sensor, rel_v_v2v - rel_v_sensor], dtype=np.float64)
    chi_stat = float(z[0] ** 2 / max(gap_variance, 1e-9) + z[1] ** 2 / max(rel_v_variance, 1e-9))
    if mode == "survival":
        # For df=2, the chi-square survival function is exactly exp(-x/2).
        return float(math.exp(-0.5 * chi_stat))
    return float(np.clip(np.exp(-0.5 * chi_stat), 0.0, 1.0))
