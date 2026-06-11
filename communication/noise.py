from __future__ import annotations

import numpy as np


def noisy_sensor_estimate(
    states: np.ndarray,
    receiver: int,
    vehicle_length: float,
    gap_std: float,
    rel_v_std: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    predecessor = receiver - 1
    gap = states[predecessor, 0] - states[receiver, 0] - vehicle_length
    rel_v = states[predecessor, 1] - states[receiver, 1]
    return float(gap + rng.normal(0, gap_std)), float(rel_v + rng.normal(0, rel_v_std))
