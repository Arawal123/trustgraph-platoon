from __future__ import annotations

import numpy as np


def desired_spacing(velocity: np.ndarray | float, d0: float, h: float) -> np.ndarray | float:
    return d0 + h * velocity


def physical_gaps(states: np.ndarray, vehicle_length: float) -> np.ndarray:
    return states[:-1, 0] - states[1:, 0] - vehicle_length


def spacing_errors(states: np.ndarray, d0: float, h: float, vehicle_length: float) -> np.ndarray:
    return physical_gaps(states, vehicle_length) - desired_spacing(states[1:, 1], d0, h)
