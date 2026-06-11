from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VehicleParams:
    v_max: float = 35.0
    tau: float = 0.35
    a_min: float = -6.0
    a_max: float = 3.0
    jerk_max: float | None = 8.0


def initial_states(n: int, v0: float, d0: float, h: float, vehicle_length: float) -> np.ndarray:
    states = np.zeros((n, 3), dtype=np.float64)
    states[:, 0] = -np.arange(n) * (d0 + h * v0 + vehicle_length)
    states[:, 1] = v0
    return states


def step_dynamics(states: np.ndarray, commands: np.ndarray, dt: float, params: VehicleParams) -> np.ndarray:
    next_states = states.copy()
    command = np.clip(commands, params.a_min, params.a_max)
    next_acc = states[:, 2] + (dt / params.tau) * (command - states[:, 2])
    if params.jerk_max is not None:
        max_da = params.jerk_max * dt
        next_acc = np.clip(next_acc, states[:, 2] - max_da, states[:, 2] + max_da)
    next_acc = np.clip(next_acc, params.a_min, params.a_max)
    next_states[:, 0] = states[:, 0] + states[:, 1] * dt
    next_states[:, 1] = np.clip(states[:, 1] + states[:, 2] * dt, 0.0, params.v_max)
    next_states[:, 2] = next_acc
    return next_states
