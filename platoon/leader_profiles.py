from __future__ import annotations

import numpy as np


def leader_command(profile: str, t: float, rng: np.random.Generator | None = None) -> float:
    if profile == "cruise":
        return 0.0
    if profile == "brake":
        return -2.5 if 15.0 <= t < 19.0 else (1.2 if 22.0 <= t < 26.0 else 0.0)
    if profile == "emergency_brake":
        return -5.5 if 12.0 <= t < 14.5 else (1.5 if 18.0 <= t < 23.0 else 0.0)
    if profile == "sinusoidal":
        return 0.9 * np.sin(2.0 * np.pi * t / 12.0)
    if profile == "stop_and_go":
        phase = t % 16.0
        return -2.0 if 3.0 <= phase < 6.0 else (1.5 if 9.0 <= phase < 12.0 else 0.0)
    if profile == "mixed":
        block = int(t // 4.0)
        local_rng = np.random.default_rng(block + 7919)
        return float(local_rng.choice([-2.5, -1.0, 0.0, 0.0, 1.0, 1.8]))
    raise ValueError(f"Unknown leader profile: {profile}")
