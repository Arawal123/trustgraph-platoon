from __future__ import annotations

import numpy as np

from controllers.cacc import no_v2v_acc_command


def shield_command(
    proposed: float,
    own_state: np.ndarray,
    gap: float,
    rel_v: float,
    trust_sum: float,
    sensor: tuple[float, float],
    controller: dict,
    vehicle: dict,
    safety: dict,
    dt: float,
) -> tuple[float, bool]:
    closing_speed = max(0.0, -rel_v)
    ttc = gap / closing_speed if closing_speed > 1e-8 else float("inf")
    horizon = max(1.0, safety["ttc_min"])
    predicted_gap = gap + rel_v * horizon - 0.5 * max(0.0, proposed) * horizon * horizon
    stopping_margin = safety["d_min"] + closing_speed * closing_speed / (2.0 * 4.0)
    danger = (
        gap < safety["d_min"]
        or ttc < safety["ttc_min"]
        or predicted_gap < safety["d_min"]
        or gap < stopping_margin
        or trust_sum < safety["trust_min"]
    )
    if not danger:
        return proposed, False
    fallback = no_v2v_acc_command(own_state[1], sensor[0], sensor[1], controller, vehicle)
    if gap < safety["d_min"]:
        fallback = vehicle["a_min"]
    elif ttc < safety["ttc_min"] or predicted_gap < safety["d_min"]:
        fallback = min(fallback, -3.5)
    return float(np.clip(fallback, vehicle["a_min"], vehicle["a_max"])), True
