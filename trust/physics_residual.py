from __future__ import annotations

from typing import Any


def message_residuals(message: dict[str, Any], previous: dict[str, Any] | None, dt: float) -> tuple[float, float]:
    if previous is None:
        return 0.0, 0.0
    elapsed = max(dt, float(message["timestamp"]) - float(previous["timestamp"]))
    r_p = (float(message["p_reported"]) - float(previous["p_reported"])) / elapsed - float(message["v_reported"])
    r_v = (float(message["v_reported"]) - float(previous["v_reported"])) / elapsed - float(message["a_reported"])
    return r_p, r_v


def residual_energy(r_p: float, r_v: float) -> float:
    return r_p * r_p + r_v * r_v
