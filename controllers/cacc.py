from __future__ import annotations

import numpy as np


def cacc_command(
    own_state: np.ndarray,
    trusted_predecessor_state: np.ndarray,
    controller: dict,
    vehicle: dict,
    hop_distance: float = 1.0,
) -> float:
    desired = hop_distance * (vehicle["d0"] + vehicle["h"] * own_state[1] + vehicle["vehicle_length"])
    gap = trusted_predecessor_state[0] - own_state[0] - hop_distance * vehicle["vehicle_length"]
    spacing_error = gap - (desired - hop_distance * vehicle["vehicle_length"])
    velocity_error = trusted_predecessor_state[1] - own_state[1]
    command = (
        controller["k_s"] * spacing_error
        + controller["k_v"] * velocity_error
        + controller["k_a"] * trusted_predecessor_state[2]
    )
    return float(np.clip(command, vehicle["a_min"], vehicle["a_max"]))


def no_v2v_acc_command(
    own_velocity: float,
    gap_sensor: float,
    rel_v_sensor: float,
    controller: dict,
    vehicle: dict,
) -> float:
    spacing_error = gap_sensor - (vehicle["d0"] + vehicle["h"] * own_velocity)
    command = controller["k_s"] * spacing_error + controller["k_v"] * rel_v_sensor
    return float(np.clip(command, vehicle["a_min"], vehicle["a_max"]))
