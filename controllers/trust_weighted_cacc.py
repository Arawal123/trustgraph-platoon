from __future__ import annotations

from typing import Any

import numpy as np

from controllers.cacc import cacc_command, no_v2v_acc_command


def aggregate_predecessor_state(
    messages: list[dict[str, Any]], weights: np.ndarray, eps: float = 1e-8
) -> tuple[np.ndarray | None, float, float]:
    if not messages:
        return None, 0.0, 1.0
    states = np.array(
        [[m["p_reported"], m["v_reported"], m["a_reported"]] for m in messages], dtype=np.float64
    )
    valid = np.array([not (m.get("held", False) and weights[k] <= 0.0) for k, m in enumerate(messages)])
    effective = np.asarray(weights, dtype=np.float64) * valid
    trust_sum = float(effective.sum())
    if trust_sum <= eps:
        return None, trust_sum, 1.0
    aggregate = (effective[:, None] * states).sum(axis=0) / (trust_sum + eps)
    hop = float(
        np.dot(
            effective,
            [max(1, int(m["receiver_id"]) - int(m["sender_id"])) for m in messages],
        )
        / (trust_sum + eps)
    )
    return aggregate, trust_sum, hop


def trust_weighted_command(
    own_state: np.ndarray,
    messages: list[dict[str, Any]],
    weights: np.ndarray,
    sensor: tuple[float, float],
    controller: dict,
    vehicle: dict,
) -> tuple[float, float, np.ndarray | None]:
    trusted_state, trust_sum, hop = aggregate_predecessor_state(messages, weights)
    if trusted_state is None:
        command = no_v2v_acc_command(own_state[1], sensor[0], sensor[1], controller, vehicle)
        return command, trust_sum, None
    return cacc_command(own_state, trusted_state, controller, vehicle, hop), trust_sum, trusted_state
