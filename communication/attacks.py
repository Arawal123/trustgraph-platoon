from __future__ import annotations

from typing import Any

import numpy as np


def attack_active(config: dict[str, Any], sender: int, t: float, rng: np.random.Generator) -> bool:
    return (
        config.get("attack_type", "none") != "none"
        and sender in config.get("attacked_sender_ids", [])
        and config.get("attack_start_time", 0.0) <= t <= config.get("attack_end_time", float("inf"))
        and rng.random() <= config.get("probability", 1.0)
    )


def apply_attack(
    message: dict[str, Any],
    config: dict[str, Any],
    t: float,
    history: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, Any]:
    sender = int(message["sender_id"])
    if not attack_active(config, sender, t, rng):
        return message
    attack = config["attack_type"]
    magnitude = float(config.get("magnitude", 1.0))
    message["attack_label"] = 1
    message["attack_type"] = attack
    if attack == "fdi_position":
        message["p_reported"] += magnitude
    elif attack == "fdi_velocity":
        message["v_reported"] += magnitude
    elif attack == "fdi_acceleration":
        message["a_reported"] += magnitude
    elif attack == "replay" and history:
        old = history[max(0, len(history) - max(2, int(magnitude)))]
        message["p_reported"], message["v_reported"], message["a_reported"] = old[sender]
        message["delay"] += min(len(history) - 1, max(1, int(magnitude)))
    elif attack == "delay" and history:
        steps = min(len(history) - 1, max(1, int(magnitude)))
        old = history[-1 - steps]
        message["p_reported"], message["v_reported"], message["a_reported"] = old[sender]
        message["delay"] += steps
    elif attack == "packet_loss":
        message["packet_received"] = False
    elif attack == "spoofing":
        spoof = max(0, sender - 1)
        source = history[-1][spoof] if history else np.array(
            [message["p_reported"], message["v_reported"], message["a_reported"]]
        )
        message["p_reported"], message["v_reported"], message["a_reported"] = source
    elif attack == "collusion":
        bias = magnitude * (1.0 + 0.05 * np.sin(0.2 * t))
        message["p_reported"] += bias
        message["v_reported"] += 0.15 * bias
    elif attack == "stealth":
        phase = max(0.0, t - float(config.get("attack_start_time", 0.0)))
        false_a = 0.12 * magnitude * np.sin(0.25 * phase)
        false_v = message["v_reported"] + 0.48 * magnitude * (1.0 - np.cos(0.25 * phase))
        false_p = message["p_reported"] + 0.48 * magnitude * (phase - np.sin(0.25 * phase) / 0.25)
        message["p_reported"], message["v_reported"], message["a_reported"] = false_p, false_v, false_a
    elif attack == "mixed":
        chosen = rng.choice(["fdi_position", "fdi_velocity", "replay", "delay", "packet_loss"])
        nested = dict(config, attack_type=str(chosen), probability=1.0)
        message["attack_label"] = 0
        return apply_attack(message, nested, t, history, rng)
    else:
        raise ValueError(f"Unknown attack type: {attack}")
    return message
