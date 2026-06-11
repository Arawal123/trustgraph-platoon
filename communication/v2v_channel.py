from __future__ import annotations

from typing import Any

import numpy as np

from communication.attacks import apply_attack


class V2VChannel:
    def __init__(self, config: dict[str, Any], attack_config: dict[str, Any], dt: float, seed: int):
        self.config = config
        self.attack_config = attack_config
        self.dt = dt
        self.rng = np.random.default_rng(seed + 101)
        self.last_valid: dict[tuple[int, int], dict[str, Any]] = {}

    def transmit(
        self, sender: int, receiver: int, t: float, history: list[np.ndarray]
    ) -> dict[str, Any]:
        fixed = int(self.config.get("delay_steps", 0))
        random_max = int(self.config.get("random_delay_max", 0))
        delay = fixed + (int(self.rng.integers(0, random_max + 1)) if random_max else 0)
        index = max(0, len(history) - 1 - delay)
        state = history[index][sender]
        message: dict[str, Any] = {
            "sender_id": sender,
            "receiver_id": receiver,
            "p_reported": float(state[0] + self.rng.normal(0, self.config["p_noise_std"])),
            "v_reported": float(state[1] + self.rng.normal(0, self.config["v_noise_std"])),
            "a_reported": float(state[2] + self.rng.normal(0, self.config["a_noise_std"])),
            "timestamp": t - delay * self.dt,
            "delay": delay,
            "packet_received": bool(self.rng.random() >= self.config.get("packet_loss_prob", 0.0)),
            "snr": float(self.config.get("snr_default", 20.0)),
            "attack_label": 0,
            "attack_type": "none",
            "held": False,
        }
        message = apply_attack(message, self.attack_config, t, history, self.rng)
        key = (sender, receiver)
        if message["packet_received"]:
            self.last_valid[key] = dict(message)
        elif self.config.get("hold_last_message", True) and key in self.last_valid:
            held = dict(self.last_valid[key])
            held.update(
                timestamp=message["timestamp"],
                delay=message["delay"] + 1,
                packet_received=False,
                attack_label=message["attack_label"],
                attack_type=message["attack_type"],
                held=True,
            )
            message = held
        return message
