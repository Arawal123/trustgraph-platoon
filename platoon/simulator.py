from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from communication.noise import noisy_sensor_estimate
from communication.topology import communication_edges
from communication.v2v_channel import V2VChannel
from controllers.cacc import no_v2v_acc_command
from controllers.safety_shield import shield_command
from controllers.trust_weighted_cacc import trust_weighted_command
from platoon.dynamics import VehicleParams, initial_states, step_dynamics
from platoon.leader_profiles import leader_command
from trust.chi_square import chi_square_reliability
from trust.physics_residual import message_residuals
from trust.residual_trust import residual_reliability


NEURAL_METHODS = {"gnn_trust_cacc", "safegraph_cacc", "shielded_safegraph_cacc"}


@dataclass
class RolloutResult:
    time: np.ndarray
    states: np.ndarray
    commands: np.ndarray
    trust: np.ndarray
    labels: np.ndarray
    edge_mask: np.ndarray
    trusted_states: np.ndarray
    shield_activations: np.ndarray
    inference_times: np.ndarray
    graph_records: list[dict[str, np.ndarray]]


def _node_features(states: np.ndarray, previous: np.ndarray) -> np.ndarray:
    n = states.shape[0]
    scale = np.array([100.0, 35.0, 6.0])
    current = states / scale
    prior = previous / scale
    index = (np.arange(n) / max(1, n - 1))[:, None]
    leader = (np.arange(n) == 0).astype(np.float64)[:, None]
    return np.concatenate([current, prior, index, leader], axis=1).astype(np.float32)


def _topology_code(name: str) -> float:
    return {
        "predecessor_following": 0.0,
        "predecessor_leader_following": 0.5,
        "two_predecessor_following": 1.0,
    }[name]


def _edge_features(
    messages: list[dict[str, Any]],
    states: np.ndarray,
    previous_messages: dict[tuple[int, int], dict[str, Any]],
    topology: str,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    residuals = []
    n = states.shape[0]
    for message in messages:
        sender, receiver = int(message["sender_id"]), int(message["receiver_id"])
        r_p, r_v = message_residuals(message, previous_messages.get((sender, receiver)), dt)
        residuals.append([r_p, r_v])
        features.append(
            [
                (message["p_reported"] - states[receiver, 0]) / 100.0,
                (message["v_reported"] - states[receiver, 1]) / 35.0,
                (message["a_reported"] - states[receiver, 2]) / 6.0,
                max(0.0, message["delay"] * dt) / 2.0,
                float(message["packet_received"]),
                float(message["snr"]) / 30.0,
                float(message["delay"]) / 20.0,
                np.clip(r_p / 20.0, -5.0, 5.0),
                np.clip(r_v / 10.0, -5.0, 5.0),
                _topology_code(topology),
                sender / max(1, n - 1),
                receiver / max(1, n - 1),
            ]
        )
    return np.asarray(features, dtype=np.float32), np.asarray(residuals, dtype=np.float32)


def _infer_weights(
    method: str,
    messages: list[dict[str, Any]],
    states: np.ndarray,
    sensors: dict[int, tuple[float, float]],
    node_features: np.ndarray,
    edge_features: np.ndarray,
    residuals: np.ndarray,
    model: torch.nn.Module | None,
    config: dict[str, Any],
) -> tuple[np.ndarray, float]:
    if method == "no_v2v_acc":
        return np.zeros(len(messages)), 0.0
    if method == "raw_cacc":
        return np.ones(len(messages)), 0.0
    if method == "oracle_trust_cacc":
        return np.asarray([1.0 - float(m["attack_label"]) for m in messages]), 0.0
    if method == "chi2_cacc":
        comm = config["communication"]
        values = []
        for message in messages:
            sender, receiver = int(message["sender_id"]), int(message["receiver_id"])
            if sender == receiver - 1:
                gap_v2v = message["p_reported"] - states[receiver, 0] - config["vehicle"]["vehicle_length"]
                rel_v_v2v = message["v_reported"] - states[receiver, 1]
                gap_sensor, rel_v_sensor = sensors[receiver]
                values.append(
                    chi_square_reliability(
                        gap_v2v,
                        rel_v_v2v,
                        gap_sensor,
                        rel_v_sensor,
                        comm["sensor_gap_std"] ** 2 + comm["p_noise_std"] ** 2,
                        comm["sensor_rel_v_std"] ** 2 + comm["v_noise_std"] ** 2,
                    )
                )
            else:
                values.append(float(np.exp(-0.2 * message["delay"]) * (0.8 if message["packet_received"] else 0.3)))
        return np.asarray(values), 0.0
    if method == "residual_trust_cacc":
        values = [
            residual_reliability(
                float(residuals[k, 0]),
                float(residuals[k, 1]),
                alpha=0.08,
                quality=1.0 if message["packet_received"] else 0.4,
            )
            for k, message in enumerate(messages)
        ]
        return np.asarray(values), 0.0
    if method in NEURAL_METHODS:
        if model is None:
            raise ValueError(f"{method} requires a loaded trust model")
        edge_index = np.asarray(
            [[int(m["sender_id"]), int(m["receiver_id"])] for m in messages], dtype=np.int64
        )
        started = time.perf_counter()
        with torch.no_grad():
            values = model(
                torch.from_numpy(node_features),
                torch.from_numpy(edge_index),
                torch.from_numpy(edge_features),
            ).cpu().numpy()
        return values, time.perf_counter() - started
    raise ValueError(f"Unknown method: {method}")


def run_rollout(
    config: dict[str, Any],
    method: str,
    model: torch.nn.Module | None = None,
    collect_graphs: bool = False,
) -> RolloutResult:
    sim, vehicle, comm = config["simulation"], config["vehicle"], config["communication"]
    n, dt = int(sim["N"]), float(sim["dt"])
    steps = int(round(float(sim["T"]) / dt))
    rng = np.random.default_rng(int(sim["seed"]))
    states = initial_states(n, vehicle["v0"], vehicle["d0"], vehicle["h"], vehicle["vehicle_length"])
    history = [states.copy()]
    channel = V2VChannel(comm, config["attack"], dt, int(sim["seed"]))
    edge_pairs = communication_edges(n, comm["topology"])

    state_log = np.zeros((steps + 1, n, 3))
    command_log = np.zeros((steps, n))
    trust_log = np.zeros((steps, n, n))
    label_log = np.zeros((steps, n, n))
    mask_log = np.zeros((steps, n, n), dtype=bool)
    trusted_state_log = np.full((steps, n, 3), np.nan)
    shield_log = np.zeros((steps, n), dtype=bool)
    inference_log = np.zeros(steps)
    graph_records: list[dict[str, np.ndarray]] = []
    state_log[0] = states
    previous_messages: dict[tuple[int, int], dict[str, Any]] = {}

    dynamics = VehicleParams(
        v_max=vehicle["v_max"],
        tau=vehicle["tau"],
        a_min=vehicle["a_min"],
        a_max=vehicle["a_max"],
        jerk_max=vehicle.get("jerk_max"),
    )
    for step in range(steps):
        t = step * dt
        previous_states = history[-2] if len(history) > 1 else states
        messages = [channel.transmit(sender, receiver, t, history) for sender, receiver in edge_pairs]
        sensors = {
            receiver: noisy_sensor_estimate(
                states,
                receiver,
                vehicle["vehicle_length"],
                comm["sensor_gap_std"],
                comm["sensor_rel_v_std"],
                rng,
            )
            for receiver in range(1, n)
        }
        nodes = _node_features(states, previous_states)
        edge_features, residuals = _edge_features(messages, states, previous_messages, comm["topology"], dt)
        weights, inference_time = _infer_weights(
            method, messages, states, sensors, nodes, edge_features, residuals, model, config
        )
        inference_log[step] = inference_time
        commands = np.zeros(n)
        commands[0] = leader_command(sim.get("leader_profile", "brake"), t, rng)
        for receiver in range(1, n):
            indices = [k for k, message in enumerate(messages) if int(message["receiver_id"]) == receiver]
            receiver_messages = [messages[k] for k in indices]
            receiver_weights = weights[indices]
            if method == "no_v2v_acc":
                command = no_v2v_acc_command(
                    states[receiver, 1], sensors[receiver][0], sensors[receiver][1], config["controller"], vehicle
                )
                trust_sum = 0.0
                trusted_state = None
            else:
                command, trust_sum, trusted_state = trust_weighted_command(
                    states[receiver],
                    receiver_messages,
                    receiver_weights,
                    sensors[receiver],
                    config["controller"],
                    vehicle,
                )
            if trusted_state is not None:
                trusted_state_log[step, receiver] = trusted_state
            if method == "shielded_safegraph_cacc":
                command, shielded = shield_command(
                    command,
                    states[receiver],
                    sensors[receiver][0],
                    sensors[receiver][1],
                    trust_sum,
                    sensors[receiver],
                    config["controller"],
                    vehicle,
                    config["safety"],
                    dt,
                )
                shield_log[step, receiver] = shielded
            commands[receiver] = command
        for k, message in enumerate(messages):
            sender, receiver = int(message["sender_id"]), int(message["receiver_id"])
            # Matrix convention: W_t[i, j] is trust assigned by receiver i to sender j.
            trust_log[step, receiver, sender] = weights[k]
            label_log[step, receiver, sender] = 1.0 - float(message["attack_label"])
            mask_log[step, receiver, sender] = True
        if collect_graphs:
            graph_records.append(
                {
                    "node_features": nodes,
                    "edge_index": np.asarray(edge_pairs, dtype=np.int64),
                    "edge_features": edge_features,
                    "labels": np.asarray([1.0 - float(m["attack_label"]) for m in messages], dtype=np.float32),
                    "physics_energy": np.sum(residuals**2, axis=1).astype(np.float32),
                }
            )
        previous_messages = {
            (int(message["sender_id"]), int(message["receiver_id"])): dict(message) for message in messages
        }
        states = step_dynamics(states, commands, dt, dynamics)
        history.append(states.copy())
        state_log[step + 1] = states
        command_log[step] = commands
    return RolloutResult(
        time=np.arange(steps + 1) * dt,
        states=state_log,
        commands=command_log,
        trust=trust_log,
        labels=label_log,
        edge_mask=mask_log,
        trusted_states=trusted_state_log,
        shield_activations=shield_log,
        inference_times=inference_log,
        graph_records=graph_records,
    )
