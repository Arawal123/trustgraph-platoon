from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from evaluation.metrics import compute_metrics
from platoon.simulator import NEURAL_METHODS, run_rollout
from trust.safegraph import load_trust_model


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def configure_run(
    base: dict[str, Any], method: str, attack: str, seed: int, leader_profile: str | None = None
) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["simulation"]["seed"] = int(seed)
    if leader_profile:
        config["simulation"]["leader_profile"] = leader_profile
    config["attack"]["attack_type"] = attack
    config["attack"]["seed"] = int(seed)
    if attack == "none":
        config["attack"]["magnitude"] = 0.0
    return config


def execute_run(
    config: dict[str, Any],
    method: str,
    output: str | Path,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    model = load_trust_model(checkpoint, config) if method in NEURAL_METHODS else None
    started = time.perf_counter()
    result = run_rollout(config, method, model=model)
    metrics = compute_metrics(result, config)
    metrics["total_rollout_time"] = float(time.perf_counter() - started)
    metrics.update(
        method=method,
        attack=config["attack"]["attack_type"],
        seed=int(config["simulation"]["seed"]),
        leader_profile=config["simulation"].get("leader_profile", "brake"),
        N=int(config["simulation"]["N"]),
    )
    with open(output_path / "config_used.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    with open(output_path / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=True)
    pd.DataFrame([metrics]).to_csv(output_path / "metrics.csv", index=False)
    np.savez_compressed(
        output_path / "trajectories.npz",
        time=result.time,
        states=result.states,
        commands=result.commands,
        trusted_predecessor_states=result.trusted_states,
        shield_activations=result.shield_activations,
    )
    np.savez_compressed(
        output_path / "trust_scores.npz",
        trust=result.trust,
        labels=result.labels,
        edge_mask=result.edge_mask,
    )
    return metrics
