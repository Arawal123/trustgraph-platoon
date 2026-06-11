from __future__ import annotations

from typing import Any

import numpy as np

from platoon.spacing_policy import physical_gaps, spacing_errors
from platoon.simulator import RolloutResult


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    comparisons = (positives[:, None] > negatives[None, :]).mean()
    ties = (positives[:, None] == negatives[None, :]).mean()
    return float(comparisons + 0.5 * ties)


def _calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    error = 0.0
    for lower in np.linspace(0.0, 1.0, bins, endpoint=False):
        upper = lower + 1.0 / bins
        mask = (scores >= lower) & (scores < upper if upper < 1.0 else scores <= upper)
        if mask.any():
            error += mask.mean() * abs(scores[mask].mean() - labels[mask].mean())
    return float(error)


def compute_metrics(result: RolloutResult, config: dict[str, Any]) -> dict[str, Any]:
    states, commands = result.states, result.commands
    vehicle, safety = config["vehicle"], config["safety"]
    dt = float(config["simulation"]["dt"])
    gaps = np.asarray([physical_gaps(frame, vehicle["vehicle_length"]) for frame in states])
    errors = np.asarray(
        [spacing_errors(frame, vehicle["d0"], vehicle["h"], vehicle["vehicle_length"]) for frame in states]
    )
    velocity_errors = states[:, :-1, 1] - states[:, 1:, 1]
    closing = np.maximum(0.0, states[:, 1:, 1] - states[:, :-1, 1])
    ttc = np.divide(gaps, closing, out=np.full_like(gaps, np.inf), where=closing > 1e-8)
    finite_ttc = ttc[np.isfinite(ttc)]
    jerk = np.diff(states[:, :, 2], axis=0) / dt
    max_per_vehicle = np.max(np.abs(errors), axis=0)
    ratios = max_per_vehicle[1:] / np.maximum(max_per_vehicle[:-1], 1e-8)

    mask = result.edge_mask
    labels = result.labels[mask].astype(int)
    scores = result.trust[mask]
    predicted = scores >= 0.5
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    metrics: dict[str, Any] = {
        "rms_spacing_error": float(np.sqrt(np.mean(errors**2))),
        "max_abs_spacing_error": float(np.max(np.abs(errors))),
        "mean_abs_velocity_error": float(np.mean(np.abs(velocity_errors))),
        "leader_velocity_tracking_error": float(np.mean(np.abs(states[:, 0, 1] - states[0, 0, 1]))),
        "acceleration_energy_mean": float(np.mean(states[:, :, 2] ** 2)),
        "jerk_mean": float(np.mean(np.abs(jerk))),
        "control_input_energy": float(np.mean(commands**2)),
        "minimum_gap": float(np.min(gaps)),
        "unsafe_gap_violation_count": int(np.sum(gaps < safety["d_min"])),
        "unsafe_gap_violation_rate": float(np.mean(gaps < safety["d_min"])),
        "minimum_ttc": float(np.min(finite_ttc)) if finite_ttc.size else float("inf"),
        "ttc_violation_count": int(np.sum(ttc < safety["ttc_min"])),
        "collision_count": int(np.sum(gaps <= 0.0)),
        "crash_metric": float(np.sum(np.maximum(0.0, -gaps))),
        "max_spacing_error_per_vehicle": max_per_vehicle.tolist(),
        "disturbance_amplification_per_vehicle": ratios.tolist(),
        "disturbance_amplification_ratio": float(np.max(ratios)) if ratios.size else 0.0,
        "string_stable": bool(np.all(ratios <= 1.0)),
        "edge_trust_bce": float(
            -np.mean(labels * np.log(np.clip(scores, 1e-7, 1.0)) + (1 - labels) * np.log(np.clip(1 - scores, 1e-7, 1.0)))
        ),
        "edge_trust_mse": float(np.mean((scores - labels) ** 2)),
        "trust_precision": float(precision),
        "trust_recall": float(recall),
        "trust_f1": float(2 * precision * recall / max(1e-8, precision + recall)),
        "trust_roc_auc": _binary_auc(labels, scores),
        "false_trust_rate": float(fp / max(1, fp + tn)),
        "false_alarm_rate": float(fn / max(1, fn + tp)),
        "calibration_error": _calibration_error(labels, scores),
        "mean_inference_time_step": float(np.mean(result.inference_times)),
        "shield_activation_count": int(result.shield_activations.sum()),
    }
    return metrics
