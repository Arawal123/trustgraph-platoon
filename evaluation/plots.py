from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def plot_run(run_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    trajectory = np.load(run_dir / "trajectories.npz")
    trust_data = np.load(run_dir / "trust_scores.npz")
    time, states, commands = trajectory["time"], trajectory["states"], trajectory["commands"]
    with open(run_dir / "config_used.yaml", "r", encoding="utf-8") as handle:
        import yaml

        config = yaml.safe_load(handle)
    gaps = states[:, :-1, 0] - states[:, 1:, 0] - config["vehicle"]["vehicle_length"]
    desired = config["vehicle"]["d0"] + config["vehicle"]["h"] * states[:, 1:, 1]
    error = gaps - desired
    quantities = [
        ("gap_trajectories", gaps, "Gap (m)"),
        ("spacing_errors", error, "Spacing error (m)"),
        ("velocity_trajectories", states[:, :, 1], "Velocity (m/s)"),
        ("acceleration_trajectories", states[:, :, 2], "Acceleration (m/s2)"),
    ]
    for name, values, ylabel in quantities:
        fig, axis = plt.subplots(figsize=(9, 4.5))
        axis.plot(time[: values.shape[0]], values)
        axis.set(xlabel="Time (s)", ylabel=ylabel)
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=160)
        plt.close(fig)
    trust, mask = trust_data["trust"], trust_data["edge_mask"]
    edge_series = trust.transpose(1, 2, 0)[mask.any(axis=0)]
    fig, axis = plt.subplots(figsize=(10, 4.5))
    image = axis.imshow(edge_series, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
    axis.set(xlabel="Simulation step", ylabel="Communication edge")
    fig.colorbar(image, ax=axis, label="Trust")
    fig.tight_layout()
    fig.savefig(out_dir / "trust_heatmap.png", dpi=160)
    plt.close(fig)


def plot_summary(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "summary_by_attack.csv"
    if not summary_path.exists():
        from evaluation.aggregate_results import aggregate

        aggregate(results_dir, results_dir / "summary.csv", results_dir / "summary_latex.tex")
    frame = pd.read_csv(summary_path)
    for metric, label in [
        ("rms_spacing_error", "RMS spacing error"),
        ("minimum_gap", "Minimum gap (m)"),
        ("collision_count", "Collision count"),
    ]:
        pivot = frame.pivot(index="attack", columns="method", values=metric)
        axis = pivot.plot(kind="bar", figsize=(12, 5))
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.25)
        axis.figure.tight_layout()
        axis.figure.savefig(out_dir / f"{metric}_by_method_attack.png", dpi=160)
        plt.close(axis.figure)
    run_paths = list(results_dir.rglob("trajectories.npz"))
    if run_paths:
        plot_run(run_paths[0].parent, out_dir / "representative_run")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment plots.")
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()
    plot_summary(Path(args.results_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
