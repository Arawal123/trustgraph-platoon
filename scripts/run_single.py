from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.plots import plot_run
from evaluation.run_experiment import configure_run, execute_run, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one closed-loop platoon experiment.")
    parser.add_argument("--method", required=True)
    parser.add_argument("--attack", default="none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", default="results/single")
    parser.add_argument("--leader-profile")
    args = parser.parse_args()
    config = configure_run(load_config(args.config), args.method, args.attack, args.seed, args.leader_profile)
    metrics = execute_run(config, args.method, args.output, args.checkpoint)
    plot_run(Path(args.output), Path(args.output) / "figures")
    print(
        f"{args.method} attack={args.attack} rms={metrics['rms_spacing_error']:.3f} "
        f"min_gap={metrics['minimum_gap']:.3f} collisions={metrics['collision_count']}"
    )


if __name__ == "__main__":
    main()
