from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.aggregate_results import aggregate
from evaluation.run_experiment import configure_run, execute_run, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the main SafeGraph-CAV comparison.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--attacks", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", default="results/main")
    args = parser.parse_args()
    base = load_config(args.config)
    for method in args.methods:
        for attack in args.attacks:
            for seed in args.seeds:
                target = Path(args.output) / f"{method}__{attack}__seed{seed}"
                execute_run(configure_run(base, method, attack, seed), method, target, args.checkpoint)
    aggregate(Path(args.output), Path(args.output) / "summary.csv", Path(args.output) / "summary_latex.tex")


if __name__ == "__main__":
    main()
