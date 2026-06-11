from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def aggregate(results_dir: Path, out_csv: Path, out_latex: Path) -> pd.DataFrame:
    rows = []
    for path in results_dir.rglob("metrics.json"):
        with open(path, "r", encoding="utf-8") as handle:
            row = json.load(handle)
        row["run_dir"] = str(path.parent)
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {results_dir}")
    frame = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    numeric = frame.select_dtypes(include="number").columns.tolist()
    grouped = frame.groupby(["method", "attack"], as_index=False)[numeric].mean()
    grouped.to_csv(results_dir / "summary_by_attack.csv", index=False)
    frame.groupby("method", as_index=False)[numeric].mean().to_csv(results_dir / "summary_by_method.csv", index=False)
    with open(out_latex, "w", encoding="utf-8") as handle:
        handle.write(
            grouped[
                ["method", "attack", "rms_spacing_error", "minimum_gap", "collision_count", "false_trust_rate"]
            ].to_latex(index=False, float_format="%.3f")
        )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment metrics.")
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_latex", required=True)
    args = parser.parse_args()
    aggregate(Path(args.results_dir), Path(args.out_csv), Path(args.out_latex))


if __name__ == "__main__":
    main()
