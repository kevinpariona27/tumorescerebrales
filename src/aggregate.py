"""Collect per-run result JSON files into flat tables.

Usage:
    .venv\\Scripts\\python.exe -m src.aggregate --results_dir results/group_cv

Writes ``runs.csv`` (one row per model x treatment x seed x fold) and
``summary.csv`` (mean and sample std per model x treatment) next to the runs.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

SKIP_FILES = {"comparison_summary.json", "run_config.json"}
METRICS = ["accuracy", "sensitivity", "specificity", "balanced_accuracy", "f1_score", "auc_roc"]
EFFICIENCY = ["latency_ms", "trainable_parameters", "total_parameters"]


def collect_runs(results_dir: Path) -> List[Dict]:
    """One flat record per run JSON found under ``results_dir``."""
    runs = []
    for path in sorted(Path(results_dir).rglob("*.json")):
        if path.name in SKIP_FILES:
            continue
        with open(path, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        if "model_key" not in res:
            continue
        row = {k: res.get(k) for k in ("model_key", "treatment", "seed", "fold", "lr")}
        row.update({m: res.get(m) for m in METRICS})
        eff = res.get("efficiency", {})
        row.update({e: eff.get(e) for e in EFFICIENCY})
        row["training_time_sec"] = res.get("training_time_sec")
        row["path"] = str(path)
        runs.append(row)
    return runs


def summarize_runs(runs: List[Dict]) -> List[Dict]:
    """Mean and sample standard deviation per model x treatment."""
    keys = sorted({(r["model_key"], r["treatment"]) for r in runs})
    summary = []
    for model_key, treatment in keys:
        subset = [r for r in runs if r["model_key"] == model_key and r["treatment"] == treatment]
        row = {"model_key": model_key, "treatment": treatment, "n_runs": len(subset)}
        for m in METRICS + EFFICIENCY:
            values = np.array([r[m] for r in subset if r.get(m) is not None], dtype=float)
            row[f"{m}_mean"] = float(values.mean()) if len(values) else None
            row[f"{m}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        summary.append(row)
    return summary


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate group-CV run results")
    parser.add_argument("--results_dir", type=str, default="results/group_cv")
    args = parser.parse_args()

    root = Path(args.results_dir)
    runs = collect_runs(root)
    summary = summarize_runs(runs)
    _write_csv(root / "runs.csv", runs)
    _write_csv(root / "summary.csv", summary)
    print(f"{len(runs)} runs -> {root / 'runs.csv'}")
    print(f"{'model':<14} {'treatment':<16} {'n':>3}  {'F1 (mean ± sd)':<18} {'Sens':<8} {'Spec':<8} {'AUC':<8}")
    for r in summary:
        sd = r["f1_score_std"] or 0.0
        print(f"{r['model_key']:<14} {r['treatment']:<16} {r['n_runs']:>3}  "
              f"{r['f1_score_mean']:.4f} ± {sd:.4f}    {r['sensitivity_mean']:.4f}   "
              f"{r['specificity_mean']:.4f}   {r['auc_roc_mean']:.4f}")


if __name__ == "__main__":
    main()
