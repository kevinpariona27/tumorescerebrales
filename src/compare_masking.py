"""Compare the T3 grid trained on masked images (head only) with the original grid.

For every model, the masked and unmasked runs share seed and fold, so the
paired difference (masked - unmasked) is tested with the Nadeau-Bengio
corrected t-test, Holm-adjusted across models per metric. Sensitivity per
metadata subgroup shows whether masking closed the gap on the minority sources.

Usage:
    .venv\\Scripts\\python.exe -m src.compare_masking
"""

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.clinical import load_prob_runs, subgroup_performance
from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.stats import corrected_resampled_ttest, holm, load_runs, split_sizes

TREATMENT = "t3_full"


def paired_condition_tests(unmasked: pd.DataFrame, masked: pd.DataFrame, metrics: Sequence[str],
                           n_train: float, n_test: float) -> pd.DataFrame:
    """masked - unmasked per model and metric, paired on (seed, fold)."""
    rows = []
    for metric in metrics:
        block = []
        for m in sorted(set(masked.model_key) & set(unmasked.model_key)):
            a = masked[masked.model_key == m].set_index(["seed", "fold"])[metric]
            b = unmasked[unmasked.model_key == m].set_index(["seed", "fold"])[metric]
            pair = pd.concat({"masked": a, "unmasked": b}, axis=1).dropna()
            if len(pair) < 2:
                continue
            res = corrected_resampled_ttest((pair.masked - pair.unmasked).to_numpy(), n_train, n_test)
            block.append({"metric": metric, "model_key": m, "n_pairs": len(pair),
                          "unmasked_mean": pair.unmasked.mean(), "masked_mean": pair.masked.mean(), **res})
        if block:
            for row, p in zip(block, holm([r["p"] for r in block])):
                row["p_holm"] = p
            rows.extend(block)
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame, fmt: str = ".4g") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, fmt) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Masked vs unmasked T3 comparison")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--unmasked_dir", type=str, default="results/group_cv")
    parser.add_argument("--masked_dir", type=str, default="results/masked/group_cv")
    parser.add_argument("--metadata", type=str, default="results/clinical/metadata.csv")
    parser.add_argument("--output_dir", type=str, default="results/masked")
    args = parser.parse_args()

    cfg = load_config(args.config)
    unmasked = load_runs(resolve_path(args.unmasked_dir))
    masked = load_runs(resolve_path(args.masked_dir))
    unmasked = unmasked[unmasked.treatment == TREATMENT]
    masked = masked[masked.treatment == TREATMENT]
    n_train, n_test = split_sizes(cfg, sorted(int(s) for s in masked.seed.unique()))
    tests = paired_condition_tests(unmasked, masked, ["f1_score", "sensitivity", "specificity"], n_train, n_test)

    meta = pd.read_csv(resolve_path(args.metadata))
    sub_u = subgroup_performance(load_prob_runs(resolve_path(args.unmasked_dir)), meta, TREATMENT)
    sub_m = subgroup_performance(load_prob_runs(resolve_path(args.masked_dir)), meta, TREATMENT)
    subgroups = sub_u.merge(sub_m, on=["model_key", "subgroup", "n_tumor", "n_healthy"],
                            suffixes=("_unmasked", "_masked"), how="inner")

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(out_dir / "masking_tests.csv", index=False)
    subgroups.to_csv(out_dir / "masking_subgroups.csv", index=False)
    report = [
        "# Masked (head only) vs original T3", "",
        f"Runs: masked {len(masked)}, unmasked {len(unmasked)}. Same tuned LRs; masking is the only change.",
        "Nadeau-Bengio corrected t-test on masked - unmasked, Holm across models per metric.", "",
        _md(tests[["metric", "model_key", "n_pairs", "unmasked_mean", "masked_mean", "mean_diff", "ci_low",
                   "ci_high", "p", "p_holm"]]), "",
        "## Per metadata subgroup (pooled over seeds and folds, threshold 0.5)", "",
        _md(subgroups[["model_key", "subgroup", "n_tumor", "n_healthy", "sensitivity_unmasked",
                       "sensitivity_masked", "specificity_unmasked", "specificity_masked"]], ".3f"),
    ]
    (out_dir / "masking_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
