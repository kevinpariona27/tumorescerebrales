"""Confidence intervals for the latency hypotheses (H2a-H2c).

The Phase 3 benchmark times each model in one block, so it gives point
estimates only. Here every model is timed in ``rounds``; in each round the
model order is shuffled, so slow drifts of the GPU (clock, temperature) hit all
models alike and rounds act as paired blocks. Inference uses the bootstrap over
rounds:

- H2a: 95% CI of MobileNetV4's median latency; supported if the upper bound < 5 ms.
- H2b: paired 95% CI of the latency difference against RepViT and SHViT.
- H2c: how often each model is on the F1-latency Pareto frontier when both the
  rounds (latency) and the 15 masked T3 runs (macro-F1) are resampled.

Usage:
    .venv\\Scripts\\python.exe -m src.latency_ci
"""

import argparse
from pathlib import Path
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd
import torch

from src.benchmark import build_deploy_model, check_gpu_idle, query_gpu_utilization, time_torch
from src.config import resolve_path
from src.stats import load_runs, pareto_front

MODELS = ["mobilenetv4", "repvit", "shvit", "mobilenetv3", "resnet18"]
PROPOSED = ["mobilenetv4", "repvit", "shvit"]
THRESHOLD_MS = 5.0


def round_medians(times: pd.DataFrame) -> pd.DataFrame:
    """Median latency per round (rows) and model (columns)."""
    return times.groupby(["round", "model_key"]).ms.median().unstack("model_key")


def bootstrap_ci(values: np.ndarray, stat: Callable = np.median, n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    draws = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"value": float(stat(values)), "ci_low": float(lo), "ci_high": float(hi)}


def paired_difference_ci(rm: pd.DataFrame, a: str, b: str, n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Median over rounds of latency(a) - latency(b), measured in the same round."""
    return bootstrap_ci((rm[a] - rm[b]).to_numpy(), np.median, n_boot, seed)


def pareto_frequency(rm: pd.DataFrame, f1: Dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Fraction of bootstrap draws in which each model of ``f1`` is on the Pareto frontier."""
    rng = np.random.default_rng(seed)
    models = list(f1)
    hits = np.zeros(len(models))
    lat_values = rm[models].to_numpy()
    for _ in range(n_boot):
        lat = np.median(lat_values[rng.integers(0, len(lat_values), len(lat_values))], axis=0)
        score = np.array([np.mean(f1[m][rng.integers(0, len(f1[m]), len(f1[m]))]) for m in models])
        hits += pareto_front(lat, score)
    return {m: float(h / n_boot) for m, h in zip(models, hits)}


def measure(models: Sequence[str], rounds: int, runs: int, warmup: int, seed: int) -> pd.DataFrame:
    device = torch.device("cuda")
    nets = {m: build_deploy_model(m)[0] for m in models}
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(rounds):
        for m in rng.permutation(list(models)):
            for i, t in enumerate(time_torch(nets[m], device, batch_size=1, warmup=warmup, runs=runs)):
                rows.append({"round": r, "model_key": m, "iter": i, "ms": t})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap CIs for the latency hypotheses")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--runs", type=int, default=30, help="Timed forward passes per model and round")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--masked_dir", type=str, default="results/masked/group_cv")
    parser.add_argument("--output_dir", type=str, default="results/latency_ci")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_gpu_idle(query_gpu_utilization(), force=args.force)
    times = measure(args.models, args.rounds, args.runs, args.warmup, args.seed)
    times.to_csv(out_dir / "raw_times.csv", index=False)
    rm = round_medians(times)

    ci = pd.DataFrame([{"model_key": m, **bootstrap_ci(rm[m].to_numpy())} for m in args.models])
    ci["p95_all_ms"] = [float(np.percentile(times[times.model_key == m].ms, 95)) for m in args.models]
    ci.to_csv(out_dir / "median_ci.csv", index=False)

    paired = pd.DataFrame([{"a": "mobilenetv4", "b": b, **paired_difference_ci(rm, "mobilenetv4", b)}
                           for b in args.models if b != "mobilenetv4"])
    paired.to_csv(out_dir / "paired_differences.csv", index=False)

    runs = load_runs(resolve_path(args.masked_dir))
    runs = runs[runs.treatment == "t3_full"]
    f1 = {m: runs[runs.model_key == m].f1_score.to_numpy() for m in args.models}
    freq = pd.DataFrame([
        {"set": "proposed", **pareto_frequency(rm, {m: f1[m] for m in PROPOSED})},
        {"set": "all", **pareto_frequency(rm, f1)},
    ])
    freq.to_csv(out_dir / "pareto_frequency.csv", index=False)

    mnv4 = ci.set_index("model_key").loc["mobilenetv4"]
    lines = ["# Latency CIs (GPU, PyTorch FP32, batch 1)", "",
             f"{args.rounds} rounds x {args.runs} timed passes per model, shuffled order per round; "
             "bootstrap over rounds (5,000 draws).", "",
             "## Median latency per model (ms)", "", _md(ci), "",
             "## Paired difference MobileNetV4 - other (ms, median over rounds)", "",
             _md(paired), "",
             "## Pareto frontier frequency (bootstrap of rounds and of the 15 masked T3 runs)", "",
             _md(freq), "",
             f"H2a: MobileNetV4 median {mnv4.value:.2f} ms, 95% CI [{mnv4.ci_low:.2f}, {mnv4.ci_high:.2f}]; "
             f"upper bound < {THRESHOLD_MS} ms: {mnv4.ci_high < THRESHOLD_MS}."]
    (out_dir / "latency_ci_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
