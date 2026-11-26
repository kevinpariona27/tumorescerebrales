"""Phase 4 statistical analysis of the group cross-validation grid.

Inputs are the per-run JSON files of the grid (results/group_cv/seed*/...)
and the efficiency benchmark (results/efficiency/benchmark.json). Outputs go
to results/stats/: CSV tables, figures and a Markdown report.

Analyses (primary metric macro-F1, also sensitivity):
  * two-way repeated-measures ANOVA, model x treatment, blocks = seed x fold,
    with partial eta squared and Greenhouse-Geisser corrected p-values;
  * Friedman test + Nemenyi post-hoc per treatment;
  * Nadeau-Bengio corrected resampled t-test for paired comparisons, Holm
    adjusted per family, with corrected 95% confidence intervals;
  * exact McNemar per seed x fold on the shared test images (Holm across the
    15 folds) and per seed on all images (each seed's 5 test folds partition
    the dataset);
  * Pareto frontier of F1 vs measured latency, and the H2 latency check.

Cross-validation folds share training data, so ANOVA and Friedman p-values are
optimistic; the corrected t-test is the primary inference.

Usage:
    .venv\\Scripts\\python.exe -m src.stats
"""

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.linalg import helmert

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.splits import load_fold, splits_file_for_seed

SKIP_FILES = {"comparison_summary.json", "run_config.json"}
TREATMENT_ORDER = ["t1_frozen", "t2_unfreeze_25", "t3_full"]
HYBRID = ("ghasemi_hybrid", "hybrid_hybrid")
ALPHA = 0.05


# ---------------------------------------------------------------- statistics

def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def corrected_resampled_ttest(diffs: Sequence[float], n_train: float, n_test: float,
                              alpha: float = ALPHA) -> Dict:
    """Nadeau & Bengio (2003) corrected repeated-CV t-test (Bouckaert & Frank form).

    The variance of the J paired differences is inflated by (1/J + n_test/n_train)
    to account for the overlap between training sets of different folds.
    """
    d = np.asarray(diffs, dtype=float)
    j = len(d)
    mean = float(d.mean())
    var = float(d.var(ddof=1)) if j > 1 else 0.0
    se = float(np.sqrt((1.0 / j + n_test / n_train) * var))
    df = j - 1
    if se == 0.0:
        p = 1.0 if mean == 0.0 else 0.0
        return {"mean_diff": mean, "t": float("inf") if mean else 0.0, "df": df, "p": p,
                "ci_low": mean, "ci_high": mean, "se": 0.0}
    t = mean / se
    half = float(sps.t.ppf(1 - alpha / 2, df)) * se
    return {"mean_diff": mean, "t": float(t), "df": df, "p": float(2 * sps.t.sf(abs(t), df)),
            "ci_low": mean - half, "ci_high": mean + half, "se": se}


def corrected_mean_ci(values: Sequence[float], n_train: float, n_test: float,
                      alpha: float = ALPHA) -> Tuple[float, float]:
    """95% CI of a CV mean with the Nadeau-Bengio variance correction."""
    res = corrected_resampled_ttest(values, n_train, n_test, alpha)
    return res["ci_low"], res["ci_high"]


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict:
    """Exact (binomial) McNemar test on the discordant pairs (only A or only B correct)."""
    ok_a = np.asarray(pred_a) == np.asarray(y_true)
    ok_b = np.asarray(pred_b) == np.asarray(y_true)
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    p = 1.0 if b + c == 0 else float(sps.binomtest(b, b + c, 0.5).pvalue)
    return {"only_a_correct": b, "only_b_correct": c, "p": p}


def friedman_nemenyi(scores: np.ndarray, names: Sequence[str], alpha: float = ALPHA) -> Dict:
    """Friedman test over blocks (rows) x methods (columns), Nemenyi post-hoc.

    Rank 1 is the best (highest score); ties get average ranks.
    """
    scores = np.asarray(scores, dtype=float)
    n, k = scores.shape
    ranks = np.vstack([sps.rankdata(-row) for row in scores])
    avg = ranks.mean(axis=0)
    if np.allclose(scores, scores[:, :1]):
        stat, p = 0.0, 1.0
    else:
        stat, p = sps.friedmanchisquare(*scores.T)
    scale = np.sqrt(k * (k + 1) / (6.0 * n))
    q_alpha = float(sps.studentized_range.ppf(1 - alpha, k, np.inf)) / np.sqrt(2)
    pairwise = np.ones((k, k))
    for i, j in itertools.combinations(range(k), 2):
        z = abs(avg[i] - avg[j]) / scale
        pairwise[i, j] = pairwise[j, i] = float(sps.studentized_range.sf(z * np.sqrt(2), k, np.inf))
    return {"names": list(names), "statistic": float(stat), "p": float(p), "avg_ranks": avg,
            "cd": q_alpha * scale, "pairwise_p": pairwise, "n_blocks": n}


def _gg_epsilon(subject_data: np.ndarray, contrasts: np.ndarray) -> float:
    """Greenhouse-Geisser epsilon from per-subject condition means."""
    cov = np.cov(contrasts @ subject_data.T)
    cov = np.atleast_2d(cov)
    tr = np.trace(cov)
    denom = cov.shape[0] * np.trace(cov @ cov)
    return 1.0 if denom == 0 else float(tr ** 2 / denom)


def rm_anova_two_way(y: np.ndarray) -> Dict[str, Dict]:
    """Two-way fully within-subject ANOVA on y with shape (subjects, A, B)."""
    y = np.asarray(y, dtype=float)
    n, a, b = y.shape
    gm = y.mean()
    m_s, m_a, m_b = y.mean(axis=(1, 2)), y.mean(axis=(0, 2)), y.mean(axis=(0, 1))
    m_sa, m_sb, m_ab = y.mean(axis=2), y.mean(axis=1), y.mean(axis=0)

    ss = {
        "A": n * b * np.sum((m_a - gm) ** 2),
        "B": n * a * np.sum((m_b - gm) ** 2),
        "AB": n * np.sum((m_ab - m_a[:, None] - m_b[None, :] + gm) ** 2),
        "S": a * b * np.sum((m_s - gm) ** 2),
        "AxS": b * np.sum((m_sa - m_s[:, None] - m_a[None, :] + gm) ** 2),
        "BxS": a * np.sum((m_sb - m_s[:, None] - m_b[None, :] + gm) ** 2),
    }
    resid = (y - m_sa[:, :, None] - m_sb[:, None, :] - m_ab[None, :, :]
             + m_s[:, None, None] + m_a[None, :, None] + m_b[None, None, :] - gm)
    ss["ABxS"] = np.sum(resid ** 2)
    df = {"A": a - 1, "B": b - 1, "AB": (a - 1) * (b - 1), "S": n - 1,
          "AxS": (a - 1) * (n - 1), "BxS": (b - 1) * (n - 1), "ABxS": (a - 1) * (b - 1) * (n - 1)}
    ca, cb = helmert(a), helmert(b)
    eps = {"A": _gg_epsilon(m_sa, ca), "B": _gg_epsilon(m_sb, cb),
           "AB": _gg_epsilon(y.reshape(n, a * b), np.kron(ca, cb))}

    out = {}
    for eff, err in (("A", "AxS"), ("B", "BxS"), ("AB", "ABxS")):
        ms_eff, ms_err = ss[eff] / df[eff], ss[err] / df[err]
        f = ms_eff / ms_err if ms_err > 0 else float("inf")
        e = eps[eff]
        out[eff] = {"ss": float(ss[eff]), "df": df[eff], "df_error": df[err], "F": float(f),
                    "p": float(sps.f.sf(f, df[eff], df[err])),
                    "gg_epsilon": e, "p_gg": float(sps.f.sf(f, e * df[eff], e * df[err])),
                    "partial_eta2": float(ss[eff] / (ss[eff] + ss[err]))}
    for key in ("S", "AxS", "BxS", "ABxS"):
        out[key] = {"ss": float(ss[key]), "df": df[key]}
    return out


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 0,
                      alpha: float = ALPHA) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean (descriptive: runs are not independent)."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def pareto_front(latency: np.ndarray, score: np.ndarray) -> np.ndarray:
    """True where no other point is at least as fast and as good, and strictly better in one."""
    lat, sc = np.asarray(latency, dtype=float), np.asarray(score, dtype=float)
    mask = np.ones(len(lat), dtype=bool)
    for i in range(len(lat)):
        dominated = (lat <= lat[i]) & (sc >= sc[i]) & ((lat < lat[i]) | (sc > sc[i]))
        mask[i] = not dominated.any()
    return mask


# ---------------------------------------------------------------- data

def load_runs(results_dir: Path) -> pd.DataFrame:
    """One row per run with metrics and test predictions."""
    rows = []
    for path in sorted(Path(results_dir).glob("seed*/*/fold*/*.json")):
        if path.name in SKIP_FILES:
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        if "model_key" not in res or "test_probs" not in res:
            continue
        probs = np.asarray(res["test_probs"], dtype=float)
        rows.append({
            "model_key": res["model_key"], "treatment": res["treatment"],
            "seed": int(res["seed"]), "fold": int(res["fold"]),
            "f1_score": res["f1_score"], "sensitivity": res["sensitivity"],
            "specificity": res["specificity"], "balanced_accuracy": res["balanced_accuracy"],
            "auc_roc": res["auc_roc"],
            "y_true": np.asarray(res["test_labels"], dtype=int),
            "y_pred": probs.argmax(axis=1), "paths": tuple(res["test_paths"]),
        })
    return pd.DataFrame(rows)


def split_sizes(cfg: Dict, seeds: Sequence[int]) -> Tuple[float, float]:
    """Mean training and test partition sizes over every seed x fold."""
    splits_dir = resolve_path(cfg["splits"]["output_dir"])
    data_dir = Path(cfg["data"]["dataset_dir"])
    n_train, n_test = [], []
    for seed in seeds:
        path = splits_file_for_seed(splits_dir, seed)
        n_folds = int(json.loads(path.read_text(encoding="utf-8"))["meta"]["n_folds"])
        for k in range(n_folds):
            fold = load_fold(path, k, data_dir)
            n_train.append(len(fold["train"][0]))
            n_test.append(len(fold["test"][0]))
    return float(np.mean(n_train)), float(np.mean(n_test))


def _series(runs: pd.DataFrame, cfg: Tuple[str, str], metric: str) -> pd.Series:
    sub = runs[(runs.model_key == cfg[0]) & (runs.treatment == cfg[1])]
    return sub.set_index(["seed", "fold"])[metric].sort_index()


def _label(cfg: Tuple[str, str]) -> str:
    return cfg[0] if cfg == HYBRID else f"{cfg[0]}/{cfg[1]}"


def comparison_plan(models: Sequence[str], baselines: Sequence[str], treatments: Sequence[str],
                    has_hybrid: bool) -> List[Tuple[str, Tuple[str, str], Tuple[str, str]]]:
    """(family, A, B) pairs. Differences are always A - B."""
    plan = []
    if "mobilenetv4" in models:
        for t in treatments:
            for m in ("repvit", "shvit"):
                if m in models:
                    plan.append(("H1", (m, t), ("mobilenetv4", t)))
    everyone = list(models) + list(baselines)
    for t in treatments:
        for a, b in itertools.combinations(everyone, 2):
            plan.append((f"models_{t}", (a, t), (b, t)))
    for m in everyone:
        for t_hi, t_lo in (("t2_unfreeze_25", "t1_frozen"), ("t3_full", "t2_unfreeze_25"),
                           ("t3_full", "t1_frozen")):
            if t_hi in treatments and t_lo in treatments:
                plan.append(("treatments", (m, t_hi), (m, t_lo)))
    if has_hybrid and "t3_full" in treatments:
        for m in everyone:
            plan.append(("hybrid", (m, "t3_full"), HYBRID))
    return plan


# ---------------------------------------------------------------- analyses

def anova_table(runs: pd.DataFrame, models: Sequence[str], treatments: Sequence[str], metric: str) -> pd.DataFrame:
    blocks = sorted(set(zip(runs.seed, runs.fold)))
    y = np.empty((len(blocks), len(models), len(treatments)))
    for i, m in enumerate(models):
        for j, t in enumerate(treatments):
            y[:, i, j] = _series(runs, (m, t), metric).reindex(blocks).to_numpy()
    if np.isnan(y).any():
        raise ValueError(f"incomplete grid for the ANOVA ({metric})")
    # With a single treatment only the model effect is defined (one-way repeated measures).
    effects = ("A", "B", "AB") if len(treatments) > 1 else ("A",)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = rm_anova_two_way(y)
    names = {"A": "model", "B": "treatment", "AB": "model x treatment"}
    return pd.DataFrame([{"metric": metric, "effect": names[k], **res[k]} for k in effects])


def friedman_tables(runs: pd.DataFrame, models: Sequence[str], treatments: Sequence[str],
                    metric: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    rank_rows, pair_rows, raw = [], [], {}
    for t in treatments:
        frame = pd.concat({m: _series(runs, (m, t), metric) for m in models}, axis=1).dropna()
        res = friedman_nemenyi(frame.to_numpy(), models)
        raw[t] = res
        for m, r in zip(models, res["avg_ranks"]):
            rank_rows.append({"metric": metric, "treatment": t, "model_key": m, "avg_rank": r,
                              "friedman_chi2": res["statistic"], "friedman_p": res["p"],
                              "nemenyi_cd": res["cd"], "n_blocks": res["n_blocks"]})
        for i, j in itertools.combinations(range(len(models)), 2):
            pair_rows.append({"metric": metric, "treatment": t, "a": models[i], "b": models[j],
                              "rank_diff": res["avg_ranks"][i] - res["avg_ranks"][j],
                              "nemenyi_p": res["pairwise_p"][i, j]})
    return pd.DataFrame(rank_rows), pd.DataFrame(pair_rows), raw


def corrected_ttests(runs: pd.DataFrame, plan, metric: str, n_train: float, n_test: float) -> pd.DataFrame:
    rows = []
    for family, a, b in plan:
        pair = pd.concat({"a": _series(runs, a, metric), "b": _series(runs, b, metric)}, axis=1).dropna()
        if len(pair) < 2:
            continue
        res = corrected_resampled_ttest((pair.a - pair.b).to_numpy(), n_train, n_test)
        naive_p = float(sps.ttest_rel(pair.a, pair.b).pvalue) if (pair.a - pair.b).std() > 0 else 1.0
        rows.append({"metric": metric, "family": family, "a": _label(a), "b": _label(b),
                     "mean_a": pair.a.mean(), "mean_b": pair.b.mean(), "n_pairs": len(pair),
                     **res, "p_naive": naive_p})
    df = pd.DataFrame(rows)
    df["p_holm"] = df.groupby("family")["p"].transform(lambda s: holm(s.to_numpy()))
    df["significant"] = df["p_holm"] < ALPHA
    return df


def _check_pair(ra, rb) -> None:
    if ra.paths != rb.paths or not np.array_equal(ra.y_true, rb.y_true):
        raise ValueError(f"test sets differ for seed {ra.seed} fold {ra.fold}")


def mcnemar_tables(runs: pd.DataFrame, plan) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows, seed_rows = [], []
    index = {(r.model_key, r.treatment, r.seed, r.fold): r for r in runs.itertuples(index=False)}
    seeds = sorted(runs.seed.unique())
    for family, a, b in plan:
        per_fold = []
        for seed in seeds:
            pooled = {"y": [], "a": [], "b": []}
            for fold in sorted(runs[runs.seed == seed].fold.unique()):
                ra, rb = index.get((*a, seed, fold)), index.get((*b, seed, fold))
                if ra is None or rb is None:
                    continue
                _check_pair(ra, rb)
                res = mcnemar_exact(ra.y_true, ra.y_pred, rb.y_pred)
                per_fold.append({"family": family, "a": _label(a), "b": _label(b), "seed": seed,
                                 "fold": fold, **res})
                pooled["y"].append(ra.y_true)
                pooled["a"].append(ra.y_pred)
                pooled["b"].append(rb.y_pred)
            if pooled["y"]:
                res = mcnemar_exact(*(np.concatenate(pooled[k]) for k in ("y", "a", "b")))
                seed_rows.append({"family": family, "a": _label(a), "b": _label(b), "seed": seed,
                                  "n_images": int(sum(len(y) for y in pooled["y"])), **res})
        if per_fold:
            adj = holm([r["p"] for r in per_fold])
            for r, p in zip(per_fold, adj):
                r["p_holm_folds"] = p
            fold_rows.extend(per_fold)
    seeds_df = pd.DataFrame(seed_rows)
    if not seeds_df.empty:
        seeds_df["p_holm_seeds"] = seeds_df.groupby(["a", "b"])["p"].transform(lambda s: holm(s.to_numpy()))
    return pd.DataFrame(fold_rows), seeds_df


def summary_with_ci(runs: pd.DataFrame, metrics: Sequence[str], n_train: float, n_test: float) -> pd.DataFrame:
    rows = []
    for (m, t), sub in runs.groupby(["model_key", "treatment"]):
        row = {"model_key": m, "treatment": t, "n_runs": len(sub)}
        for metric in metrics:
            x = sub[metric].to_numpy(dtype=float)
            lo, hi = corrected_mean_ci(x, n_train, n_test)
            blo, bhi = bootstrap_mean_ci(x)
            row.update({f"{metric}_mean": x.mean(), f"{metric}_sd": x.std(ddof=1),
                        f"{metric}_ci_nb_low": lo, f"{metric}_ci_nb_high": hi,
                        f"{metric}_ci_boot_low": blo, f"{metric}_ci_boot_high": bhi})
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_table(summary: pd.DataFrame, benchmark: Dict, treatment: str = "t3_full") -> pd.DataFrame:
    bench = pd.DataFrame(benchmark["results"])
    bench = bench[bench.batch == 1]
    perf = summary[summary.treatment == treatment].set_index("model_key")
    rows = []
    for (backend, precision), grp in bench.groupby(["backend", "precision"]):
        grp = grp[grp.model_key.isin(perf.index)].reset_index(drop=True)
        if grp.empty:
            continue
        f1 = perf.loc[grp.model_key, "f1_score_mean"].to_numpy()
        front = pareto_front(grp.median_ms.to_numpy(), f1)
        for i, r in grp.iterrows():
            p = perf.loc[r.model_key]
            rows.append({"backend": backend, "precision": precision, "model_key": r.model_key,
                         "latency_median_ms": r.median_ms, "latency_p25_ms": r.p25_ms,
                         "latency_p75_ms": r.p75_ms, "latency_p95_ms": r.p95_ms,
                         "gflops": r.gflops_per_image, "params_m": r.params_m,
                         "f1_mean": p.f1_score_mean, "f1_ci_low": p.f1_score_ci_nb_low,
                         "f1_ci_high": p.f1_score_ci_nb_high, "pareto": bool(front[i])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs

def plot_pareto(pareto: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("torch-gpu", "fp32"), ("onnx-cpu", "fp32")]
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4.2))
    for ax, (backend, precision) in zip(axes, panels):
        sub = pareto[(pareto.backend == backend) & (pareto.precision == precision)].sort_values("latency_median_ms")
        ax.errorbar(sub.latency_median_ms, sub.f1_mean,
                    xerr=[sub.latency_median_ms - sub.latency_p25_ms, sub.latency_p75_ms - sub.latency_median_ms],
                    yerr=[sub.f1_mean - sub.f1_ci_low, sub.f1_ci_high - sub.f1_mean],
                    fmt="none", ecolor="0.6", capsize=3, lw=1)
        for front, marker in ((True, "o"), (False, "x")):
            s = sub[sub.pareto == front]
            ax.scatter(s.latency_median_ms, s.f1_mean, marker=marker, s=40,
                       label="Pareto frontier" if front else "dominated")
        frontier = sub[sub.pareto]
        ax.step(frontier.latency_median_ms, frontier.f1_mean, where="post", lw=1, alpha=0.6)
        for r in sub.itertuples():
            ax.annotate(r.model_key, (r.latency_median_ms, r.f1_mean), textcoords="offset points",
                        xytext=(4, 4), fontsize=8)
        if backend == "torch-gpu":
            ax.axvline(5.0, ls="--", lw=0.8, color="0.4")
        ax.set_xlabel(f"Latency per image, batch 1, {backend} {precision} (median, IQR) [ms]")
        ax.set_ylabel("Test macro-F1, T3 (mean, corrected 95% CI)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_ranks(raw: Dict, metric: str, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(raw), 1, figsize=(7, 1.6 * len(raw)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (t, res) in zip(axes, raw.items()):
        order = np.argsort(res["avg_ranks"])
        ranks = res["avg_ranks"][order]
        ax.scatter(ranks, np.zeros_like(ranks))
        for r, name in zip(ranks, np.array(res["names"])[order]):
            ax.annotate(name, (r, 0), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8,
                        rotation=20)
        best = ranks[0]
        ax.plot([best, best + res["cd"]], [-0.5, -0.5], lw=3, color="0.3")
        ax.text(best + res["cd"] / 2, -0.95, f"CD = {res['cd']:.2f}", ha="center", fontsize=7)
        ax.set_yticks([])
        ax.set_ylim(-1.3, 1.3)
        ax.set_title(f"{t}: Friedman p = {res['p']:.2g}", fontsize=9, loc="left")
    axes[-1].set_xlabel(f"Average rank on {metric} (1 = best)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out_dir: Path, anova: pd.DataFrame, ranks: pd.DataFrame, ttests: pd.DataFrame,
                 mc_seeds: pd.DataFrame, mc_folds: pd.DataFrame, pareto: pd.DataFrame,
                 n_train: float, n_test: float) -> None:
    f1 = ttests[ttests.metric == "f1_score"]
    lines = [
        "# Phase 4 statistical report", "",
        f"Blocks: seed x fold (n = {int(ranks.n_blocks.max())}). Mean partition sizes: "
        f"train {n_train:.0f}, test {n_test:.0f} (Nadeau-Bengio ratio {n_test / n_train:.3f}).",
        "ANOVA and Friedman treat folds as independent blocks, so their p-values are optimistic;",
        "the corrected resampled t-test is the primary inference. Holm adjustment within each family.", "",
        "## Two-way repeated-measures ANOVA", "",
        _md_table(anova[["metric", "effect", "df", "df_error", "F", "p", "gg_epsilon", "p_gg", "partial_eta2"]], ".4g"),
        "", "## Friedman / Nemenyi average ranks", "",
        _md_table(ranks.pivot_table(index=["metric", "treatment"], columns="model_key", values="avg_rank")
                  .reset_index(), ".2f"),
        "", _md_table(ranks.groupby(["metric", "treatment"])[["friedman_chi2", "friedman_p", "nemenyi_cd"]]
                      .first().reset_index(), ".4g"),
    ]
    for family in ("H1", "treatments", "hybrid"):
        sub = f1[f1.family == family]
        if sub.empty:
            continue
        lines += ["", f"## Corrected t-test, macro-F1, family {family}", "",
                  _md_table(sub[["a", "b", "mean_diff", "ci_low", "ci_high", "p", "p_naive", "p_holm",
                                 "significant"]], ".4g")]
    h1_mc = mc_seeds[mc_seeds.family == "H1"]
    if not h1_mc.empty:
        sig = mc_folds[mc_folds.family == "H1"].groupby(["a", "b"]).apply(
            lambda g: int((g.p_holm_folds < ALPHA).sum()), include_groups=False).rename("folds_significant")
        lines += ["", "## McNemar, family H1 (per seed on all images)", "",
                  _md_table(h1_mc[["a", "b", "seed", "n_images", "only_a_correct", "only_b_correct", "p", "p_holm_seeds"]], ".4g"),
                  "", _md_table(sig.reset_index(), ".4g")]
    lines += ["", "## Pareto frontier (T3, batch 1)", "",
              _md_table(pareto[["backend", "precision", "model_key", "latency_median_ms", "latency_p95_ms",
                                "f1_mean", "f1_ci_low", "f1_ci_high", "pareto"]], ".4g")]
    mnv4 = pareto[(pareto.model_key == "mobilenetv4") & (pareto.backend == "torch-gpu") & (pareto.precision == "fp32")]
    if not mnv4.empty:
        r = mnv4.iloc[0]
        lines += ["", "## H2 check", "",
                  f"MobileNetV4 GPU FP32 batch 1: median {r.latency_median_ms:.2f} ms, p95 {r.latency_p95_ms:.2f} ms "
                  f"(< 5 ms: {r.latency_median_ms < 5.0}); on the GPU Pareto frontier: {bool(r.pareto)}."]
    (out_dir / "stats_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 statistical analysis")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--results_dir", type=str, default="results/group_cv")
    parser.add_argument("--benchmark", type=str, default="results/efficiency/benchmark.json")
    parser.add_argument("--output_dir", type=str, default="results/stats")
    parser.add_argument("--metrics", nargs="+", default=["f1_score", "sensitivity"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    models = list(cfg["training"]["models"])
    baselines = list(cfg["training"].get("baselines", []))
    everyone = models + baselines
    runs = load_runs(resolve_path(args.results_dir))
    treatments = [t for t in TREATMENT_ORDER if t in set(runs.treatment)]
    seeds = [int(s) for s in sorted(runs.seed.unique())]
    n_train, n_test = split_sizes(cfg, seeds)
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} runs, seeds {seeds}, treatments {treatments}, n_train {n_train:.0f}, n_test {n_test:.0f}")

    plan = comparison_plan(models, baselines, treatments, has_hybrid=HYBRID[0] in set(runs.model_key))
    anova, ranks, pairs, ttests = [], [], [], []
    for metric in args.metrics:
        anova.append(anova_table(runs, everyone, treatments, metric))
        r, p, raw = friedman_tables(runs, everyone, treatments, metric)
        ranks.append(r)
        pairs.append(p)
        plot_ranks(raw, metric, out_dir / f"friedman_ranks_{metric}.png")
        ttests.append(corrected_ttests(runs, plan, metric, n_train, n_test))
    anova, ranks, pairs, ttests = (pd.concat(x, ignore_index=True) for x in (anova, ranks, pairs, ttests))
    mc_folds, mc_seeds = mcnemar_tables(runs, plan)
    summary = summary_with_ci(runs, args.metrics, n_train, n_test)
    benchmark = json.loads(resolve_path(args.benchmark).read_text(encoding="utf-8"))
    pareto = pareto_table(summary, benchmark)

    for name, df in (("anova", anova), ("friedman_ranks", ranks), ("nemenyi_pairs", pairs),
                     ("corrected_ttests", ttests), ("mcnemar_folds", mc_folds), ("mcnemar_seeds", mc_seeds),
                     ("summary_ci", summary), ("pareto", pareto)):
        df.to_csv(out_dir / f"{name}.csv", index=False)
    plot_pareto(pareto, out_dir / "pareto_t3.png")
    write_report(out_dir, anova, ranks, ttests, mc_seeds, mc_folds, pareto, n_train, n_test)
    print(f"Wrote tables, figures and stats_report.md to {out_dir}")


if __name__ == "__main__":
    main()
