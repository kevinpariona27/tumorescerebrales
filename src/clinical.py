"""Phase 5: calibration, clinical operating points and metadata shortcut checks.

Works on the probabilities stored by the group CV grid; nothing is retrained.

  * Calibration of P(Tumor): ECE (15 equal-width bins), Brier score and
    reliability diagrams.
  * Operating points: sensitivity at a fixed specificity (0.95, 0.98). The
    threshold for fold k is chosen on the pooled predictions of the other
    folds of the same seed (out-of-fold), so the evaluated fold never sets its
    own threshold. ROC values on the fold itself are reported as optimistic
    reference only. The grid did not store validation probabilities, so no
    temperature scaling is fitted.
  * Metadata shortcut: a random forest that only sees file metadata (size,
    format, colour mode), trained on the same group folds. Accuracy well above
    0.5 means acquisition properties alone predict the label.
  * Model performance per metadata subgroup (pooled over seeds and folds).

Usage:
    .venv\\Scripts\\python.exe -m src.clinical
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.splits import splits_file_for_seed

SKIP_FILES = {"comparison_summary.json", "run_config.json"}
SPEC_TARGETS = (0.95, 0.98)
COMMON_SIZES = {(640, 640), (512, 512)}


# ---------------------------------------------------------------- calibration

def _bin_index(p: np.ndarray, n_bins: int) -> np.ndarray:
    return np.minimum((np.asarray(p, dtype=float) * n_bins).astype(int), n_bins - 1)


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> List[Dict]:
    """Non-empty equal-width bins of P(positive): mean prediction vs observed rate."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    idx = _bin_index(p, n_bins)
    out = []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            out.append({"bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "count": int(sel.sum()),
                        "mean_pred": float(p[sel].mean()), "frac_pos": float(y[sel].mean())})
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    n = len(y)
    return float(sum(b["count"] / n * abs(b["frac_pos"] - b["mean_pred"]) for b in reliability_bins(y, p, n_bins)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


# ---------------------------------------------------------------- operating points

def sens_spec(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    """Tumor is predicted when P(Tumor) >= threshold."""
    y, pred = np.asarray(y), np.asarray(p) >= threshold
    return {"sensitivity": float(pred[y == 1].mean()), "specificity": float((~pred[y == 0]).mean())}


def threshold_for_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Lowest threshold whose specificity on (y, p) is at least ``target``."""
    neg = np.sort(np.asarray(p, dtype=float)[np.asarray(y) == 0])
    k = math.ceil(target * len(neg) - 1e-9)
    if k <= 0:
        return 0.0
    return float(np.nextafter(neg[k - 1], np.inf))


def sensitivity_at_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """ROC sensitivity at ``target`` specificity, measured on the same data (optimistic)."""
    return sens_spec(y, p, threshold_for_specificity(y, p, target))["sensitivity"]


def out_of_fold_threshold(folds: Dict[int, Tuple[np.ndarray, np.ndarray]], k: int, target: float) -> float:
    """Threshold for fold ``k`` chosen on the pooled predictions of every other fold."""
    others = [folds[j] for j in folds if j != k]
    y = np.concatenate([o[0] for o in others])
    p = np.concatenate([o[1] for o in others])
    return threshold_for_specificity(y, p, target)


# ---------------------------------------------------------------- metadata

def metadata_subgroup(meta: Dict) -> str:
    size = (int(meta["width"]), int(meta["height"]))
    if size in COMMON_SIZES:
        return f"{size[0]}x{size[1]} {meta['ext'].lstrip('.')}"
    return "other"


def metadata_matrix(meta: Sequence[Dict]) -> Tuple[np.ndarray, List[str]]:
    """Label-free features describing how an image file was produced."""
    names = ["width", "height", "aspect", "log_area", "is_png", "is_jpg", "mode_L", "mode_RGB", "mode_RGBA"]
    rows = []
    for m in meta:
        w, h = float(m["width"]), float(m["height"])
        rows.append([w, h, w / h, np.log(w * h), m["ext"] == ".png", m["ext"] in (".jpg", ".jpeg"),
                     m["mode"] == "L", m["mode"] == "RGB", m["mode"] == "RGBA"])
    return np.asarray(rows, dtype=float), names


def read_metadata(data_dir: Path, rel_paths: Sequence[str], cache: Path) -> pd.DataFrame:
    if cache.is_file():
        df = pd.read_csv(cache)
        if list(df.path) == list(rel_paths):
            return df
    rows = []
    for rel in rel_paths:
        with Image.open(data_dir / rel) as im:
            rows.append({"path": rel, "width": im.size[0], "height": im.size[1],
                         "ext": Path(rel).suffix.lower(), "mode": im.mode})
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def _rel(path: str) -> str:
    """Dataset-relative key 'Class/file' from an absolute or relative path."""
    parts = re.split(r"[\\/]", str(path))
    return "/".join(parts[-2:])


# ---------------------------------------------------------------- analyses

def load_prob_runs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(results_dir).glob("seed*/*/fold*/*.json")):
        if path.name in SKIP_FILES:
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        if "model_key" not in res or "test_probs" not in res:
            continue
        rows.append({"model_key": res["model_key"], "treatment": res["treatment"], "seed": int(res["seed"]),
                     "fold": int(res["fold"]), "y": np.asarray(res["test_labels"], dtype=int),
                     "p": np.asarray(res["test_probs"], dtype=float)[:, 1],
                     "keys": [_rel(x) for x in res["test_paths"]]})
    return pd.DataFrame(rows)


def calibration_and_operating_points(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, t, seed), grp in runs.groupby(["model_key", "treatment", "seed"]):
        folds = {r.fold: (r.y, r.p) for r in grp.itertuples()}
        for r in grp.itertuples():
            row = {"model_key": m, "treatment": t, "seed": seed, "fold": r.fold,
                   "ece": expected_calibration_error(r.y, r.p), "brier": brier_score(r.y, r.p)}
            at_half = sens_spec(r.y, r.p, 0.5)
            row.update({"sens_at_0.5": at_half["sensitivity"], "spec_at_0.5": at_half["specificity"]})
            for target in SPEC_TARGETS:
                t_oof = out_of_fold_threshold(folds, r.fold, target)
                ss = sens_spec(r.y, r.p, t_oof)
                row.update({f"thr_oof_{target}": t_oof, f"sens_oof_{target}": ss["sensitivity"],
                            f"spec_oof_{target}": ss["specificity"],
                            f"sens_roc_{target}": sensitivity_at_specificity(r.y, r.p, target)})
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_run: pd.DataFrame) -> pd.DataFrame:
    value_cols = [c for c in per_run.columns if c not in ("model_key", "treatment", "seed", "fold")]
    g = per_run.groupby(["model_key", "treatment"])[value_cols]
    mean, sd = g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_sd")
    out = pd.concat([mean, sd], axis=1)
    order = [c for v in value_cols for c in (f"{v}_mean", f"{v}_sd")]
    return out[order].reset_index()


def metadata_shortcut(meta: pd.DataFrame, splits: Dict[int, Dict], seed_for_rf: int = 0) -> pd.DataFrame:
    """Group-CV performance of a classifier that only sees file metadata."""
    by_path = meta.set_index("path")
    rows = []
    for seed, split in splits.items():
        paths = [img["path"].replace("\\", "/") for img in split["images"]]
        labels = np.array([img["label"] for img in split["images"]])
        X, _ = metadata_matrix(by_path.loc[paths].reset_index().to_dict("records"))
        for k, fold in enumerate(split["folds"]):
            train_idx = np.asarray(fold["train"] + fold["val"])
            test_idx = np.asarray(fold["test"])
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed_for_rf, n_jobs=-1)
            rf.fit(X[train_idx], labels[train_idx])
            proba = rf.predict_proba(X[test_idx])[:, 1]
            rows.append({"seed": seed, "fold": k,
                         "balanced_accuracy": balanced_accuracy_score(labels[test_idx], proba >= 0.5),
                         "auc_roc": roc_auc_score(labels[test_idx], proba)})
    return pd.DataFrame(rows)


def subgroup_performance(runs: pd.DataFrame, meta: pd.DataFrame, treatment: str = "t3_full") -> pd.DataFrame:
    group_of = {r.path: metadata_subgroup(r._asdict()) for r in meta.itertuples(index=False)}
    rows = []
    sel = runs[(runs.treatment == treatment) | (runs.model_key == "ghasemi_hybrid")]
    for m, grp in sel.groupby("model_key"):
        y = np.concatenate(list(grp.y))
        pred = np.concatenate(list(grp.p)) >= 0.5
        sub = np.array([group_of[k] for keys in grp["keys"] for k in keys])
        for s in sorted(set(sub)):
            in_s = sub == s
            pos, neg = in_s & (y == 1), in_s & (y == 0)
            rows.append({"model_key": m, "subgroup": s,
                         "n_tumor": int(pos.sum()), "n_healthy": int(neg.sum()),
                         "sensitivity": float(pred[pos].mean()) if pos.any() else np.nan,
                         "specificity": float((~pred[neg]).mean()) if neg.any() else np.nan})
    return pd.DataFrame(rows)


def plot_reliability(runs: pd.DataFrame, out_path: Path, treatment: str = "t3_full") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="0.5", lw=1)
    sel = runs[(runs.treatment == treatment) | (runs.model_key == "ghasemi_hybrid")]
    for m, grp in sel.groupby("model_key"):
        y, p = np.concatenate(list(grp.y)), np.concatenate(list(grp.p))
        bins = reliability_bins(y, p, 10)
        ax.plot([b["mean_pred"] for b in bins], [b["frac_pos"] for b in bins], marker="o", ms=3,
                label=f"{m} (ECE {expected_calibration_error(y, p):.3f})")
    ax.set_xlabel("Mean predicted P(Tumor)")
    ax.set_ylabel("Observed fraction of Tumor")
    ax.set_title(f"Reliability, {treatment} (pooled over seeds and folds)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _md(df: pd.DataFrame, fmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, fmt) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 calibration, operating points and metadata shortcuts")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--results_dir", type=str, default="results/group_cv")
    parser.add_argument("--output_dir", type=str, default="results/clinical")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["data"]["dataset_dir"])
    splits_dir = resolve_path(cfg["splits"]["output_dir"])
    seeds = [int(s) for s in cfg["splits"]["seeds"]]
    splits = {s: json.loads(splits_file_for_seed(splits_dir, s).read_text(encoding="utf-8")) for s in seeds}
    rel_paths = [img["path"].replace("\\", "/") for img in splits[seeds[0]]["images"]]
    meta = read_metadata(data_dir, rel_paths, out_dir / "metadata.csv")

    runs = load_prob_runs(resolve_path(args.results_dir))
    per_run = calibration_and_operating_points(runs)
    summary = summarize(per_run)
    shortcut = metadata_shortcut(meta, splits)
    subgroups = subgroup_performance(runs, meta)
    labels = {img["path"].replace("\\", "/"): img["label"] for img in splits[seeds[0]]["images"]}
    meta_counts = (meta.assign(subgroup=[metadata_subgroup(r) for r in meta.to_dict("records")],
                               label=[("Tumor" if labels[p] else "Healthy") for p in meta.path])
                   .groupby(["subgroup", "label"]).size().unstack(fill_value=0).reset_index())

    per_run.to_csv(out_dir / "per_run.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    shortcut.to_csv(out_dir / "metadata_shortcut.csv", index=False)
    subgroups.to_csv(out_dir / "subgroups.csv", index=False)
    plot_reliability(runs, out_dir / "reliability_t3.png")

    cols = ["model_key", "treatment", "ece_mean", "brier_mean", "sens_at_0.5_mean", "spec_at_0.5_mean"]
    for target in SPEC_TARGETS:
        cols += [f"sens_oof_{target}_mean", f"spec_oof_{target}_mean", f"sens_roc_{target}_mean"]
    report = [
        "# Phase 5 clinical report", "",
        "Thresholds `oof` are chosen on the other folds of the same seed; `roc` values use the fold itself "
        "and are optimistic. Means over 15 runs (3 seeds x 5 folds).", "",
        "## Calibration and operating points", "", _md(summary[cols]), "",
        "## Metadata shortcut (random forest on size, format and colour mode only)", "",
        _md(shortcut[["balanced_accuracy", "auc_roc"]].agg(["mean", "std"]).reset_index()), "",
        "Images per metadata subgroup:", "", _md(meta_counts), "",
        "## Performance per metadata subgroup (T3 and hybrid, pooled over seeds and folds, threshold 0.5)", "",
        _md(subgroups),
    ]
    (out_dir / "clinical_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'clinical_report.md'}")


if __name__ == "__main__":
    main()
