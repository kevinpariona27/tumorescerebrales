"""Evaluate frozen masked T3 checkpoints on external head CT (patient-level).

Slices come from ``src.external``. Each checkpoint (by default fold 0 of
every seed; ``--folds 0 1 2 3 4`` uses all 15 runs per model) scores every slice with the training preprocessing (resize, head mask,
normalize). Labels are patient-level, so slice probabilities are aggregated
per patient: the primary score is the mean of the 3 highest slices; max and
mean are secondary. Nothing is tuned on external data: the threshold is 0.5.

Outputs (``--output_dir``): slice and patient predictions, metrics per seed,
mean and range over seeds, patient-bootstrap CIs for the seed ensemble, and
``external_report.md``.

Usage:
    .venv\\Scripts\\python.exe -m src.evaluate_external
"""

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.train_comparison import MODELS_CATALOG, BrainTumorCTDataset, get_data_transforms

SCORES = ("top3", "max", "mean", "mid")
MID_RANGE = (0.3, 0.8)
PRIMARY = "top3"
TUMOR_GROUPS = ("pituitary-tumor", "meningioma", "vestibular-schwannoma")
NEGATIVE_GROUPS = ("cerebrovascular-disease", "cq500-normal")


# --- aggregation and metrics --------------------------------------------------

def aggregate_patients(slices: pd.DataFrame, k: int = 3, mid: tuple = MID_RANGE) -> pd.DataFrame:
    """Patient scores from slice probabilities ``p``: mean of the top ``k``, max, mean, and (post hoc)
    ``mid``: mean over slices whose relative position in the selected stack lies in ``mid``
    (0 = most inferior), which leaves out skull-base and vertex slices."""
    keys = [c for c in ("model_key", "seed", "fold", "source", "group", "patient", "label") if c in slices.columns]

    def agg(g: pd.DataFrame) -> pd.Series:
        p = g.p.to_numpy()
        top = np.sort(p)[::-1][:k]
        row = {"top3": top.mean(), "max": p.max(), "mean": p.mean(), "n_slices": len(p)}
        if "slab" in g:
            span = g.slab.max() - g.slab.min()
            rel = (g.slab - g.slab.min()) / span if span > 0 else np.full(len(g), 0.5)
            sel = p[((rel >= mid[0]) & (rel <= mid[1])).to_numpy()]
            row["mid"] = sel.mean() if len(sel) else p.mean()
        return pd.Series(row)

    return slices.groupby(keys, sort=False)[[c for c in ("p", "slab") if c in slices.columns]].apply(agg).reset_index()


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def patient_metrics(patients: pd.DataFrame, score: str = PRIMARY, threshold: float = 0.5) -> Dict[str, float]:
    """Sensitivity per tumor group, specificity per negative group, AUROC tumors vs each negative group."""
    s, g = patients[score].to_numpy(), patients.group.to_numpy()
    pos = s[patients.label.to_numpy() == 1]
    out = {"n_tumor": int(len(pos)), "sensitivity": float((pos >= threshold).mean()) if len(pos) else float("nan")}
    for grp in TUMOR_GROUPS:
        x = s[g == grp]
        out[f"sens_{grp}"] = float((x >= threshold).mean()) if len(x) else float("nan")
    for grp in NEGATIVE_GROUPS:
        x = s[g == grp]
        out[f"n_{grp}"] = int(len(x))
        out[f"spec_{grp}"] = float((x < threshold).mean()) if len(x) else float("nan")
        out[f"auc_vs_{grp}"] = _auc(pos, x)
    neg = s[patients.label.to_numpy() == 0]
    out["specificity"] = float((neg < threshold).mean()) if len(neg) else float("nan")
    out["auc_vs_all_negatives"] = _auc(pos, neg)
    return out


def bootstrap_ci(patients: pd.DataFrame, score: str = PRIMARY, n_boot: int = 2000, seed: int = 0,
                 threshold: float = 0.5) -> pd.DataFrame:
    """Percentile 95% CIs, resampling patients within each group (group sizes kept)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in patients.groupby("group")]
    point = patient_metrics(patients, score, threshold)
    draws: List[Dict[str, float]] = []
    for _ in range(n_boot):
        sample = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups], ignore_index=True)
        draws.append(patient_metrics(sample, score, threshold))
    boot = pd.DataFrame(draws)
    rows = []
    for metric, value in point.items():
        if metric.startswith("n_"):
            continue
        col = boot[metric].dropna()
        lo, hi = (np.percentile(col, [2.5, 97.5]) if len(col) else (np.nan, np.nan))
        rows.append({"metric": metric, "value": value, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# --- inference ----------------------------------------------------------------

def checkpoint_path(ckpt_root: Path, seed: int, fold: int, model_key: str) -> Path:
    return ckpt_root / f"seed{seed}" / "t3_full" / f"fold{fold}" / "checkpoints" / f"best_{model_key}.pt"


def predict_slices(model_key: str, ckpt: Path, manifest: pd.DataFrame, img_size: int, device: torch.device,
                   batch_size: int = 64) -> np.ndarray:
    _, eval_tf = get_data_transforms(img_size=img_size)
    ds = BrainTumorCTDataset([Path(p) for p in manifest.path], manifest.label.to_numpy(), transform=eval_tf,
                             cache_size=img_size, mask_background=True)
    model = timm.create_model(MODELS_CATALOG[model_key]["timm_id"], pretrained=False, num_classes=2)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model = model.to(device).eval()
    probs = []
    with torch.inference_mode():
        for x, _ in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
            probs.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].float().cpu().numpy())
    return np.concatenate(probs)


def summarize_over_seeds(per_seed: pd.DataFrame) -> pd.DataFrame:
    value_cols = [c for c in per_seed.columns if c not in ("model_key", "seed", "fold", "score") and not c.startswith("n_")]
    g = per_seed.groupby(["model_key", "score"])[value_cols]
    out = g.mean().add_suffix("_mean").join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    return out.reset_index()


def _md(df: pd.DataFrame, fmt: str = ".3f") -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, fmt) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_report(out_dir: Path, manifest: pd.DataFrame, summary: pd.DataFrame, ensemble: pd.DataFrame,
                 seeds: Sequence[int], folds: Sequence[int] = (0,)) -> None:
    counts = manifest.groupby(["source", "group"]).agg(patients=("patient", "nunique"),
                                                       slices=("path", "size")).reset_index()
    prim = summary[summary.score == PRIMARY]
    cols = ["model_key", "sensitivity_mean", "sensitivity_min", "sensitivity_max",
            "spec_cerebrovascular-disease_mean", "spec_cq500-normal_mean",
            "auc_vs_cerebrovascular-disease_mean", "auc_vs_cq500-normal_mean"]
    sens_cols = ["model_key"] + [f"sens_{g}_mean" for g in TUMOR_GROUPS]
    ens = ensemble[ensemble.score == PRIMARY].copy()
    ens["value_ci"] = [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(ens.value, ens.ci_low, ens.ci_high)]
    ens_wide = ens.pivot(index="model_key", columns="metric", values="value_ci").reset_index()
    ens_cols = ["model_key", "sensitivity", "spec_cerebrovascular-disease", "spec_cq500-normal",
                "auc_vs_cerebrovascular-disease", "auc_vs_cq500-normal"]
    report = [
        "# External validation (frozen masked T3)", "",
        f"Seeds: {list(seeds)}. Folds: {list(folds)}. Patient score: mean of the 3 highest slice probabilities; threshold 0.5, "
        "not tuned on external data.",
        "Tumors and CQ500 normals come from different sources; cerebrovascular cases are same-site negatives.", "",
        _md(counts, ".0f"), "",
        "## Mean (min, max) over runs (seed x fold)", "", _md(prim[cols]), "",
        "## Sensitivity per tumor type (mean over seeds)", "", _md(prim[sens_cols]), "",
        "## Run ensemble (mean probability over seeds and folds), patient bootstrap 95% CI", "",
        _md(ens_wide[[c for c in ens_cols if c in ens_wide.columns]]), "",
        "## AUROC by patient aggregation (mean over seeds)", "",
        "`mid` (post hoc) averages the slices between 30% and 80% of the selected stack, leaving out skull base "
        "and vertex.", "",
        _md(summary[["model_key", "score", "auc_vs_cerebrovascular-disease_mean", "auc_vs_cq500-normal_mean",
                     "auc_vs_all_negatives_mean"]]), "",
    ]
    (out_dir / "external_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


def main() -> None:
    parser = argparse.ArgumentParser(description="External validation of masked T3 checkpoints")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--manifests", nargs="+", default=["D:/datasets/external/prepared/manifest_sysu.csv",
                                                           "D:/datasets/external/prepared/manifest_cq500.csv"])
    parser.add_argument("--ckpt_root", type=str, default="results/masked_ckpt/group_cv")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2024])
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--models", nargs="+", default=["mobilenetv4", "repvit", "shvit", "mobilenetv3", "resnet18"])
    parser.add_argument("--output_dir", type=str, default="results/external")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--reuse_slices", action="store_true",
                        help="Skip inference and re-aggregate an existing slice_predictions.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_size = int(cfg["data"]["img_size"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    manifest = pd.concat([pd.read_csv(m) for m in args.manifests], ignore_index=True)
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = resolve_path(args.ckpt_root)

    slice_file = out_dir / "slice_predictions.csv"
    if args.reuse_slices and slice_file.is_file():
        slices = pd.read_csv(slice_file)
        print(f"Reusing {slice_file} ({len(slices)} rows)")
    else:
        frames = []
        runs = [(seed, fold, m) for seed in args.seeds for fold in args.folds for m in args.models]
        missing = [str(checkpoint_path(ckpt_root, *r)) for r in runs if not checkpoint_path(ckpt_root, *r).is_file()]
        if missing:
            raise SystemExit("missing checkpoints:\n" + "\n".join(missing))
        for seed, fold, m in runs:
            p = predict_slices(m, checkpoint_path(ckpt_root, seed, fold, m), manifest, img_size, device)
            frames.append(manifest.assign(model_key=m, seed=seed, fold=fold, p=p))
            print(f"seed {seed} fold {fold} {m}: {len(p)} slices", flush=True)
        slices = pd.concat(frames, ignore_index=True)
        slices.to_csv(slice_file, index=False)
    patients = aggregate_patients(slices)
    patients.to_csv(out_dir / "patient_scores.csv", index=False)

    if "fold" not in patients.columns:  # slice files written before --folds existed
        patients["fold"] = 0
    per_seed = pd.DataFrame([{"model_key": m, "seed": s, "fold": f, "score": sc, **patient_metrics(g, sc)}
                             for (m, s, f), g in patients.groupby(["model_key", "seed", "fold"]) for sc in SCORES])
    per_seed.to_csv(out_dir / "metrics_per_seed.csv", index=False)
    summary = summarize_over_seeds(per_seed)
    summary.to_csv(out_dir / "summary.csv", index=False)

    keys = ["model_key", "source", "group", "patient", "label"]
    ensemble_scores = patients.groupby(keys)[list(SCORES)].mean().reset_index()
    ensemble = pd.concat([bootstrap_ci(g, sc, n_boot=args.n_boot).assign(model_key=m, score=sc)
                          for m, g in ensemble_scores.groupby("model_key") for sc in SCORES], ignore_index=True)
    ensemble.to_csv(out_dir / "ensemble_ci.csv", index=False)
    write_report(out_dir, manifest, summary, ensemble, args.seeds, args.folds)


if __name__ == "__main__":
    main()
