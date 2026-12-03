"""Figures for the paper (latex_simbig), built only from saved results.

Every ``fig_*`` function returns a matplotlib Figure so the notebook can show it;
``main`` writes them as PDF to ``latex_simbig/figures``. Labels are in Spanish
because the paper is written in Spanish.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from src.clinical import load_prob_runs, metadata_subgroup, reliability_bins
from src.config import resolve_path
from src.masking import apply_mask, head_mask
from src.stats import pareto_front

MODELS = ["mobilenetv4", "repvit", "shvit", "mobilenetv3", "resnet18"]
NAMES = {"mobilenetv4": "MobileNetV4", "repvit": "RepViT", "shvit": "SHViT",
         "mobilenetv3": "MobileNetV3", "resnet18": "ResNet18"}
# Okabe-Ito: proposed architectures in strong colours, baselines in muted ones.
COLORS = {"mobilenetv4": "#0072B2", "repvit": "#D55E00", "shvit": "#009E73",
          "mobilenetv3": "#999999", "resnet18": "#CC79A7"}
TREATMENTS = {"t1_frozen": "$T_1$", "t2_unfreeze_25": "$T_2$", "t3_full": "$T_3$"}
GROUPS = {"pituitary-tumor": "Hipofisario", "meningioma": "Meningioma",
          "vestibular-schwannoma": "Schwannoma", "cerebrovascular-disease": "Cerebrovascular",
          "cq500-normal": "CQ500 normal"}
COL_W, FULL_W = 3.35, 6.9  # inches: one column and full width of the two-column layout

PATHS = {
    "unmasked_runs": "results/group_cv/runs.csv",
    "masked_dir": "results/masked/group_cv",
    "metadata": "results/clinical/metadata.csv",
    "pareto": "results/masked/stats/pareto.csv",
    "patient_scores": "results/external_15/patient_scores.csv",
    "dataset_dir": "C:/Users/kevin/Downloads/Brain Tumor CT scan Images",
}


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight", "figure.dpi": 110})


# ---------------------------------------------------------------- helpers

def mean_curves(curves: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-epoch mean, std and number of runs still training (runs stop early at different epochs)."""
    length = max(len(c) for c in curves)
    mat = np.full((len(curves), length), np.nan)
    for i, c in enumerate(curves):
        mat[i, :len(c)] = c
    n = (~np.isnan(mat)).sum(axis=0)
    return np.nanmean(mat, axis=0), np.nanstd(mat, axis=0), n


def pooled_confusion(ys: Sequence[np.ndarray], ps: Sequence[np.ndarray], threshold: float = 0.5) -> np.ndarray:
    """2x2 counts summed over runs; rows are the true class, columns the predicted one."""
    cm = np.zeros((2, 2), dtype=int)
    for y, p in zip(ys, ps):
        pred = (np.asarray(p) >= threshold).astype(int)
        for t in (0, 1):
            for q in (0, 1):
                cm[t, q] += int(((np.asarray(y) == t) & (pred == q)).sum())
    return cm


def subgroup_counts(meta: pd.DataFrame) -> pd.DataFrame:
    """Images per file-format subgroup and class (class = first path component)."""
    df = meta.assign(cls=meta["path"].str.split(r"[\\/]", regex=True).str[0],
                     subgroup=[metadata_subgroup(r) for r in meta.to_dict("records")])
    return pd.crosstab(df["subgroup"], df["cls"]).reindex(columns=["Healthy", "Tumor"], fill_value=0)


def patient_ensemble(scores: pd.DataFrame, score: str = "top3") -> pd.DataFrame:
    """Mean patient score over runs (seeds and folds), per model."""
    keys = ["model_key", "patient", "group", "label"]
    return scores.groupby(keys, as_index=False)[score].mean().rename(columns={score: "score"})


def _masked_t3() -> pd.DataFrame:
    runs = load_prob_runs(resolve_path(PATHS["masked_dir"]))
    return runs[runs.treatment == "t3_full"]


def _histories(results_dir: Path) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {m: [] for m in MODELS}
    for path in sorted(Path(results_dir).glob("seed*/t3_full/fold*/*.json")):
        res = json.loads(path.read_text(encoding="utf-8"))
        if res.get("model_key") in out and "history" in res:
            out[res["model_key"]].append(res["history"])
    return out


# ---------------------------------------------------------------- figures

def fig_dataset() -> plt.Figure:
    """Class balance per file-format subgroup: the classes come from different exports."""
    counts = subgroup_counts(pd.read_csv(resolve_path(PATHS["metadata"])))
    counts = counts.loc[counts.sum(axis=1).sort_values().index].rename(index={"other": "otros"})
    fig, ax = plt.subplots(figsize=(COL_W, 1.6))
    left = np.zeros(len(counts))
    for cls, label, color in (("Healthy", "Sano", "#56B4E9"), ("Tumor", "Tumor", "#E69F00")):
        ax.barh(counts.index, counts[cls], left=left, color=color, label=label)
        left += counts[cls].to_numpy()
    for i, (h, t) in enumerate(counts.to_numpy()):
        ax.text(h + t + 30, i, f"{t / (h + t):.0%} tumor", va="center", fontsize=6.5)
    ax.set_xlabel("Imágenes")
    ax.set_xlim(0, left.max() * 1.25)
    ax.legend(frameon=False, loc="lower right")
    return fig


def fig_examples(data_dir: Path = None) -> plt.Figure:
    """One tumor slice from the main export (burned-in text) and one healthy slice, before and after masking."""
    data_dir = Path(data_dir or PATHS["dataset_dir"])
    meta = pd.read_csv(resolve_path(PATHS["metadata"]))
    meta["subgroup"] = [metadata_subgroup(r) for r in meta.to_dict("records")]
    picks = [meta[(meta.subgroup == "640x640 jpg") & meta.path.str.startswith("Tumor")].path.iloc[0],
             meta[(meta.subgroup == "512x512 png") & meta.path.str.startswith("Healthy")].path.iloc[0]]
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, COL_W))
    for row, (rel, title) in enumerate(zip(picks, ("Tumor (640×640 JPG)", "Sano (512×512 PNG)"))):
        with Image.open(data_dir / rel) as raw:
            image = raw.convert("RGB").resize((224, 224))
        masked = apply_mask(image, head_mask(np.asarray(image.convert("L"))))
        for col, (img, sub) in enumerate(((image, "original"), (masked, "enmascarada"))):
            axes[row, col].imshow(img)
            axes[row, col].set_title(f"{title}, {sub}", fontsize=7)
            axes[row, col].axis("off")
    fig.tight_layout()
    return fig


def fig_training_curves() -> plt.Figure:
    """Mean training and validation loss and validation accuracy of T3 masked (15 runs per model)."""
    hist = _histories(resolve_path(PATHS["masked_dir"]))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.0))
    for m in MODELS:
        for key, ls in (("train_loss", "--"), ("val_loss", "-")):
            mean, _, _ = mean_curves([h[key] for h in hist[m]])
            axes[0].plot(np.arange(1, len(mean) + 1), mean, ls, color=COLORS[m], lw=1,
                         label=NAMES[m] if key == "val_loss" else None)
        mean, std, _ = mean_curves([h["val_acc"] for h in hist[m]])
        x = np.arange(1, len(mean) + 1)
        axes[1].plot(x, mean, color=COLORS[m], lw=1, label=NAMES[m])
        axes[1].fill_between(x, mean - std, mean + std, color=COLORS[m], alpha=0.12, lw=0)
    axes[0].set(xlabel="Época", ylabel="Pérdida", title="Pérdida (línea continua: validación; discontinua: entrenamiento)")
    axes[1].set(xlabel="Época", ylabel="Exactitud de validación", title="Exactitud de validación (media ± DE)")
    axes[1].legend(frameon=False, ncol=2, loc="lower right")
    for ax in axes:
        ax.set_xticks([1, 5, 10, 15, 20])
    fig.tight_layout()
    return fig


def fig_f1_box() -> plt.Figure:
    """Macro-F1 of the 15 runs per model and treatment, plus T3 with head masking."""
    runs = pd.read_csv(resolve_path(PATHS["unmasked_runs"]))
    masked = _masked_t3()
    masked_f1 = {m: [] for m in MODELS}
    for r in masked.itertuples():
        masked_f1[r.model_key].append(_f1(r.y, r.p))
    conds = list(TREATMENTS) + ["masked"]
    labels = list(TREATMENTS.values()) + ["$T_3$ masc."]
    shades = ["#d9d9d9", "#a6a6a6", "#595959", "#000000"]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.1))
    width = 0.19
    for j, (cond, shade) in enumerate(zip(conds, shades)):
        data = [masked_f1[m] if cond == "masked" else runs[(runs.model_key == m) & (runs.treatment == cond)].f1_score
                for m in MODELS]
        pos = np.arange(len(MODELS)) + (j - 1.5) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True, showfliers=False,
                        medianprops={"color": "white" if j >= 2 else "black", "lw": 0.8})
        for box in bp["boxes"]:
            box.set(facecolor=shade, edgecolor="black", lw=0.5)
        ax.plot([], [], "s", color=shade, label=labels[j])
    hybrid = runs[runs.model_key == "ghasemi_hybrid"].f1_score.mean()
    ax.axhline(hybrid, color="firebrick", lw=0.8, ls=":")
    ax.text(len(MODELS) - 0.5, hybrid + 0.002, f"híbrido (Ghasemi): {hybrid:.3f}", color="firebrick",
            fontsize=6.5, ha="right", va="bottom")
    ax.set_xticks(np.arange(len(MODELS)), [NAMES[m] for m in MODELS])
    ax.set_ylabel("$F_1$ macro")
    ax.set_ylim(0.84, 1.0)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    return fig


def _f1(y: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 at threshold 0.5."""
    pred = (p >= 0.5).astype(int)
    f = []
    for c in (0, 1):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def fig_confusion() -> plt.Figure:
    """Confusion matrices of T3 masked pooled over 15 runs, normalised by true class."""
    runs = _masked_t3()
    fig, axes = plt.subplots(1, len(MODELS), figsize=(FULL_W, 1.6))
    for ax, m in zip(axes, MODELS):
        sel = runs[runs.model_key == m]
        cm = pooled_confusion(list(sel.y), list(sel.p))
        rate = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for t in (0, 1):
            for q in (0, 1):
                ax.text(q, t, f"{rate[t, q]:.3f}\n({cm[t, q]})", ha="center", va="center", fontsize=6,
                        color="white" if rate[t, q] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Sano", "Tumor"])
        ax.set_yticks([0, 1], ["Sano", "Tumor"] if m == MODELS[0] else [])
        ax.set_title(NAMES[m])
        ax.set_xlabel("Predicción")
        if m == MODELS[0]:
            ax.set_ylabel("Real")
    fig.tight_layout()
    return fig


def fig_roc() -> plt.Figure:
    """ROC inside the benchmark (pooled test folds) against external patients (same-site negatives)."""
    runs = _masked_t3()
    ext = patient_ensemble(pd.read_csv(resolve_path(PATHS["patient_scores"])))
    ext = ext[ext.group != "cq500-normal"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    for m in MODELS:
        sel = runs[runs.model_key == m]
        y, p = np.concatenate(list(sel.y)), np.concatenate(list(sel.p))
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=COLORS[m], lw=1, label=f"{NAMES[m]} ({roc_auc_score(y, p):.3f})")
        e = ext[ext.model_key == m]
        fpr, tpr, _ = roc_curve(e.label, e.score)
        axes[1].plot(fpr, tpr, color=COLORS[m], lw=1, label=f"{NAMES[m]} ({roc_auc_score(e.label, e.score):.2f})")
    for ax, title in zip(axes, ("Interna: Kaggle, particiones de prueba", "Externa: 100 tumores frente a 20 negativos del mismo hospital")):
        ax.plot([0, 1], [0, 1], color="black", lw=0.5, ls=":")
        ax.set(xlabel="1 − especificidad", ylabel="Sensibilidad", title=title, xlim=(0, 1), ylim=(0, 1.01))
        ax.set_aspect("equal")
        ax.legend(loc="lower right", title="AUROC", title_fontsize=7, framealpha=0.9, edgecolor="none")
    fig.tight_layout()
    return fig


def fig_pareto() -> plt.Figure:
    """F1 against median latency on GPU (PyTorch FP32) and CPU (ONNX Runtime); the line joins the frontier."""
    df = pd.read_csv(resolve_path(PATHS["pareto"]))
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.1))
    for ax, (backend, title) in zip(axes, (("torch-gpu", "GPU RTX 4050 (PyTorch FP32)"), ("onnx-cpu", "CPU (ONNX Runtime FP32)"))):
        d = df[(df.backend == backend) & (df.precision == "fp32")].set_index("model_key").loc[MODELS]
        front = pareto_front(d.latency_median_ms.to_numpy(), d.f1_mean.to_numpy())
        for m, r in d.iterrows():
            ax.errorbar(r.latency_median_ms, r.f1_mean, yerr=[[r.f1_mean - r.f1_ci_low], [r.f1_ci_high - r.f1_mean]],
                        fmt="o", color=COLORS[m], ms=4, lw=0.7, capsize=2, label=NAMES[m])
        fr = d[front].sort_values("latency_median_ms")
        ax.step(fr.latency_median_ms, fr.f1_mean, where="post", color="black", lw=0.6, ls="--")
        ax.set(xlabel="Latencia mediana por corte (ms)", ylabel="$F_1$ macro ($T_3$ masc.)", title=title)
    axes[1].legend(frameon=False, loc="lower right", ncol=2)
    fig.tight_layout()
    return fig


def fig_reliability(n_bins: int = 10) -> plt.Figure:
    """Reliability diagram of T3 masked, test predictions pooled over runs."""
    runs = _masked_t3()
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    ax.plot([0, 1], [0, 1], color="black", lw=0.5, ls=":")
    for m in MODELS:
        sel = runs[runs.model_key == m]
        bins = reliability_bins(np.concatenate(list(sel.y)), np.concatenate(list(sel.p)), n_bins)
        ax.plot([b["mean_pred"] for b in bins], [b["frac_pos"] for b in bins], "o-", color=COLORS[m],
                ms=2.5, lw=0.9, label=NAMES[m])
    ax.set(xlabel="Probabilidad predicha de tumor", ylabel="Fracción observada de tumor", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right")
    return fig


def fig_external_scores() -> plt.Figure:
    """Patient scores (run ensemble) per external group; the dashed line is the 0.5 threshold."""
    ext = patient_ensemble(pd.read_csv(resolve_path(PATHS["patient_scores"])))
    groups = list(GROUPS)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.0))
    rng = np.random.default_rng(0)
    width = 0.16
    for i, m in enumerate(MODELS):
        for g_idx, g in enumerate(groups):
            s = ext[(ext.model_key == m) & (ext.group == g)].score.to_numpy()
            x = g_idx + (i - 2) * width + rng.uniform(-width / 3, width / 3, len(s))
            ax.scatter(x, s, s=3, color=COLORS[m], alpha=0.6, lw=0, label=NAMES[m] if g_idx == 0 else None)
    ax.axhline(0.5, color="black", lw=0.6, ls="--")
    ax.axvline(2.5, color="gray", lw=0.5)
    ax.text(1.0, -0.3, "Tumores", ha="center", fontsize=7, transform=ax.get_xaxis_transform())
    ax.text(3.5, -0.3, "Negativos", ha="center", fontsize=7, transform=ax.get_xaxis_transform())
    counts = ext[ext.model_key == MODELS[0]].group.value_counts()
    ax.set_xticks(range(len(groups)), [f"{GROUPS[g]} (n={counts.get(g, 0)})" for g in groups])
    ax.set_ylabel("Probabilidad de tumor del paciente")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, ncol=5, loc="lower left", markerscale=3)
    return fig


SOURCES = {"kaggle-healthy": ("Kaggle sano", "#56B4E9"), "kaggle-tumor": ("Kaggle tumor", "#E69F00"),
           "pituitary-tumor": ("Externo tumor", "#D55E00"), "meningioma": ("Externo tumor", "#D55E00"),
           "vestibular-schwannoma": ("Externo tumor", "#D55E00"),
           "cerebrovascular-disease": ("Externo cerebrovascular", "#009E73"), "cq500-normal": ("CQ500 normal", "#555555")}


def fig_domain_pca(model_key: str = "mobilenetv4", max_per_group: int = 1500) -> plt.Figure:
    """First two principal components of the Kaggle-trained (masked T3) features: Kaggle vs external slices."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    images = pd.read_csv(resolve_path("results/domain_shift/images.csv"))
    feats = np.load(resolve_path(f"results/domain_shift/features/kaggle_{model_key}.npz"))["features"]
    z = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(feats))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    seen = set()
    for group, (label, color) in SOURCES.items():
        idx = np.flatnonzero(images.group.to_numpy() == group)
        if len(idx) > max_per_group:
            idx = rng.choice(idx, max_per_group, replace=False)
        ax.scatter(z[idx, 0], z[idx, 1], s=2, color=color, alpha=0.4, lw=0, label=None if label in seen else label)
        seen.add(label)
    ax.set(xlabel="CP 1", ylabel="CP 2")
    ax.legend(frameon=False, markerscale=4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    return fig


def fig_external_probe() -> plt.Figure:
    """Patient AUROC on the same-site SYSU cohort: frozen Kaggle model vs linear probes fitted on external data."""
    probe = pd.read_csv(resolve_path("results/domain_shift/external_probe.csv"))
    probe = probe[probe.cohort == "sysu"].set_index(["encoder", "model_key"])
    ens = pd.read_csv(resolve_path("results/external_15/ensemble_ci.csv"))
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    rows = [("kaggle_frozen", "Modelo Kaggle sin ajuste", "#999999", -0.22),
            ("imagenet", "Sonda sobre ImageNet", "#0072B2", 0.0), ("kaggle", "Sonda sobre modelo Kaggle", "#D55E00", 0.22)]
    for key, label, color, off in rows:
        for i, m in enumerate(MODELS):
            if key == "kaggle_frozen":
                r = ens[(ens.model_key == m) & (ens.score == "top3")
                        & (ens.metric == "auc_vs_cerebrovascular-disease")].iloc[0]
                v, lo, hi = r.value, r.ci_low, r.ci_high
            else:
                r = probe.loc[(key, m)]
                v, lo, hi = r.auc_pooled, r.ci_low, r.ci_high
            ax.errorbar(v, i + off, xerr=[[v - lo], [hi - v]], fmt="o", color=color, ms=3, lw=0.8, capsize=1.5,
                        label=label if i == 0 else None)
    ax.axvline(0.5, color="black", lw=0.5, ls=":")
    ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set(xlabel="AUROC por paciente (100 tumores frente a 20 cerebrovasculares)", xlim=(0.2, 1.0))
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0),
              handletextpad=0.2, columnspacing=0.8)
    return fig


GRADCAM_STYLE = {"panel_in": 1.1, "fontsize": 8, "names": NAMES, "dpi": 300}  # printed at 0.6 textwidth


def fig_gradcam(out_dir: Path) -> None:
    """Grad-CAM on two tumor slices of the main export, original-trained vs masked-trained models (needs checkpoints)."""
    import torch
    from src.shortcut_cam import overlay_figure

    meta = pd.read_csv(resolve_path(PATHS["metadata"]))
    meta["subgroup"] = [metadata_subgroup(r) for r in meta.to_dict("records")]
    data_dir = Path(PATHS["dataset_dir"])
    picks = [data_dir / p for p in meta[(meta.subgroup == "640x640 jpg") & meta.path.str.startswith("Tumor")].path.iloc[:2]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = ["mobilenetv4", "repvit", "shvit"]
    overlay_figure(models, resolve_path("results/phase5/group_cv/seed42/t3_full/fold0/checkpoints"), picks, 224,
                   device, out_dir / "gradcam_original.png", masked_input=False, **GRADCAM_STYLE)
    overlay_figure(models, resolve_path("results/masked_ckpt/group_cv/seed42/t3_full/fold0/checkpoints"), picks, 224,
                   device, out_dir / "gradcam_masked.png", masked_input=True, **GRADCAM_STYLE)


FIGURES = {"dataset": fig_dataset, "examples": fig_examples, "training_curves": fig_training_curves,
           "f1_box": fig_f1_box, "confusion": fig_confusion, "roc": fig_roc, "pareto": fig_pareto,
           "reliability": fig_reliability, "external_scores": fig_external_scores,
           "domain_pca": fig_domain_pca, "external_probe": fig_external_probe}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the paper figures as PDF")
    parser.add_argument("--output_dir", type=str, default="latex_simbig/figures")
    parser.add_argument("--only", nargs="+", choices=list(FIGURES) + ["gradcam"], default=None)
    args = parser.parse_args()
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    style()
    for name in args.only or list(FIGURES) + ["gradcam"]:
        if name == "gradcam":
            fig_gradcam(out_dir)
        else:
            fig = FIGURES[name]()
            fig.savefig(out_dir / f"{name}.pdf")
            plt.close(fig)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
