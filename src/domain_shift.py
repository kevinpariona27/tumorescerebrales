"""Why do the Kaggle models fail on external CT? Two exploratory analyses.

1. Domain classifier: how separable are Kaggle slices from external slices, using
   (a) intensity histograms inside the head and (b) frozen deep features.
   Folds are grouped (pHash groups for Kaggle, patients for external data).
2. External linear probe: an L2 logistic regression fitted on external slices with
   patient-grouped CV (C chosen by inner grouped CV), on features from ImageNet
   weights and from the masked T3 Kaggle checkpoints. Patient score = mean of the
   top 3 slice probabilities, as in the external evaluation.

Inputs are head-masked, like the evaluated models. Outputs: results/domain_shift.

Usage:
    .venv\\Scripts\\python.exe -m src.domain_shift
"""

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.evaluate_external import aggregate_patients, bootstrap_ci
from src.masking import head_mask
from src.train_comparison import MODELS_CATALOG, BrainTumorCTDataset, get_data_transforms

MODELS = ["mobilenetv4", "repvit", "shvit", "mobilenetv3", "resnet18"]
ENCODERS = ("imagenet", "kaggle", "random", "biomedclip")
# Medical-domain baseline: BiomedCLIP vision tower (ViT-B/16, PMC-15M), one architecture.
BIOMEDCLIP_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_MODEL = "vit-b16"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
RANDOM_ENCODER_SEED = 0
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
KAGGLE_CKPT = "results/masked_ckpt/group_cv/seed42/t3_full/fold0/checkpoints/best_{model}.pt"


# ---------------------------------------------------------------- pure helpers

def repeated_group_splits(y: np.ndarray, groups: np.ndarray, n_splits: int, n_repeats: int,
                          seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``n_repeats`` x ``n_splits`` stratified folds that never split a group; repeat r is items r*n_splits.."""
    out = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        out += list(cv.split(np.zeros(len(y)), y, groups))
    return out


def _logreg(c: float) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("logreg", LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))])


def domain_auc(X: np.ndarray, domain: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 0,
               c: float = 1.0) -> Dict[str, float]:
    """Grouped-CV AUROC of a logistic regression predicting the source (0 Kaggle, 1 external)."""
    aucs = []
    for train, test in repeated_group_splits(domain, groups, n_splits, 1, seed):
        p = _logreg(c).fit(X[train], domain[train]).predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(domain[test], p))
    return {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "auc_min": float(np.min(aucs))}


def head_histogram(gray: np.ndarray, bins: int = 32) -> np.ndarray:
    """Normalized grey-level histogram of the pixels inside the head mask."""
    values = gray[head_mask(gray)]
    hist, _ = np.histogram(values, bins=bins, range=(0, 256))
    return hist / max(hist.sum(), 1)


def _choose_c(X: np.ndarray, y: np.ndarray, groups: np.ndarray, c_grid: Sequence[float], seed: int) -> float:
    """C with the best mean slice AUROC over an inner 3-fold patient-grouped CV."""
    splits = repeated_group_splits(y, groups, 3, 1, seed)
    scores = []
    for c in c_grid:
        aucs = [roc_auc_score(y[te], _logreg(c).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in splits]
        scores.append(np.mean(aucs))
    return float(c_grid[int(np.argmax(scores))])


def external_probe(X: np.ndarray, meta: pd.DataFrame, n_splits: int = 5, n_repeats: int = 5, seed: int = 0,
                   c_grid: Sequence[float] = C_GRID) -> Dict:
    """Out-of-fold patient scores of a slice-level probe fitted on external data (patients never split).

    Returns ``auc_repeats`` (patient AUROC per repeat) and ``patients`` (top-3 score averaged over repeats).
    """
    y, groups = meta.label.to_numpy(), meta.patient.to_numpy()
    splits = repeated_group_splits(y, groups, n_splits, n_repeats, seed)
    aucs, per_repeat = [], []
    for r in range(n_repeats):
        oof = np.full(len(y), np.nan)
        for train, test in splits[r * n_splits:(r + 1) * n_splits]:
            c = _choose_c(X[train], y[train], groups[train], c_grid, seed + r)
            oof[test] = _logreg(c).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        patients = aggregate_patients(meta.assign(p=oof))
        aucs.append(roc_auc_score(patients.label, patients.top3))
        per_repeat.append(patients.set_index("patient").top3)
    keys = [c for c in ("group", "patient", "label") if c in meta.columns]
    patients = meta[keys].drop_duplicates("patient").set_index("patient")
    patients["top3"] = pd.concat(per_repeat, axis=1).mean(axis=1)
    return {"auc_repeats": np.asarray(aucs), "patients": patients.reset_index()}


# ---------------------------------------------------------------- data and features

def load_images(cfg: Dict, manifests: Sequence[str]) -> pd.DataFrame:
    """Kaggle images (deduplicated, with pHash groups) and external slices in one table."""
    data_dir = Path(cfg["data"]["dataset_dir"])
    groups = pd.read_csv(resolve_path("splits/groups.csv"))
    groups = groups[groups.excluded == 0]
    kaggle = pd.DataFrame({"path": [str(data_dir / p) for p in groups.path], "label": groups.label,
                           "source": "kaggle", "group": np.where(groups.label == 1, "kaggle-tumor", "kaggle-healthy"),
                           "patient": "k" + groups.group.astype(str), "slab": 0})
    ext = pd.concat([pd.read_csv(m) for m in manifests], ignore_index=True)
    ext = ext[["path", "label", "source", "group", "patient", "slab"]]
    return pd.concat([kaggle, ext], ignore_index=True)


def encoder_models(kind: str, models: Sequence[str]) -> List[str]:
    """Model keys an encoder kind is run with; the medical encoder has a single architecture."""
    return [BIOMEDCLIP_MODEL] if kind == "biomedclip" else list(models)


def encoder_transform(kind: str, img_size: int):
    """Evaluation transform; BiomedCLIP expects CLIP normalization instead of ImageNet's."""
    from torchvision import transforms

    _, eval_tf = get_data_transforms(img_size)
    if kind != "biomedclip":
        return eval_tf
    return transforms.Compose([transforms.Normalize(CLIP_MEAN, CLIP_STD) if isinstance(t, transforms.Normalize) else t
                               for t in eval_tf.transforms])


def _biomedclip_weights(local_only: bool = False) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(BIOMEDCLIP_REPO, "open_clip_pytorch_model.bin", revision=BIOMEDCLIP_REVISION,
                           local_files_only=local_only)


def _biomedclip_encoder() -> torch.nn.Module:
    """BiomedCLIP vision trunk as a timm ViT-B/16; features are the CLS token (768-d) before the CLIP projection."""
    state = torch.load(_biomedclip_weights(), map_location="cpu", weights_only=True)
    prefix = "visual.trunk."
    net = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    return net


def _encoder(kind: str, model_key: str) -> torch.nn.Module:
    if kind == "biomedclip":
        return _biomedclip_encoder()
    timm_id = MODELS_CATALOG[model_key]["timm_id"]
    if kind == "imagenet":
        return timm.create_model(timm_id, pretrained=True, num_classes=0)
    if kind == "random":
        # Control for the probe: same architecture, no learned features, fixed init.
        torch.manual_seed(RANDOM_ENCODER_SEED)
        return timm.create_model(timm_id, pretrained=False, num_classes=0)
    if kind != "kaggle":
        raise ValueError(f"unknown encoder kind {kind!r}")
    net =timm.create_model(timm_id, pretrained=False, num_classes=2)
    net.load_state_dict(torch.load(resolve_path(KAGGLE_CKPT.format(model=model_key)), map_location="cpu"))
    net.reset_classifier(0)
    return net


@torch.inference_mode()
def deep_features(kind: str, model_key: str, images: pd.DataFrame, img_size: int, device: torch.device,
                  cache_dir: Path) -> np.ndarray:
    cache = cache_dir / f"{kind}_{model_key}.npz"
    keys = images.path.to_numpy().astype(str)
    if cache.is_file():
        data = np.load(cache, allow_pickle=False)
        if np.array_equal(data["paths"], keys):
            return data["features"]
    eval_tf = encoder_transform(kind, img_size)
    ds = BrainTumorCTDataset([Path(p) for p in images.path], images.label.to_numpy(), transform=eval_tf,
                             cache_size=img_size, mask_background=True)
    model = _encoder(kind, model_key).to(device).eval()
    feats = np.concatenate([model(x.to(device)).float().cpu().numpy()
                            for x, _ in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)])
    np.savez_compressed(cache, features=feats, paths=keys)
    return feats


def histogram_features(images: pd.DataFrame, img_size: int, cache_dir: Path) -> np.ndarray:
    cache = cache_dir / "histogram.npz"
    keys = images.path.to_numpy().astype(str)
    if cache.is_file():
        data = np.load(cache, allow_pickle=False)
        if np.array_equal(data["paths"], keys):
            return data["features"]
    rows = []
    for p in images.path:
        with Image.open(p) as raw:
            rows.append(head_histogram(np.asarray(raw.convert("L").resize((img_size, img_size)))))
    feats = np.stack(rows)
    np.savez_compressed(cache, features=feats, paths=keys)
    return feats


# ---------------------------------------------------------------- report

def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain-shift classifier and external linear probe")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--manifests", nargs="+", default=["D:/datasets/external/prepared/manifest_sysu.csv",
                                                           "D:/datasets/external/prepared/manifest_cq500.csv"])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--output_dir", type=str, default="results/domain_shift")
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=list(ENCODERS),
                        help="random = randomly initialized encoder (probe control)")
    parser.add_argument("--feature_dir", type=str, default=None,
                        help="Feature cache (default: <output_dir>/features)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_size = int(cfg["data"]["img_size"])
    out_dir = resolve_path(args.output_dir)
    feat_dir = resolve_path(args.feature_dir) if args.feature_dir else out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = load_images(cfg, args.manifests)
    images.to_csv(out_dir / "images.csv", index=False)
    domain = (images.source != "kaggle").to_numpy().astype(int)
    groups = images.patient.to_numpy()
    ext_mask = domain == 1
    print(f"images: kaggle {int((domain == 0).sum())}, external {int(ext_mask.sum())}", flush=True)

    feats = {("histogram", "-"): histogram_features(images, img_size, feat_dir)}
    for kind in args.encoders:
        for m in encoder_models(kind, args.models):
            feats[(kind, m)] = deep_features(kind, m, images, img_size, device, feat_dir)
            print(f"features {kind}/{m}: {feats[(kind, m)].shape}", flush=True)

    dom_rows = [{"features": k, "model_key": m, **domain_auc(X, domain, groups)} for (k, m), X in feats.items()]
    dom = pd.DataFrame(dom_rows)
    dom.to_csv(out_dir / "domain_classifier.csv", index=False)
    print(dom.to_string(), flush=True)

    ext = images[ext_mask].reset_index(drop=True)
    cohorts = {"sysu": (ext.source == "sysu").to_numpy(), "all": np.ones(len(ext), dtype=bool)}
    probe_rows, patient_tables = [], []
    # The histogram probe is a control: intensity alone, no learned features.
    for (kind, m), X in feats.items():
        Xe = X[ext_mask]
        for cohort, sel in cohorts.items():
            out = external_probe(Xe[sel], ext[sel].reset_index(drop=True), n_repeats=args.repeats)
            ci = bootstrap_ci(out["patients"], score="top3", n_boot=args.n_boot).set_index("metric")
            metric = "auc_vs_cerebrovascular-disease" if cohort == "sysu" else "auc_vs_all_negatives"
            probe_rows.append({"cohort": cohort, "encoder": kind, "model_key": m,
                               "auc_repeat_mean": float(out["auc_repeats"].mean()),
                               "auc_repeat_min": float(out["auc_repeats"].min()),
                               "auc_repeat_max": float(out["auc_repeats"].max()),
                               "auc_pooled": float(ci.loc[metric, "value"]),
                               "ci_low": float(ci.loc[metric, "ci_low"]), "ci_high": float(ci.loc[metric, "ci_high"])})
            patient_tables.append(out["patients"].assign(cohort=cohort, encoder=kind, model_key=m))
            print(probe_rows[-1], flush=True)
    probe = pd.DataFrame(probe_rows)
    probe.to_csv(out_dir / "external_probe.csv", index=False)
    pd.concat(patient_tables).to_csv(out_dir / "external_probe_patients.csv", index=False)

    report = ["# Domain shift and external linear probe", "",
              f"Images: Kaggle {int((domain == 0).sum())}, external {int(ext_mask.sum())} slices "
              f"({ext.patient.nunique()} patients). Inputs head-masked. Kaggle encoder: masked T3 seed 42 fold 0.", "",
              "## Domain classifier (Kaggle vs external, 5-fold grouped CV AUROC)", "", _md(dom), "",
              "## External linear probe (patient-grouped 5-fold CV x "
              f"{args.repeats} repeats; patient score = top-3 mean)", "",
              "`sysu`: 100 tumors vs 20 same-site cerebrovascular patients (primary). "
              "`all`: adds 220 CQ500 normals from another site (site-confounded). "
              "`auc_pooled` and its CI use the patient score averaged over repeats, "
              "bootstrap stratified by group.", "", _md(probe), ""]
    (out_dir / "domain_shift_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote {out_dir / 'domain_shift_report.md'}")


if __name__ == "__main__":
    main()
