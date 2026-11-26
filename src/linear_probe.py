"""T1 treatment as a converged linear probe on frozen ImageNet features.

The backbone is frozen in T1, so its pooled pre-logit features do not depend
on training. They are extracted once per model (eval mode, no augmentation),
standardized with training statistics, and an L2 logistic regression (lbfgs)
is trained to convergence. The inverse regularization ``C`` is chosen on the
fold's validation partition (highest macro-F1, ties: lower log-loss); the
test partition is only used for the final metrics.

This replaces the SGD linear probe, which hit the 20-epoch cap and the edge of
its LR grid for most models. Results use the same JSON layout as the CNN grid:
results/group_cv/seed{S}/t1_frozen/fold{k}/{model}.json

Usage:
    .venv\\Scripts\\python.exe -m src.linear_probe --seeds 42
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.evaluate import compute_binary_test_metrics
from src.splits import load_fold, splits_file_for_seed
from src.train_comparison import MODELS_CATALOG, BrainTumorCTDataset, get_data_transforms
from src.train_hybrid import map_paths_to_cache

TREATMENT = "t1_frozen"


def build_feature_extractor(model_key: str, pretrained: bool = True) -> nn.Module:
    """timm backbone returning pooled pre-logit features (``num_classes=0``)."""
    return timm.create_model(MODELS_CATALOG[model_key]["timm_id"], pretrained=pretrained, num_classes=0).eval()


@torch.inference_mode()
def extract_features(model: nn.Module, paths: Sequence[Path], img_size: int, device: torch.device,
                     batch_size: int = 64) -> np.ndarray:
    """Features of every image with the evaluation transform (no augmentation)."""
    _, eval_tf = get_data_transforms(img_size)
    dataset = BrainTumorCTDataset(list(paths), np.zeros(len(paths), dtype=np.int64), transform=eval_tf,
                                  cache_size=img_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = model.to(device).eval()
    chunks = [model(images.to(device)).float().cpu().numpy() for images, _ in loader]
    return np.concatenate(chunks, axis=0)


def select_c(trials: List[Dict]) -> float:
    """Highest validation macro-F1, ties broken by lower validation log-loss."""
    return float(max(trials, key=lambda t: (round(t["val_f1"], 6), -t["val_log_loss"]))["C"])


def is_grid_edge(value: float, grid: Sequence[float]) -> bool:
    return len(grid) > 1 and (np.isclose(value, min(grid)) or np.isclose(value, max(grid)))


def _probe(c: float, max_iter: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=c, max_iter=max_iter, solver="lbfgs")),
    ])


def fit_linear_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                     c_grid: Sequence[float], max_iter: int = 5000) -> Tuple[Pipeline, Dict]:
    """Fit one probe per C on train, pick C on validation, return the chosen probe."""
    trials, fitted = [], {}
    for c in c_grid:
        probe = _probe(float(c), max_iter).fit(X_tr, y_tr)
        proba = probe.predict_proba(X_val)
        n_iter = int(np.max(probe.named_steps["logreg"].n_iter_))
        trials.append({
            "C": float(c),
            "val_f1": float(f1_score(y_val, proba.argmax(axis=1), average="macro")),
            "val_log_loss": float(log_loss(y_val, proba, labels=[0, 1])),
            "n_iter": n_iter,
            "converged": n_iter < max_iter,
        })
        fitted[float(c)] = probe
    best_c = select_c(trials)
    best = next(t for t in trials if t["C"] == best_c)
    info = {
        "protocol": "linear_probe_logreg",
        "C": best_c,
        "val_f1": best["val_f1"],
        "val_log_loss": best["val_log_loss"],
        "n_iter": best["n_iter"],
        "converged": best["converged"],
        "c_at_grid_edge": bool(is_grid_edge(best_c, list(c_grid))),
        "feature_dim": int(X_tr.shape[1]),
        "trials": trials,
    }
    return fitted[best_c], info


def load_or_extract_features(model_key: str, image_paths: List[Path], feature_dir: Path, img_size: int,
                             device: torch.device, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cached features for every image in the split image list."""
    cache = feature_dir / f"{model_key}_{img_size}.npz"
    keys = np.array([str(p) for p in image_paths])
    if cache.is_file():
        data = np.load(cache, allow_pickle=False)
        if np.array_equal(data["paths"], keys):
            return data["features"], data["paths"]
    t0 = time.time()
    features = extract_features(build_feature_extractor(model_key), image_paths, img_size, device, batch_size)
    feature_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, features=features, paths=keys)
    print(f"  extracted {features.shape} features for {model_key} in {time.time() - t0:.1f}s", flush=True)
    return features, keys


def main() -> None:
    parser = argparse.ArgumentParser(description="T1 linear probe on frozen features over the group CV folds")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides={"output_dir": args.output_dir})
    lp = cfg["linear_probe"]
    seeds = args.seeds or [int(s) for s in cfg["splits"]["seeds"]]
    models = args.models or cfg["training"]["models"] + cfg["training"].get("baselines", [])
    data_dir = Path(cfg["data"]["dataset_dir"])
    img_size = int(cfg["data"]["img_size"])
    out_root = resolve_path(cfg["output_dir"]) / "group_cv"
    splits_dir = resolve_path(cfg["splits"]["output_dir"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    first_split = json.loads(splits_file_for_seed(splits_dir, seeds[0]).read_text(encoding="utf-8"))
    image_paths = [data_dir / img["path"] for img in first_split["images"]]

    for model_key in models:
        print(f"\n=== {model_key} (T1 linear probe) ===", flush=True)
        features, feature_paths = load_or_extract_features(model_key, image_paths, resolve_path(lp["feature_dir"]),
                                                           img_size, device, int(lp["batch_size"]))
        backbone_params = sum(p.numel() for p in build_feature_extractor(model_key, pretrained=False).parameters())
        for seed in seeds:
            splits_path = splits_file_for_seed(splits_dir, seed)
            n_folds = int(json.loads(splits_path.read_text(encoding="utf-8"))["meta"]["n_folds"])
            for k in (args.folds if args.folds is not None else range(n_folds)):
                run_file = out_root / f"seed{seed}" / TREATMENT / f"fold{k}" / f"{model_key}.json"
                if run_file.is_file() and not args.overwrite:
                    saved = json.loads(run_file.read_text(encoding="utf-8"))
                    if saved.get("treatment_info", {}).get("protocol") == "linear_probe_logreg":
                        print(f"  [skip] seed {seed} fold {k}")
                        continue
                fold = load_fold(splits_path, k, data_dir)
                idx = {p: map_paths_to_cache(feature_paths, fold[p][0]) for p in ("train", "val", "test")}
                t0 = time.time()
                probe, info = fit_linear_probe(features[idx["train"]], fold["train"][1],
                                               features[idx["val"]], fold["val"][1],
                                               c_grid=lp["c_grid"], max_iter=int(lp["max_iter"]))
                proba = probe.predict_proba(features[idx["test"]])
                y_test = fold["test"][1]
                metrics = compute_binary_test_metrics(y_test, proba.argmax(axis=1), proba[:, 1])
                res = {
                    "model_key": model_key, "display_name": MODELS_CATALOG[model_key]["display_name"],
                    "timm_id": MODELS_CATALOG[model_key]["timm_id"], "treatment": TREATMENT,
                    "treatment_info": info, "lr": None, "seed": seed, "fold": k,
                    "training_time_sec": round(time.time() - t0, 2),
                    "test_loss": round(float(log_loss(y_test, proba, labels=[0, 1])), 4), **metrics,
                    "efficiency": {"total_parameters": backbone_params + info["feature_dim"] + 1,
                                   "trainable_parameters": info["feature_dim"] + 1},
                    "test_probs": proba.tolist(), "test_labels": y_test.tolist(),
                    "test_paths": [str(p) for p in fold["test"][0]],
                }
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(json.dumps(res), encoding="utf-8")
                edge = " [C at grid edge]" if info["c_at_grid_edge"] else ""
                conv = "" if info["converged"] else " [NOT converged]"
                print(f"  seed {seed} fold {k}: C={info['C']:g} val F1={info['val_f1']:.4f} | test F1="
                      f"{metrics['f1_score']:.4f} Sens={metrics['sensitivity']:.4f} Spec={metrics['specificity']:.4f}"
                      f" AUC={metrics['auc_roc']:.4f}{edge}{conv}", flush=True)


if __name__ == "__main__":
    main()
