"""Main training and evaluation script replicating Ghasemi et al. (2025).

"Detection and classification of brain tumor using a hybrid learning model in CT scan images"
Scientific Reports (2025) 15:35085

Supports:
- Feature extraction & caching (LBP, HOG, Median, ResNet50, AlexNet)
- SelectKBest feature selection (top k=10,000)
- Hybrid MLP training with PyTorch (Adam lr=0.0001, batch_size=32, 100 epochs, patience=5)
- Full ablation study: Base, Base+ResNet50, Base+AlexNet, Full Hybrid (21,265 dims)
- K-Fold cross validation and single stratified split
- Automatic saving of metrics, confusion matrices, loss curves, and ROC curves
"""

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure local imports work when executed from project root or src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    CLASS_NAMES,
    DEFAULT_DATASET_DIR,
    get_stratified_split,
    load_dataset_filelist,
)
from src.evaluate import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_history,
)
from src.feature_extractor import (
    extract_dataset_features,
    fuse_features,
    load_features_cache,
    save_features_cache,
)
from src.models import HybridMLP


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train MLP for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total


@torch.inference_mode()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate MLP model on validation or test loader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)

        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        correct += (preds == y_batch.cpu().numpy()).sum()
        total += len(y_batch)

        all_preds.extend(preds.tolist())
        all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.array([])
    return total_loss / total, correct / total, np.array(all_preds), probs_arr


def train_mlp_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 0.0001,
    dropout: float = 0.3,
    patience: int = 5,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[HybridMLP, Dict[str, List[float]], Dict[str, float]]:
    """Train HybridMLP model with early stopping matching paper specifications."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    model = HybridMLP(input_dim=input_dim, num_classes=num_classes, dropout_rate=dropout).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # PyTorch DataLoaders
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_loss = float("inf")
    patience_counter = 0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, _, _ = evaluate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_acc)

        if verbose and (epoch % 5 == 0 or epoch == 1 or epoch == epochs):
            print(f"Epoch [{epoch:03d}/{epochs:03d}] "
                  f"Train Loss: {tr_loss:.4f} | Acc: {tr_acc*100:.2f}% || "
                  f"Val Loss: {v_loss:.4f} | Acc: {v_acc*100:.2f}%")

        # Early stopping logic
        if v_loss < best_loss - 1e-4:
            best_loss = v_loss
            patience_counter = 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    # Restore best weights
    model.load_state_dict(best_weights)

    # Evaluate on test set if provided, else on val set
    eval_X = X_test if X_test is not None else X_val
    eval_y = y_test if y_test is not None else y_val
    eval_ds = TensorDataset(torch.from_numpy(eval_X), torch.from_numpy(eval_y))
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)

    test_loss, test_acc, test_preds, test_probs = evaluate_epoch(model, eval_loader, criterion, device)
    metrics = compute_classification_metrics(eval_y, test_preds, test_probs, class_names=CLASS_NAMES)
    metrics["eval_loss"] = round(test_loss, 4)

    return model, history, metrics


def run_experiment(
    data_dict: Dict[str, np.ndarray],
    model_type: str = "hybrid",
    k_best: int = 10000,
    k_folds: int = 5,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 0.0001,
    patience: int = 5,
    output_dir: Optional[Path] = None,
    save_plots: bool = True,
) -> Dict:
    """Run cross-validation or single split experiment for a given model type."""
    labels = data_dict["labels"]
    n_samples = len(labels)

    print(f"\n{'='*70}\nRunning Experiment: {model_type.upper()} on {n_samples} samples\n{'='*70}")

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    if k_folds > 1:
        # K-Fold Cross Validation
        skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
        fold_metrics: List[Dict] = []

        for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(n_samples), labels), 1):
            print(f"\n--- Fold {fold}/{k_folds} ---")
            # 85% train, 15% internal val from the train split
            sub_tr, sub_val, _ = get_stratified_split(labels[train_idx], train_ratio=0.82, val_ratio=0.18, test_ratio=0.0)
            actual_tr = train_idx[sub_tr]
            actual_val = train_idx[sub_val]

            X_tr, X_val, X_te, _ = fuse_features(
                data_dict, actual_tr, actual_val, test_idx, k_best=k_best, model_type=model_type
            )

            model, history, m = train_mlp_model(
                X_tr, labels[actual_tr], X_val, labels[actual_val], X_te, labels[test_idx],
                epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, verbose=False
            )
            print(f"Fold {fold} Test Acc: {m['accuracy']*100:.2f}% | Sensitivity: {m['sensitivity_macro']*100:.2f}% | Specificity: {m['specificity_macro']*100:.2f}%")
            fold_metrics.append(m)

        # Average metrics across folds
        avg_acc = float(np.mean([m["accuracy"] for m in fold_metrics]))
        std_acc = float(np.std([m["accuracy"] for m in fold_metrics]))
        avg_sens = float(np.mean([m["sensitivity_macro"] for m in fold_metrics]))
        avg_spec = float(np.mean([m["specificity_macro"] for m in fold_metrics]))
        avg_prec = float(np.mean([m["precision_macro"] for m in fold_metrics]))
        avg_f1 = float(np.mean([m["f1_macro"] for m in fold_metrics]))

        summary = {
            "model_type": model_type,
            "k_folds": k_folds,
            "accuracy_mean": round(avg_acc, 4),
            "accuracy_std": round(std_acc, 4),
            "sensitivity_mean": round(avg_sens, 4),
            "specificity_mean": round(avg_spec, 4),
            "precision_mean": round(avg_prec, 4),
            "f1_mean": round(avg_f1, 4),
            "folds": fold_metrics,
        }
        print(f"\nSummary for {model_type}: Acc = {avg_acc*100:.2f}% ± {std_acc*100:.2f}% | F1 = {avg_f1:.4f}")
        return summary

    else:
        # Single 70/15/15 Stratified Split
        train_idx, val_idx, test_idx = get_stratified_split(labels, 0.70, 0.15, 0.15)
        X_tr, X_val, X_te, _ = fuse_features(
            data_dict, train_idx, val_idx, test_idx, k_best=k_best, model_type=model_type
        )
        print(f"Features assembled: {X_tr.shape[1]} dims (Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)})")

        model, history, metrics = train_mlp_model(
            X_tr, labels[train_idx], X_val, labels[val_idx], X_te, labels[test_idx],
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, verbose=True
        )

        print("\nTest Evaluation Results:")
        print(f"  Accuracy:    {metrics['accuracy']*100:.2f}%")
        print(f"  Sensitivity: {metrics['sensitivity_macro']*100:.2f}%")
        print(f"  Specificity: {metrics['specificity_macro']*100:.2f}%")
        print(f"  Precision:   {metrics['precision_macro']*100:.2f}%")
        print(f"  F1-Score:    {metrics['f1_macro']:.4f}")
        print(f"  AUC-ROC:     {metrics['auc_roc']:.4f}")

        if save_plots and output_dir:
            plots_dir = output_dir / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            plot_training_history(history, save_path=plots_dir / f"history_{model_type}.png",
                                  title=f"Learning Curves ({model_type})")
            cm_arr = np.array(metrics["confusion_matrix"])
            plot_confusion_matrix(cm_arr, CLASS_NAMES, save_path=plots_dir / f"confusion_{model_type}.png",
                                  title=f"Confusion Matrix ({model_type})")

        return metrics


def _image_key(path) -> str:
    """Dataset-relative key ``Class/filename`` that survives moving the dataset folder."""
    parts = Path(str(path).replace("\\", "/")).parts
    return "/".join(parts[-2:])


def map_paths_to_cache(cache_paths, fold_paths) -> np.ndarray:
    """Indices into the feature cache for each fold image (matched by Class/filename)."""
    index = {_image_key(p): i for i, p in enumerate(cache_paths)}
    missing = [str(p) for p in fold_paths if _image_key(p) not in index]
    if missing:
        raise KeyError(f"{len(missing)} fold images are not in the feature cache, e.g. {missing[:3]}")
    return np.array([index[_image_key(p)] for p in fold_paths], dtype=np.int64)


def run_group_cv(
    data_dict: Dict[str, np.ndarray],
    cfg: Dict,
    seeds: List[int],
    folds: Optional[List[int]],
    model_type: str,
    k_best: int,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
) -> None:
    """Train the hybrid MLP on the leak-free group CV folds (same folds as the CNNs).

    One JSON per run is written to results/group_cv/seed{S}/hybrid_{model_type}/fold{k}/ghasemi_{model_type}.json
    with the same fields as src.train_comparison, so src.aggregate picks it up.
    """
    from src.config import resolve_path
    from src.evaluate import compute_binary_test_metrics
    from src.reproducibility import set_seed
    from src.splits import load_fold, splits_file_for_seed

    data_dir = Path(cfg["data"]["dataset_dir"])
    out_root = resolve_path(cfg["output_dir"]) / "group_cv"
    model_key = f"ghasemi_{model_type}"
    treatment = f"hybrid_{model_type}"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for seed in seeds:
        splits_path = splits_file_for_seed(resolve_path(cfg["splits"]["output_dir"]), seed)
        n_folds = int(json.loads(splits_path.read_text(encoding="utf-8"))["meta"]["n_folds"])
        for k in (folds if folds is not None else range(n_folds)):
            run_file = out_root / f"seed{seed}" / treatment / f"fold{k}" / f"{model_key}.json"
            if run_file.is_file():
                print(f"[skip] {run_file}")
                continue
            fold = load_fold(splits_path, k, data_dir)
            idx = {p: map_paths_to_cache(data_dict["paths"], fold[p][0]) for p in ("train", "val", "test")}
            set_seed(seed)
            t0 = time.time()
            X_tr, X_val, X_te, _ = fuse_features(data_dict, idx["train"], idx["val"], idx["test"],
                                                 k_best=k_best, model_type=model_type)
            y = data_dict["labels"]
            model, history, _ = train_mlp_model(
                X_tr, y[idx["train"]], X_val, y[idx["val"]], epochs=epochs, batch_size=batch_size,
                lr=lr, patience=patience, device=device, verbose=False,
            )
            test_loader = DataLoader(TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y[idx["test"]])),
                                     batch_size=batch_size, shuffle=False)
            with torch.no_grad():
                t_loss, _, preds, probs = evaluate_epoch(model, test_loader, nn.CrossEntropyLoss(), device)
            metrics = compute_binary_test_metrics(y[idx["test"]], preds, probs[:, 1])
            res = {
                "model_key": model_key, "display_name": f"Ghasemi {model_type} MLP", "treatment": treatment,
                "seed": seed, "fold": k, "lr": lr, "epochs_trained": len(history["val_loss"]),
                "training_time_sec": round(time.time() - t0, 2), "test_loss": round(t_loss, 4), **metrics,
                "efficiency": {"input_dims": int(X_tr.shape[1]),
                               "trainable_parameters": sum(p.numel() for p in model.parameters())},
                "history": history, "test_probs": probs.tolist(), "test_labels": y[idx["test"]].tolist(),
                "test_paths": [str(p) for p in fold["test"][0]],
            }
            run_file.parent.mkdir(parents=True, exist_ok=True)
            run_file.write_text(json.dumps(res), encoding="utf-8")
            print(f"seed {seed} fold {k}: F1={metrics['f1_score']:.4f} Sens={metrics['sensitivity']:.4f} "
                  f"Spec={metrics['specificity']:.4f} AUC={metrics['auc_roc']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Replicate Ghasemi et al. (2025) Brain Tumor CT Hybrid Classifier")
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATASET_DIR), help="Path to CT dataset directory")
    parser.add_argument("--cache_file", type=str, default="results/ct_features_cache.npz", help="Cache path for extracted features")
    parser.add_argument("--force_extract", action="store_true", help="Force feature re-extraction even if cache exists")
    parser.add_argument("--k_best", type=int, default=10000, help="Number of handcrafted features to select")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for MLP training")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate for Adam optimizer")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout probability for MLP")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--k_folds", type=int, default=0, help="Folds for cross-validation (0 for single 70/15/15 split, 5 or 10 for CV)")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "base", "base_resnet", "base_alexnet", "all_ablation"],
                        help="Model configuration or ablation suite")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit samples per class for rapid execution")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory for output metrics and plots")
    parser.add_argument("--splits_seed", type=int, nargs="+", default=None,
                        help="Run on the leak-free group CV folds of these seeds (see src.build_splits)")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="Fold subset for --splits_seed")
    parser.add_argument("--config", type=str, default=None, help="YAML config for --splits_seed mode")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_file)

    # 1. Load or extract features
    data_dict = None
    if not args.force_extract and cache_path.is_file():
        data_dict = load_features_cache(cache_path)
        # If max_samples was requested and cache has more, slice it
        if args.max_samples is not None and data_dict is not None:
            max_n = args.max_samples * 2
            if len(data_dict["labels"]) > max_n:
                print(f"Subsampling cache to {max_n} samples...")
                data_dict = {k: v[:max_n] for k, v in data_dict.items()}

    if data_dict is None:
        print(f"Loading dataset from: {args.data_dir}")
        paths, labels = load_dataset_filelist(Path(args.data_dir), max_samples_per_class=args.max_samples)
        print(f"Extracting handcrafted (LBP, HOG, Median) and deep features (ResNet50, AlexNet) for {len(paths)} images...")
        t0 = time.time()
        data_dict = extract_dataset_features(paths, labels, batch_size=32)
        print(f"Extraction completed in {time.time() - t0:.2f} seconds.")
        # Only cache if extracting full dataset or standard size
        if args.max_samples is None:
            save_features_cache(data_dict, cache_path)

    # 2a. Leak-free group CV (Phase 2 baseline)
    if args.splits_seed is not None:
        from src.config import DEFAULT_CONFIG_PATH, load_config
        cfg = load_config(args.config or DEFAULT_CONFIG_PATH, overrides={"output_dir": args.output_dir})
        modes = ["base", "base_resnet", "base_alexnet", "hybrid"] if args.mode == "all_ablation" else [args.mode]
        for m_type in modes:
            run_group_cv(data_dict, cfg, args.splits_seed, args.folds, m_type, args.k_best,
                         args.epochs, args.batch_size, args.lr, args.patience)
        return

    # 2. Run requested mode
    if args.mode == "all_ablation":
        ablation_results = {}
        for m_type in ["base", "base_resnet", "base_alexnet", "hybrid"]:
            res = run_experiment(
                data_dict, model_type=m_type, k_best=args.k_best, k_folds=args.k_folds,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                output_dir=output_dir, save_plots=True
            )
            ablation_results[m_type] = res

        summary_file = output_dir / "ablation_comparison_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(ablation_results, f, indent=2, ensure_ascii=False)
        print(f"\nAblation comparison summary saved to: {summary_file}")

    else:
        results = run_experiment(
            data_dict, model_type=args.mode, k_best=args.k_best, k_folds=args.k_folds,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
            output_dir=output_dir, save_plots=True
        )
        summary_file = output_dir / f"metrics_{args.mode}.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nExecution finished! Results saved to: {summary_file}")


if __name__ == "__main__":
    main()
