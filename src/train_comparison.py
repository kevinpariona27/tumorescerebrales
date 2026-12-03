"""Comparative study of MobileNetV4, RepViT and SHViT for CT Brain Tumor Classification.

Thesis / Research Proposal Implementation:
Author: Kevin Maik Pariona Vilca
Title: "Comparación del desempeño y la eficiencia computacional de MobileNetV4, RepViT y
        SHViT para la clasificación de imágenes de tumores cerebrales en tomografía
        computarizada mediante transferencia de aprendizaje."

Dataset: Brain Tumor CT Scan Images (Kaggle / murtozalikhon: Healthy vs Tumor)
Seed Literature: Mathivanan et al. (Scientific Reports 2024, 14:7232)
                 Ghasemi et al. (Scientific Reports 2025, 15:35085)

Evaluates:
1. Classification Performance: Accuracy, Sensitivity (Recall), Specificity, Precision, F1-Score, AUC-ROC.
2. Computational Efficiency: Inference Latency (ms), Throughput (FPS), Model Parameters, Peak VRAM (MiB).
3. Trade-off Analysis: Performance vs. Efficiency frontier.
"""

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Ensure project root in python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.dataset import (
    CLASS_NAMES,
    DEFAULT_DATASET_DIR,
    get_stratified_split,
    load_dataset_filelist,
)
from src.evaluate import compute_binary_test_metrics
from src.masking import apply_mask_mode


def mask_mode_from_cfg(data_cfg: Dict) -> str:
    """``data.mask_mode`` if set, else ``head`` when the legacy ``data.mask_background`` flag is on."""
    return data_cfg.get("mask_mode") or ("head" if data_cfg.get("mask_background") else "none")
from src.reproducibility import make_generator, seed_worker, set_seed
from src.splits import load_fold, splits_file_for_seed
from src.treatments import apply_treatment, set_frozen_norm_eval

# Canonical architectures under investigation
MODELS_CATALOG: Dict[str, Dict[str, str]] = {
    "mobilenetv4": {
        "display_name": "MobileNetV4-Small",
        "timm_id": "mobilenetv4_conv_small.e2400_r224_in1k",
    },
    "repvit": {
        "display_name": "RepViT-M1",
        "timm_id": "repvit_m1.dist_in1k",
    },
    "shvit": {
        "display_name": "SHViT-S1",
        "timm_id": "shvit_s1.in1k",
    },
    "mobilenetv3": {
        "display_name": "MobileNetV3-Large (Baseline Semilla)",
        "timm_id": "mobilenetv3_large_100.ra_in1k",
    },
    "resnet18": {
        "display_name": "ResNet18 (Baseline)",
        "timm_id": "resnet18.a1_in1k",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0 (Baseline)",
        "timm_id": "efficientnet_b0.ra_in1k",
    },
}


# Decoded images already resized to the network input size, shared by every
# dataset instance of the process (folds, models and treatments of a grid).
_RESIZED_IMAGE_CACHE: Dict[Tuple[str, int, bool], Image.Image] = {}


class BrainTumorCTDataset(Dataset):
    """PyTorch Dataset for brain CT images with augmentation and preprocessing.

    With ``cache_size`` set, each image is decoded and resized to
    ``cache_size x cache_size`` once and kept in RAM. Every transform pipeline
    starts with the same ``Resize``, which is a no-op on an image of that size,
    so cached and uncached samples are identical; only disk I/O is saved.
    With ``mask_background`` everything outside the head is set to black
    before any transform (removes burned-in text and scanner-bed shortcuts).
    """

    def __init__(self, paths: List[Path], labels: np.ndarray, transform=None, cache_size: Optional[int] = None,
                 mask_background: bool = False, mask_mode: Optional[str] = None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
        self.cache_size = cache_size
        # ``mask_mode`` (none|head|background) wins; ``mask_background=True`` is the legacy spelling of "head".
        self.mask_mode = mask_mode or ("head" if mask_background else "none")
        self.mask_background = self.mask_mode == "head"

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, path: Path) -> Image.Image:
        if self.cache_size is None:
            return apply_mask_mode(Image.open(path).convert("RGB"), self.mask_mode)
        key = (str(path), self.cache_size, self.mask_mode)
        image = _RESIZED_IMAGE_CACHE.get(key)
        if image is None:
            with Image.open(path) as raw:
                image = transforms.Resize((self.cache_size, self.cache_size))(raw.convert("RGB"))
            image = apply_mask_mode(image, self.mask_mode)
            _RESIZED_IMAGE_CACHE[key] = image
        return image

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = self._load(self.paths[idx])
        if self.transform is not None:
            image = self.transform(image)
        label = int(self.labels[idx])
        return image, label


def get_data_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build train and validation/test transforms matching medical transfer learning standards."""
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=0, scale=(0.85, 1.15)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_test_transform


@torch.inference_mode()
def benchmark_efficiency(
    model: nn.Module,
    device: torch.device,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    warmup_runs: int = 40,
    test_runs: int = 150,
) -> Dict[str, float]:
    """Measure inference latency (ms), throughput (FPS), parameter count, and VRAM."""
    model.eval()
    dummy = torch.randn(*input_size, device=device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Warmup runs
    for _ in range(warmup_runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # Benchmark loop
    start_time = time.perf_counter()
    for _ in range(test_runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_bytes = torch.cuda.max_memory_allocated(device)
        peak_vram_mib = peak_vram_bytes / (1024 ** 2)
    else:
        peak_vram_mib = 0.0

    total_time = time.perf_counter() - start_time
    latency_ms = (total_time / test_runs) * 1000.0
    throughput_fps = test_runs / total_time

    return {
        "latency_ms": round(latency_ms, 2),
        "throughput_fps": round(throughput_fps, 1),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "peak_vram_mib": round(peak_vram_mib, 2),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train model for one epoch (frozen BatchNorm layers stay in eval mode)."""
    model.train()
    set_frozen_norm_eval(model)
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == targets).sum().item()
        total += len(targets)

    return total_loss / total, correct / total


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on a dataset loader; returns loss, acc, true, preds, probs."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * len(targets)

        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        correct += (preds == targets.cpu().numpy()).sum()
        total += len(targets)

        all_targets.extend(targets.cpu().numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.array([])
    return (
        total_loss / total,
        correct / total,
        np.array(all_targets),
        np.array(all_preds),
        probs_arr,
    )


def train_and_evaluate_model(
    model_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int = 2,
    epochs: int = 25,
    lr: float = 0.0001,
    patience: int = 5,
    treatment: str = "t3_full",
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
    save_ckpt_path: Optional[Path] = None,
    verbose: bool = True,
) -> Dict:
    """Train a transfer learning model under controlled experimental treatments.
    
    Treatments (Dr. Jose Yauri's experimental design):
      - 't1_frozen': Feature Extractor (Backbone 100% frozen, only classification head trainable).
      - 't2_unfreeze_25': Partial Fine-Tuning (Top 25% of layers unfreezed for domain adaptation).
      - 't3_full': Full End-to-End Fine-Tuning (100% of layers trainable).
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_info = MODELS_CATALOG[model_key]
    timm_id = model_info["timm_id"]
    display_name = model_info["display_name"]

    if verbose:
        print(f"\n{'='*70}\n[TRAINING] {display_name} ({timm_id}) | Tratamiento: {treatment.upper()}\n{'='*70}")

    # Initialize model with pre-trained ImageNet weights
    model = timm.create_model(timm_id, pretrained=True, num_classes=num_classes).to(device)

    # Configure experimental treatment over real layer groups (see src/treatments.py)
    treatment_info = apply_treatment(model, treatment)
    treatment = treatment_info["treatment"]
    if verbose:
        print(f"  -> {treatment}: {treatment_info['unfrozen_backbone_groups']}/"
              f"{treatment_info['n_backbone_groups']} backbone layer groups unfrozen + classifier")

    # Benchmark efficiency before training (pure forward latency)
    eff_metrics = benchmark_efficiency(model, device)
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    eff_metrics["trainable_parameters"] = trainable_p

    if verbose:
        print(f"Latency: {eff_metrics['latency_ms']} ms/img | "
              f"Throughput: {eff_metrics['throughput_fps']} FPS | "
              f"Params: {eff_metrics['total_parameters']/1e6:.2f}M (Entrenables: {trainable_p/1e6:.2f}M) | "
              f"VRAM: {eff_metrics['peak_vram_mib']} MiB")

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss = float("inf")
    patience_counter = 0
    best_weights = copy.deepcopy(model.state_dict())

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, _, _, _ = evaluate_model(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_acc)

        if verbose and (epoch % 5 == 0 or epoch == 1 or epoch == epochs):
            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Train Loss: {tr_loss:.4f} | Acc: {tr_acc*100:.2f}% || "
                  f"Val Loss: {v_loss:.4f} | Acc: {v_acc*100:.2f}% (lr: {scheduler.get_last_lr()[0]:.2e})")

        # Early stopping logic
        if v_loss < best_loss - 1e-4:
            best_loss = v_loss
            patience_counter = 0
            best_weights = copy.deepcopy(model.state_dict())
            if save_ckpt_path:
                save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_weights, save_ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (patience={patience}).")
                break

    training_time_sec = time.time() - t_start

    # Load best model weights for final testing
    model.load_state_dict(best_weights)

    # Final evaluation on unseen test set
    t_loss, t_acc, y_true, y_pred, y_probs = evaluate_model(model, test_loader, criterion, device)

    # Detailed metrics; sensitivity is Tumor-class recall (not macro recall)
    metrics = compute_binary_test_metrics(y_true, y_pred, y_probs[:, 1])

    if verbose:
        print("\nTest Set Final Results:")
        print(f"  Accuracy:          {metrics['accuracy']*100:.2f}%")
        print(f"  Sensitivity:       {metrics['sensitivity']*100:.2f}%")
        print(f"  Specificity:       {metrics['specificity']*100:.2f}%")
        print(f"  Balanced accuracy: {metrics['balanced_accuracy']*100:.2f}%")
        print(f"  Precision (macro): {metrics['precision']*100:.2f}%")
        print(f"  F1-Score (macro):  {metrics['f1_score']:.4f}")
        print(f"  AUC-ROC:           {metrics['auc_roc']:.4f}")

    return {
        "model_key": model_key,
        "display_name": display_name,
        "timm_id": timm_id,
        "treatment": treatment,
        "treatment_info": treatment_info,
        "lr": lr,
        "epochs_trained": len(history["val_loss"]),
        "training_time_sec": round(training_time_sec, 2),
        "test_loss": round(t_loss, 4),
        **metrics,
        "efficiency": eff_metrics,
        "history": history,
        "test_probs": y_probs.tolist(),
        "test_labels": y_true.tolist(),
    }


def generate_comparison_plots(results: Dict[str, Dict], output_dir: Path):
    """Generate comparative visualization plots for thesis and presentation."""
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    names = [res["display_name"].split()[0] for res in results.values()]
    accs = [res["accuracy"] * 100 for res in results.values()]
    f1s = [res["f1_score"] * 100 for res in results.values()]
    latencies = [res["efficiency"]["latency_ms"] for res in results.values()]
    fps_list = [res["efficiency"]["throughput_fps"] for res in results.values()]
    params_m = [res["efficiency"]["total_parameters"] / 1e6 for res in results.values()]

    colors = ["#2b5c8f", "#e67e22", "#27ae60", "#8e44ad"][:len(names)]

    # 1. Bar Chart: Predictive Performance (Accuracy & F1)
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, accs, width, label="Accuracy (%)", color="#2980b9")
    rects2 = ax.bar(x + width/2, f1s, width, label="F1-Score (%)", color="#27ae60")
    ax.set_ylabel("Porcentaje (%)", fontsize=11, fontweight="bold")
    ax.set_title("Comparativa de Desempeño Predictivo en CT", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11, fontweight="bold")
    ax.set_ylim([max(0, min(accs + f1s) - 10), 102])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(plots_dir / "comparison_accuracy_f1.png", dpi=300)
    plt.close()

    # 2. Bar Chart: Computational Efficiency (Latency & FPS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(names, latencies, color="#e74c3c", width=0.5)
    ax1.set_ylabel("Latencia (ms/imagen)", fontsize=11, fontweight="bold")
    ax1.set_title("Tiempo de Inferencia en GPU (menor es mejor)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for i, v in enumerate(latencies):
        ax1.text(i, v + 0.1, f"{v:.2f} ms", ha="center", fontsize=10, fontweight="bold")

    ax2.bar(names, fps_list, color="#16a085", width=0.5)
    ax2.set_ylabel("Throughput (FPS)", fontsize=11, fontweight="bold")
    ax2.set_title("Rendimiento en Cuadros por Segundo (mayor es mejor)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for i, v in enumerate(fps_list):
        ax2.text(i, v + 2, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plots_dir / "comparison_latency_fps.png", dpi=300)
    plt.close()

    # 3. Trade-off Scatter Plot: Accuracy vs Latency (Central Thesis Plot)
    plt.figure(figsize=(8, 6))
    for i, name in enumerate(names):
        plt.scatter(latencies[i], accs[i], s=params_m[i] * 60, color=colors[i], alpha=0.85, label=f"{name} ({params_m[i]:.2f}M params)")
        plt.annotate(
            f"{name}\n({accs[i]:.1f}%, {latencies[i]:.2f}ms)",
            (latencies[i], accs[i]),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=10,
            fontweight="bold",
        )
    plt.xlabel("Latencia de Inferencia en GPU (ms/imagen) [Menor es mejor]", fontsize=11, fontweight="bold")
    plt.ylabel("Accuracy en Prueba (%) [Mayor es mejor]", fontsize=11, fontweight="bold")
    plt.title("Frontera de Trade-off: Desempeño vs. Eficiencia Computacional", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title="Modelos (tamaño proporcional a parámetros)", loc="lower left")
    plt.tight_layout()
    plt.savefig(plots_dir / "tradeoff_accuracy_vs_latency.png", dpi=300)
    plt.close()

    # 4. Multi-ROC Curve comparison
    plt.figure(figsize=(7, 6))
    for i, (k, res) in enumerate(results.items()):
        y_t = np.array(res["test_labels"])
        y_p = np.array(res["test_probs"])
        if y_p.ndim == 2 and y_p.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_t, y_p[:, 1])
            auc_val = res["auc_roc"]
            plt.plot(fpr, tpr, color=colors[i], lw=2, label=f"{names[i]} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5)
    plt.xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    plt.title("Comparativa de Curvas ROC (CT Brain Tumor)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curves_comparison.png", dpi=300)
    plt.close()

    print(f"All comparison plots saved to: {plots_dir}")


Partition = Tuple[List[Path], np.ndarray]


def _limit_per_class(paths: List[Path], labels: np.ndarray, max_per_class: Optional[int]) -> Partition:
    """Keep at most ``max_per_class`` samples per class (smoke tests only)."""
    labels = np.asarray(labels)
    if not max_per_class:
        return list(paths), labels
    keep: List[int] = []
    for cls in np.unique(labels):
        keep.extend(np.flatnonzero(labels == cls)[:max_per_class].tolist())
    keep.sort()
    return [paths[i] for i in keep], labels[keep]


def _legacy_partitions(data_dir: Path, max_samples: Optional[int], seed: int) -> Dict[str, Partition]:
    """Original image-level 70/15/15 split (kept only to reproduce old results)."""
    paths, labels = load_dataset_filelist(data_dir, max_samples_per_class=max_samples)
    tr, va, te = get_stratified_split(labels, 0.70, 0.15, 0.15, random_state=seed)
    pick = lambda idx: ([paths[i] for i in idx], labels[idx])
    return {"train": pick(tr), "val": pick(va), "test": pick(te)}


def _build_loaders(partitions: Dict[str, Partition], img_size: int, batch_size: int,
                   num_workers: int, seed: int, mask_mode: str = "none") -> Dict[str, DataLoader]:
    train_tf, eval_tf = get_data_transforms(img_size=img_size)
    loaders = {}
    for name, (paths, labels) in partitions.items():
        ds = BrainTumorCTDataset(paths, labels, transform=train_tf if name == "train" else eval_tf,
                                 cache_size=img_size, mask_mode=mask_mode)
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=make_generator(seed),
        )
    return loaders


def print_summary_table(results: Dict[str, Dict]) -> None:
    print("\n" + "=" * 110)
    print("RESUMEN COMPARATIVO FINAL: DESEMPEÑO Y EFICIENCIA COMPUTACIONAL")
    print("=" * 110)
    print(f"{'Modelo':<16} | {'Params':<8} | {'Latencia':<10} | {'Throughput':<11} | {'Accuracy':<9} | "
          f"{'Sensitivity':<11} | {'Specificity':<11} | {'Bal.Acc':<8} | {'F1-Score':<8} | {'AUC':<6}")
    print("-" * 110)
    for res in results.values():
        eff = res["efficiency"]
        print(f"{res['display_name'].split()[0]:<16} | {eff['total_parameters']/1e6:.2f}M{'':<3} | "
              f"{eff['latency_ms']:.2f} ms{'':<3} | {eff['throughput_fps']:.1f} FPS{'':<3} | "
              f"{res['accuracy']*100:.2f}%{'':<3} | {res['sensitivity']*100:.2f}%{'':<5} | "
              f"{res['specificity']*100:.2f}%{'':<5} | {res['balanced_accuracy']*100:.2f}% | "
              f"{res['f1_score']:.4f}{'':<2} | {res['auc_roc']:.4f}")
    print("=" * 110)


def existing_run_is_current(saved: Dict, lr: float) -> bool:
    """A saved run is reused only if it was trained with the LR selected now."""
    return "lr" in saved and abs(float(saved["lr"]) - float(lr)) <= 1e-12 * max(1.0, abs(float(lr)))


def run_experiment(partitions: Dict[str, Partition], cfg: Dict, seed: int,
                   output_dir: Path, device: torch.device, fold: Optional[int] = None,
                   models: Optional[List[str]] = None, lr_map: Optional[Dict[str, float]] = None,
                   overwrite: bool = False, save_checkpoints: bool = True,
                   make_plots: bool = True) -> Dict[str, Dict]:
    """Train each model on one fixed partition; one ``{model}.json`` per run.

    Existing run files are reused unless ``overwrite`` is set, so interrupted
    grids resume where they stopped. ``lr_map`` maps ``"model/treatment"`` to a
    tuned learning rate (falls back to ``training.lr``).
    """
    tr_cfg = cfg["training"]
    treatment = tr_cfg["treatment"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, (paths, labels) in partitions.items():
        print(f"  {name:<5}: {len(paths)} images ({int(np.sum(labels == 0))} Healthy, {int(np.sum(labels == 1))} Tumor)")

    loaders = None
    results: Dict[str, Dict] = {}
    for model_key in models or tr_cfg["models"]:
        run_file = output_dir / f"{model_key}.json"
        lr = float((lr_map or {}).get(f"{model_key}/{treatment}", tr_cfg["lr"]))
        if run_file.is_file() and not overwrite:
            with open(run_file, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            if existing_run_is_current(saved, lr):
                results[model_key] = saved
                print(f"  [skip] {model_key}: already done ({run_file.name})")
                continue
            print(f"  [rerun] {model_key}: saved run used lr={saved.get('lr')}, selected lr={lr:.0e}")
        if loaders is None:
            loaders = _build_loaders(partitions, cfg["data"]["img_size"], tr_cfg["batch_size"],
                                     tr_cfg["num_workers"], seed, mask_mode=mask_mode_from_cfg(cfg["data"]))
        # Re-seed per model so each run is independent of model order.
        set_seed(seed, deterministic=tr_cfg.get("deterministic", True))
        res = train_and_evaluate_model(
            model_key=model_key,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            test_loader=loaders["test"],
            num_classes=len(CLASS_NAMES),
            epochs=tr_cfg["epochs"],
            lr=lr,
            patience=tr_cfg["patience"],
            treatment=treatment,
            weight_decay=tr_cfg["weight_decay"],
            device=device,
            save_ckpt_path=(output_dir / "checkpoints" / f"best_{model_key}.pt") if save_checkpoints else None,
            verbose=True,
        )
        res["seed"] = seed
        res["fold"] = fold
        res["mask_background"] = mask_mode_from_cfg(cfg["data"]) == "head"
        res["mask_mode"] = mask_mode_from_cfg(cfg["data"])
        res["test_paths"] = [str(p) for p in partitions["test"][0]]
        with open(run_file, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False)
        results[model_key] = res

    if make_plots:
        generate_comparison_plots(results, output_dir)
    with open(output_dir / "comparison_summary.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "fold": fold, "config": cfg}, fh, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_dir}")
    print_summary_table(results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Thesis Experiment: MobileNetV4 vs RepViT vs SHViT on CT Scan")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="YAML experiment config")
    parser.add_argument("--data_dir", type=str, default=None, help="Override data.dataset_dir")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                        choices=list(MODELS_CATALOG.keys()), help="Override training.models")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override training.lr")
    parser.add_argument("--patience", type=int, default=None, help="Override training.patience")
    parser.add_argument("--treatment", type=str, default=None,
                        choices=["t1_frozen", "t2_unfreeze_25", "t3_full"],
                        help="Experimental treatment: t1_frozen (0%%), t2_unfreeze_25 (25%%), or t3_full (100%%)")
    parser.add_argument("--seed", type=int, default=None, help="Seed (default: first of splits.seeds)")
    parser.add_argument("--split", type=str, default="group", choices=["group", "legacy"],
                        help="group: leak-free group CV from build_splits; legacy: old image-level 70/15/15")
    parser.add_argument("--fold", type=str, default="all", help="Fold index or 'all' (group split only)")
    parser.add_argument("--max_samples", type=int, default=None, help="Sample limit per class (smoke tests)")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output_dir")
    parser.add_argument("--mask_background", action="store_true", help="Black out everything outside the head")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides={
        "data.dataset_dir": args.data_dir,
        "data.mask_background": True if args.mask_background else None,
        "training.models": args.models,
        "training.epochs": args.epochs,
        "training.batch_size": args.batch_size,
        "training.lr": args.lr,
        "training.patience": args.patience,
        "training.treatment": args.treatment,
        "output_dir": args.output_dir,
    })
    seed = args.seed if args.seed is not None else int(cfg["splits"]["seeds"][0])
    data_dir = Path(cfg["data"]["dataset_dir"])
    out_root = resolve_path(cfg["output_dir"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Split: {args.split} | Seed: {seed} | Treatment: {cfg['training']['treatment']}")

    if args.split == "legacy":
        run_experiment(_legacy_partitions(data_dir, args.max_samples, seed), cfg, seed, out_root, device)
        return

    splits_path = splits_file_for_seed(resolve_path(cfg["splits"]["output_dir"]), seed)
    if not splits_path.is_file():
        raise SystemExit(f"Split file not found: {splits_path}\n"
                         f"Build it first: python -m src.build_splits --config {args.config}")
    with open(splits_path, "r", encoding="utf-8") as fh:
        n_folds = int(json.load(fh)["meta"]["n_folds"])
    fold_ids = range(n_folds) if args.fold == "all" else [int(args.fold)]

    for k in fold_ids:
        print(f"\n{'#' * 70}\n# Fold {k + 1}/{n_folds} (seed {seed})\n{'#' * 70}")
        fold = load_fold(splits_path, k, data_dir)
        partitions = {name: _limit_per_class(*fold[name], args.max_samples) for name in ("train", "val", "test")}
        run_dir = out_root / "group_cv" / f"seed{seed}" / cfg["training"]["treatment"] / f"fold{k}"
        run_experiment(partitions, cfg, seed, run_dir, device, fold=k)


if __name__ == "__main__":
    main()
