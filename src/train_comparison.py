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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

# Ensure project root in python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    CLASS_NAMES,
    DEFAULT_DATASET_DIR,
    get_stratified_split,
    load_dataset_filelist,
)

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
}


class BrainTumorCTDataset(Dataset):
    """PyTorch Dataset for brain CT images with augmentation and preprocessing."""

    def __init__(self, paths: List[Path], labels: np.ndarray, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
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
    """Train model for one epoch."""
    model.train()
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
    device: Optional[torch.device] = None,
    save_ckpt_path: Optional[Path] = None,
    verbose: bool = True,
) -> Dict:
    """Train a transfer learning model and evaluate predictive + efficiency metrics."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_info = MODELS_CATALOG[model_key]
    timm_id = model_info["timm_id"]
    display_name = model_info["display_name"]

    if verbose:
        print(f"\n{'='*70}\n[TRAINING] {display_name} ({timm_id})\n{'='*70}")

    # Initialize model with pre-trained ImageNet weights
    model = timm.create_model(timm_id, pretrained=True, num_classes=num_classes).to(device)

    # Benchmark efficiency before training (pure forward latency)
    eff_metrics = benchmark_efficiency(model, device)
    if verbose:
        print(f"Latency: {eff_metrics['latency_ms']} ms/img | "
              f"Throughput: {eff_metrics['throughput_fps']} FPS | "
              f"Params: {eff_metrics['total_parameters']/1e6:.2f}M | "
              f"VRAM: {eff_metrics['peak_vram_mib']} MiB")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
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

    # Detailed metrics
    acc = float(accuracy_score(y_true, y_pred))
    sens = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred)

    # Calculate specificity: TN / (TN + FP)
    tn = int(cm[0, 0])
    fp = int(cm[0, 1])
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    auc = 0.0
    try:
        auc = float(roc_auc_score(y_true, y_probs[:, 1]))
    except Exception:
        auc = 0.0

    if verbose:
        print("\nTest Set Final Results:")
        print(f"  Accuracy:    {acc*100:.2f}%")
        print(f"  Sensitivity: {sens*100:.2f}%")
        print(f"  Specificity: {spec*100:.2f}%")
        print(f"  Precision:   {prec*100:.2f}%")
        print(f"  F1-Score:    {f1:.4f}")
        print(f"  AUC-ROC:     {auc:.4f}")

    return {
        "model_key": model_key,
        "display_name": display_name,
        "timm_id": timm_id,
        "training_time_sec": round(training_time_sec, 2),
        "test_loss": round(t_loss, 4),
        "accuracy": round(acc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1_score": round(f1, 4),
        "auc_roc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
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


def main():
    parser = argparse.ArgumentParser(description="Thesis Experiment: MobileNetV4 vs RepViT vs SHViT on CT Scan")
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATASET_DIR), help="Path to CT dataset directory")
    parser.add_argument("--models", type=str, nargs="+", default=["mobilenetv4", "repvit", "shvit"],
                        choices=list(MODELS_CATALOG.keys()), help="Architectures to compare")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs per model")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate for AdamW")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--max_samples", type=int, default=None, help="Sample limit per class for fast execution")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory for output results and plots")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # Load dataset paths & labels
    paths, labels = load_dataset_filelist(Path(args.data_dir), max_samples_per_class=args.max_samples)
    print(f"Total dataset samples: {len(paths)} ({np.sum(labels == 0)} Healthy, {np.sum(labels == 1)} Tumor)")

    # 70% Train, 15% Validation, 15% Test
    train_idx, val_idx, test_idx = get_stratified_split(labels, 0.70, 0.15, 0.15, random_state=42)
    print(f"Split sizes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    train_tf, val_test_tf = get_data_transforms(img_size=224)

    train_ds = BrainTumorCTDataset([paths[i] for i in train_idx], labels[train_idx], transform=train_tf)
    val_ds = BrainTumorCTDataset([paths[i] for i in val_idx], labels[val_idx], transform=val_test_tf)
    test_ds = BrainTumorCTDataset([paths[i] for i in test_idx], labels[test_idx], transform=val_test_tf)

    num_workers = 2 if sys.platform != "win32" else 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    comparison_results: Dict[str, Dict] = {}

    for model_key in args.models:
        ckpt_path = output_dir / "checkpoints" / f"best_{model_key}.pt"
        res = train_and_evaluate_model(
            model_key=model_key,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            num_classes=len(CLASS_NAMES),
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            device=device,
            save_ckpt_path=ckpt_path,
            verbose=True,
        )
        comparison_results[model_key] = res

    # Generate visual comparison plots
    generate_comparison_plots(comparison_results, output_dir)

    # Save summary JSON
    summary_path = output_dir / "comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(comparison_results, f, indent=2, ensure_ascii=False)
    print(f"\nExperiment complete! Summary saved to: {summary_path}")

    # Print Final Academic Markdown Table
    print("\n" + "=" * 95)
    print("RESUMEN COMPARATIVO FINAL: DESEMPEÑO Y EFICIENCIA COMPUTACIONAL")
    print("=" * 95)
    header = (
        f"{'Modelo':<16} | {'Params':<8} | {'Latencia':<10} | {'Throughput':<11} | "
        f"{'Accuracy':<9} | {'Sensitivity':<11} | {'Specificity':<11} | {'F1-Score':<8} | {'AUC':<6}"
    )
    print(header)
    print("-" * 95)
    for res in comparison_results.values():
        name = res["display_name"].split()[0]
        params = f"{res['efficiency']['total_parameters']/1e6:.2f}M"
        lat = f"{res['efficiency']['latency_ms']:.2f} ms"
        fps = f"{res['efficiency']['throughput_fps']:.1f} FPS"
        acc = f"{res['accuracy']*100:.2f}%"
        sens = f"{res['sensitivity']*100:.2f}%"
        spec = f"{res['specificity']*100:.2f}%"
        f1 = f"{res['f1_score']:.4f}"
        auc = f"{res['auc_roc']:.4f}"
        print(f"{name:<16} | {params:<8} | {lat:<10} | {fps:<11} | {acc:<9} | {sens:<11} | {spec:<11} | {f1:<8} | {auc:<6}")
    print("=" * 95)


if __name__ == "__main__":
    main()
