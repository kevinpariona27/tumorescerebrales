"""Evaluation metrics and plotting utilities replicating Ghasemi et al. (2025).

Calculates:
- Accuracy
- Precision, Sensitivity (Recall), Specificity, F1-Score
- Confusion Matrix (TP, FP, TN, FN)
- ROC curve and Area Under the Curve (AUC)
- Generates publication-ready figures saved in results/
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Union[float, Dict[str, float]]]:
    """Compute all evaluation metrics reported in Ghasemi et al. (2025)."""
    if class_names is None:
        class_names = ["Healthy", "Tumor"]

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_true, y_pred)

    # Calculate per-class metrics (Sensitivity, Specificity, Precision, F1)
    per_class_metrics = {}
    for idx, cname in enumerate(class_names):
        # One-vs-rest binary breakdown
        tp = int(cm[idx, idx])
        fn = int(np.sum(cm[idx, :]) - tp)
        fp = int(np.sum(cm[:, idx]) - tp)
        tn = int(np.sum(cm) - (tp + fn + fp))

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0

        per_class_metrics[cname] = {
            "sensitivity": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
            "precision": round(float(precision), 4),
            "f1_score": round(float(f1), 4),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        }

    # Macro specificity across classes
    macro_specificity = float(np.mean([m["specificity"] for m in per_class_metrics.values()]))

    # ROC AUC calculation
    auc_score = 0.0
    if y_probs is not None:
        try:
            if y_probs.ndim == 2 and y_probs.shape[1] == 2:
                auc_score = float(roc_auc_score(y_true, y_probs[:, 1]))
            else:
                auc_score = float(roc_auc_score(y_true, y_probs, multi_class="ovr"))
        except Exception:
            auc_score = 0.0

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "sensitivity_macro": round(rec_macro, 4),
        "specificity_macro": round(macro_specificity, 4),
        "f1_macro": round(f1_macro, 4),
        "auc_roc": round(auc_score, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_metrics,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Confusion Matrix",
):
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap="Blues")
    fig.colorbar(cax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Labels", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Labels", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=15)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if cm[i, j] > np.max(cm) / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Training and Validation History",
):
    """Plot and save loss and accuracy curves across epochs (matching paper Figures 9 & 10)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss plot
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Training Loss", color="royalblue", lw=2)
    ax1.plot(epochs, history["val_loss"], label="Validation Loss", color="darkorange", lw=2)
    ax1.set_xlabel("Epochs", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.set_title("Training and Validation Loss", fontsize=12, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2.plot(epochs, history["train_acc"], label="Training Accuracy", color="royalblue", lw=2)
    ax2.plot(epochs, history["val_acc"], label="Validation Accuracy", color="darkorange", lw=2)
    ax2.set_xlabel("Epochs", fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=11)
    ax2.set_title("Training and Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "ROC Curve",
):
    """Plot and save ROC curve (matching paper Figure 11)."""
    plt.figure(figsize=(7, 6))

    if y_probs.shape[1] == 2:
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        auc_val = roc_auc_score(y_true, y_probs[:, 1])
        plt.plot(fpr, tpr, color="crimson", lw=2, label=f"Tumor vs Healthy (AUC = {auc_val:.4f})")
    else:
        for idx, cname in enumerate(class_names):
            y_binary = (y_true == idx).astype(int)
            fpr, tpr, _ = roc_curve(y_binary, y_probs[:, idx])
            auc_val = roc_auc_score(y_binary, y_probs[:, idx])
            plt.plot(fpr, tpr, lw=2, label=f"{cname} (AUC = {auc_val:.4f})")

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()
