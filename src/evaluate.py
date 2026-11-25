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


def compute_binary_test_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_positive: np.ndarray,
    positive_label: int = 1,
) -> Dict[str, Union[float, List[List[int]]]]:
    """Clinical test-set metrics for the binary Healthy (0) vs Tumor (1) task.

    ``sensitivity`` is the recall of the positive (Tumor) class and
    ``specificity`` the recall of the negative (Healthy) class. ``precision``
    and ``f1_score`` stay macro-averaged, as defined in the thesis.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    negative_label = 1 - positive_label
    cm = confusion_matrix(y_true, y_pred, labels=[negative_label, positive_label])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    try:
        auc = float(roc_auc_score(y_true, np.asarray(y_prob_positive)))
    except ValueError:  # a single class present in y_true
        auc = float("nan")

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round((sensitivity + specificity) / 2.0, 4),
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "auc_roc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
    }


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


def compute_mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
) -> Dict[str, Union[float, int, bool, str]]:
    """Compute paired McNemar test with continuity correction (Dietterich, 1998; Lecture Sem 07).
    
    Tests H0: Both classifiers have equal error rates on the paired test set.
    Statistic: chi2 = (|b - c| - 1)^2 / (b + c)
    where:
      b = number of samples correctly classified by A but misclassified by B
      c = number of samples misclassified by A but correctly classified by B
    """
    import scipy.stats as stats

    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)

    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    a = int(np.sum(correct_a & correct_b))      # Both correct
    b = int(np.sum(correct_a & (~correct_b)))   # Only A correct
    c = int(np.sum((~correct_a) & correct_b))   # Only B correct
    d = int(np.sum((~correct_a) & (~correct_b)))# Both misclassified

    total_disagreements = b + c
    if total_disagreements == 0:
        chi2_stat = 0.0
        p_value = 1.0
    else:
        chi2_stat = float(((abs(b - c) - 1.0) ** 2) / total_disagreements)
        p_value = float(stats.chi2.sf(chi2_stat, df=1))

    is_significant = bool(p_value < 0.05 and chi2_stat > 3.841)

    conclusion = (
        f"{model_a_name} es significativamente superior a {model_b_name} (p < 0.05)"
        if (is_significant and b > c)
        else (
            f"{model_b_name} es significativamente superior a {model_a_name} (p < 0.05)"
            if (is_significant and c > b)
            else "No existe diferencia estadísticamente significativa (p >= 0.05)"
        )
    )

    return {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "both_correct_a_and_b": a,
        "only_a_correct_b": b,
        "only_b_correct_c": c,
        "both_incorrect_d": d,
        "chi2_stat": round(chi2_stat, 4),
        "p_value": round(p_value, 5),
        "critical_val_alpha_005": 3.841,
        "is_significant": is_significant,
        "conclusion": conclusion,
    }


def compute_wilson_ci(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Calculate Wilson score interval for binomial proportions (Accuracy, Sensitivity, Specificity)."""
    import scipy.stats as stats

    if total == 0:
        return 0.0, 0.0

    z = stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0)
    p_hat = successes / total

    denominator = 1.0 + (z ** 2) / total
    centre = (p_hat + (z ** 2) / (2.0 * total)) / denominator
    margin = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * total)) / total)) / denominator

    lower = max(0.0, float(centre - margin))
    upper = min(1.0, float(centre + margin))
    return round(lower, 4), round(upper, 4)


def determine_pareto_frontier(
    models_data: List[Dict[str, Union[str, float]]],
    latency_key: str = "latency_ms",
    performance_key: str = "f1_score",
) -> List[Dict[str, Union[str, float, bool]]]:
    """Identify models situated on the empirical Pareto-optimal frontier (Lecture Sem 07, Slide 32).
    
    A model A dominates model B if:
      Latency(A) <= Latency(B) AND Performance(A) >= Performance(B)
      with at least one strict inequality.
    """
    results = []
    n = len(models_data)
    for i in range(n):
        a = models_data[i]
        is_dominated = False
        for j in range(n):
            if i == j:
                continue
            b = models_data[j]
            # Check if b dominates a: b is faster or equal AND b has higher or equal performance
            lat_a, perf_a = float(a[latency_key]), float(a[performance_key])
            lat_b, perf_b = float(b[latency_key]), float(b[performance_key])

            better_or_equal_lat = (lat_b <= lat_a)
            better_or_equal_perf = (perf_b >= perf_a)
            strictly_better = (lat_b < lat_a) or (perf_b > perf_a)

            if better_or_equal_lat and better_or_equal_perf and strictly_better:
                is_dominated = True
                break

        res_item = dict(a)
        res_item["is_pareto_optimal"] = not is_dominated
        results.append(res_item)

    return results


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
