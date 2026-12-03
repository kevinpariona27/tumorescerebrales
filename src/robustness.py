"""Pure helpers for the reviewer robustness experiments.

* near-duplicate strata: distance from each test image to its fold's training set;
* label-conflicting similarity groups;
* leave-one-export-out partitions (train on one Kaggle export, test on the others);
* intensity harmonization of external slices to the Kaggle head-intensity distribution.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

_CHUNK = 512


# ---------------------------------------------------------------- near duplicates

def min_hamming_to(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Minimum pHash Hamming distance from each query hash to any reference hash."""
    query = np.asarray(query, dtype=np.uint64)
    reference = np.asarray(reference, dtype=np.uint64)
    out = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), _CHUNK):
        block = query[start:start + _CHUNK, None] ^ reference[None, :]
        out[start:start + _CHUNK] = np.bitwise_count(block).min(axis=1)
    return out


def label_conflicting_groups(groups: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``groups.csv`` whose similarity group mixes both labels (excluded rows ignored)."""
    kept = groups[~groups["excluded"].astype(bool) & (groups["group"] >= 0)]
    n_labels = kept.groupby("group")["label"].nunique()
    mixed = n_labels[n_labels > 1].index
    return kept[kept["group"].isin(mixed)].sort_values(["group", "label", "path"]).reset_index(drop=True)


def closest_cross_label_pairs(conflicts: pd.DataFrame) -> pd.DataFrame:
    """Per conflicting group, the healthy/tumor pair with the smallest pHash distance."""
    rows = []
    for gid, g in conflicts.groupby("group"):
        neg, pos = g[g.label == 0], g[g.label == 1]
        hn = np.array([int(h, 16) for h in neg.phash_hex], dtype=np.uint64)
        hp = np.array([int(h, 16) for h in pos.phash_hex], dtype=np.uint64)
        d = np.bitwise_count(hn[:, None] ^ hp[None, :])
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        rows.append({"group": gid, "group_size": len(g), "n_healthy": len(neg), "n_tumor": len(pos),
                     "distance": int(d[i, j]), "path_healthy": neg.path.iloc[i], "path_tumor": pos.path.iloc[j]})
    return pd.DataFrame(rows).sort_values(["distance", "group"]).reset_index(drop=True)


def _metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    pred = (p >= 0.5).astype(int)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return {"n": int(len(y)), "n_tumor": int(y.sum()),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)), "auroc": float(auc)}


def group_metrics(y: np.ndarray, p: np.ndarray, keys: np.ndarray) -> pd.DataFrame:
    """Metrics per value of ``keys`` (e.g. export id), plus sensitivity and specificity at 0.5."""
    y, p, keys = np.asarray(y), np.asarray(p), np.asarray(keys)
    rows = []
    for k in sorted(set(keys.tolist())):
        sel = keys == k
        m = _metrics(y[sel], p[sel])
        pred = p[sel] >= 0.5
        m["sensitivity"] = float(pred[y[sel] == 1].mean()) if (y[sel] == 1).any() else float("nan")
        m["specificity"] = float((~pred)[y[sel] == 0].mean()) if (y[sel] == 0).any() else float("nan")
        rows.append({"key": k, **m})
    return pd.DataFrame(rows)


def stratum_metrics(y: np.ndarray, p: np.ndarray, near: np.ndarray) -> Dict[str, Dict[str, float]]:
    """F1 macro and AUROC for test images with (``near``) and without (``far``) a close training neighbor."""
    y, p, near = np.asarray(y), np.asarray(p), np.asarray(near, dtype=bool)
    return {"near": _metrics(y[near], p[near]), "far": _metrics(y[~near], p[~near])}


# ---------------------------------------------------------------- export split

def leave_one_export_out(exports: np.ndarray, groups: np.ndarray, labels: np.ndarray, train_export: str,
                         val_fraction: float = 0.15, seed: int = 42) -> Dict[str, np.ndarray]:
    """Train/val from ``train_export`` only (group-disjoint); test = other exports.

    Test images whose similarity group also appears in ``train_export`` are
    dropped, so the test set shares no near-duplicate with the development data.
    """
    exports, groups, labels = np.asarray(exports), np.asarray(groups), np.asarray(labels)
    dev = np.flatnonzero(exports == train_export)
    n_inner = max(2, int(round(1.0 / val_fraction)))
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(inner.split(dev, labels[dev], groups[dev]))
    dev_groups = set(groups[dev].tolist())
    other = np.flatnonzero(exports != train_export)
    test = np.array([i for i in other if groups[i] not in dev_groups], dtype=np.int64)
    return {"train": np.sort(dev[tr_rel]), "val": np.sort(dev[va_rel]), "test": np.sort(test)}


# ---------------------------------------------------------------- harmonization

def reference_quantiles(values: np.ndarray, n: int = 256) -> np.ndarray:
    """Quantiles of the reference intensity distribution at ``n`` evenly spaced levels in [0, 1]."""
    return np.quantile(np.asarray(values, dtype=float), np.linspace(0.0, 1.0, n))


def match_to_reference(gray: np.ndarray, mask: np.ndarray, ref_q: np.ndarray,
                       counts: Optional[np.ndarray] = None) -> np.ndarray:
    """Map the masked pixels of ``gray`` (uint8) onto the reference quantiles; outside stays 0.

    Each grey level is sent to the reference quantile at its mid-rank CDF
    within the slice, so the mapping is monotone and the masked histogram
    approximates the reference one.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros_like(gray)
    vals = gray[mask]
    if vals.size == 0:
        return out
    hist = np.bincount(vals, minlength=256).astype(float)
    cdf = (np.cumsum(hist) - 0.5 * hist) / vals.size
    levels = np.linspace(0.0, 1.0, len(ref_q))
    lut = np.clip(np.rint(np.interp(cdf, levels, ref_q)), 0, 255).astype(np.uint8)
    out[mask] = lut[vals]
    return out


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUROC estimate (Hanley & McNeil, 1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def min_detectable_auc(n_pos: int, n_neg: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest AUROC that a two-sided z test against 0.5 detects with the given power."""
    from scipy.stats import norm

    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    se0 = hanley_mcneil_se(0.5, n_pos, n_neg)
    lo, hi = 0.5, 0.9999
    for _ in range(100):
        mid = (lo + hi) / 2
        if (mid - 0.5 - z_a * se0) / hanley_mcneil_se(mid, n_pos, n_neg) < z_b:
            lo = mid
        else:
            hi = mid
    return float(hi)


def image_key(path: str) -> str:
    """``Class/filename``: identifies a dataset image whatever the dataset root or separator."""
    parts = str(path).replace("\\", "/").split("/")
    return "/".join(parts[-2:])


def f1_excluding(y_true: np.ndarray, y_pred: np.ndarray, paths, excluded: set) -> Dict[str, float]:
    """Macro F1 on the test images whose ``image_key`` is not in ``excluded``."""
    keep = np.array([image_key(p) not in excluded for p in paths])
    if not keep.any():
        return {"f1": float("nan"), "n": 0}
    return {"f1": float(f1_score(np.asarray(y_true)[keep], np.asarray(y_pred)[keep], average="macro",
                                 zero_division=0)), "n": int(keep.sum())}
