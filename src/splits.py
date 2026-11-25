"""Group-aware, seeded cross-validation splits and leakage audit."""

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.dedup import hamming_matrix

PARTITIONS = ("train", "val", "test")


def splits_file_for_seed(splits_dir: Path, seed: int) -> Path:
    return Path(splits_dir) / f"folds_seed{seed}.json"


def make_group_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    n_folds: int = 5,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> List[Dict[str, np.ndarray]]:
    """Outer StratifiedGroupKFold for test folds; inner group split for validation.

    ``val_fraction`` is the share of each fold's development (non-test) data
    reserved for validation/early stopping; it is approximated by one fold of
    an inner StratifiedGroupKFold with ``round(1 / val_fraction)`` splits, so a
    similarity group never spans train, validation and test.
    """
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    idx = np.arange(len(labels))
    n_inner = max(2, int(round(1.0 / val_fraction)))
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds = []
    for k, (dev, test) in enumerate(outer.split(idx, labels, groups)):
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + k + 1)
        tr_rel, va_rel = next(inner.split(dev, labels[dev], groups[dev]))
        folds.append({
            "fold": k,
            "train": np.sort(dev[tr_rel]),
            "val": np.sort(dev[va_rel]),
            "test": np.sort(test),
        })
    return folds


def audit_folds(
    folds: Sequence[Mapping[str, np.ndarray]],
    groups: np.ndarray,
    hashes: Optional[np.ndarray] = None,
    threshold: Optional[int] = None,
) -> Dict:
    """Count groups shared between partitions and, optionally, near-duplicate
    pairs (pHash distance <= threshold) across partitions."""
    groups = np.asarray(groups)
    per_fold = []
    for f in folds:
        sets = {p: set(groups[f[p]].tolist()) for p in PARTITIONS}
        leaked = len((sets["train"] & sets["val"]) | (sets["train"] & sets["test"]) | (sets["val"] & sets["test"]))
        row = {"fold": int(f.get("fold", len(per_fold))), "leaked_groups": leaked,
               **{f"n_{p}": int(len(f[p])) for p in PARTITIONS}}
        if hashes is not None and threshold is not None:
            hashes = np.asarray(hashes, dtype=np.uint64)
            near = 0
            min_dist = 64
            for held_out in ("val", "test"):
                sub = np.concatenate([f["train"], f[held_out]])
                d = hamming_matrix(hashes[sub])[len(f["train"]):, :len(f["train"])]
                if d.size:
                    nearest = d.min(axis=1)
                    near += int(np.sum(nearest <= threshold))
                    min_dist = min(min_dist, int(nearest.min()))
            row["cross_partition_near_duplicates"] = near
            row["min_heldout_to_train_hamming"] = min_dist
        per_fold.append(row)
    return {
        "folds": per_fold,
        "leaked_groups_total": int(sum(r["leaked_groups"] for r in per_fold)),
        "cross_partition_near_duplicates_total": int(sum(r.get("cross_partition_near_duplicates", 0) for r in per_fold)),
    }


def save_splits(
    path: Path,
    folds: Sequence[Mapping[str, np.ndarray]],
    rel_paths: Sequence[str],
    labels: np.ndarray,
    meta: Optional[Dict] = None,
) -> None:
    """Persist folds as indices into an image list of dataset-relative paths."""
    payload = {
        "meta": {**(meta or {}), "n_folds": len(folds), "n_images": len(rel_paths)},
        "images": [{"path": str(p), "label": int(y)} for p, y in zip(rel_paths, labels)],
        "folds": [
            {"fold": int(f.get("fold", k)), **{p: [int(i) for i in f[p]] for p in PARTITIONS}}
            for k, f in enumerate(folds)
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def load_fold(path: Path, fold: int, dataset_dir: Path) -> Dict[str, Tuple[List[Path], np.ndarray]]:
    """Return ``{partition: (absolute paths, labels)}`` for one saved fold."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    images = payload["images"]
    entry = next(f for f in payload["folds"] if f["fold"] == fold)
    out = {}
    for p in PARTITIONS:
        idx = entry[p]
        out[p] = (
            [Path(dataset_dir) / images[i]["path"] for i in idx],
            np.array([images[i]["label"] for i in idx], dtype=np.int64),
        )
    return out
