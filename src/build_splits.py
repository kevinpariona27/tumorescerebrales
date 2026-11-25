"""Build deduplicated, group-aware cross-validation splits for every seed.

Usage:
    .venv\\Scripts\\python.exe -m src.build_splits --config configs/experiment.yaml

Outputs (in ``splits.output_dir``):
    groups.csv           per-image MD5, pHash, similarity group and exclusion flags
    folds_seed{S}.json   5-fold group CV (train/val/test indices) per seed
    dedup_report.json    threshold sweep, exclusions and leakage audit per seed
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.dataset import load_dataset_filelist
from src.dedup import (
    file_md5,
    find_exact_duplicates,
    group_by_similarity,
    hamming_matrix,
    perceptual_hash,
    summarize_groups,
    threshold_sweep,
)
from src.splits import audit_folds, make_group_folds, save_splits, splits_file_for_seed

SWEEP_THRESHOLDS = list(range(0, 17))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free group CV splits")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--data_dir", type=str, default=None, help="Override data.dataset_dir")
    parser.add_argument("--threshold", type=int, default=None, help="Override dedup.phash_hamming_threshold")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides={
        "data.dataset_dir": args.data_dir,
        "dedup.phash_hamming_threshold": args.threshold,
    })
    data_dir = Path(cfg["data"]["dataset_dir"])
    threshold = int(cfg["dedup"]["phash_hamming_threshold"])
    audit_threshold = int(cfg["dedup"].get("audit_hamming_threshold", threshold))
    out_dir = resolve_path(cfg["splits"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    paths, labels = load_dataset_filelist(data_dir)
    rel_paths = [p.relative_to(data_dir).as_posix() for p in paths]
    print(f"Hashing {len(paths)} images from {data_dir} ...", flush=True)
    md5s, hashes = [], []
    for i, p in enumerate(paths):
        md5s.append(file_md5(p))
        hashes.append(perceptual_hash(p))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(paths)} ({time.time() - t0:.1f}s)", flush=True)
    hashes = np.array(hashes, dtype=np.uint64)

    # 1) Exact duplicates: keep the first copy; drop every copy of an MD5 whose labels disagree.
    exact_dup = find_exact_duplicates(md5s)
    label_by_md5 = {}
    for digest, y in zip(md5s, labels):
        label_by_md5.setdefault(digest, set()).add(int(y))
    conflicting_md5 = np.array([len(label_by_md5[d]) > 1 for d in md5s])
    excluded = conflicting_md5 | (exact_dup if cfg["dedup"].get("drop_exact_duplicates", True) else False)
    keep = np.flatnonzero(~excluded)
    print(f"Exact duplicates: {int(exact_dup.sum())} | label-conflicting MD5 copies: {int(conflicting_md5.sum())} "
          f"| excluded: {int(excluded.sum())}", flush=True)

    # 2) Threshold sweep on all images (evidence for the threshold choice).
    dist_all = hamming_matrix(hashes)
    sweep = threshold_sweep(hashes, md5s, labels, SWEEP_THRESHOLDS, dist=dist_all)
    print("\nthreshold | imgs_with_neighbor | groups | largest | label_conflicts")
    for row in sweep:
        print(f"{row['threshold']:>9} | {row['images_with_neighbor']:>18} | {row['n_groups']:>6} | "
              f"{row['largest_group']:>7} | {row['label_conflicting_groups']:>15}")

    # 3) Similarity groups on the kept images.
    kept_hashes = hashes[keep]
    kept_md5 = [md5s[i] for i in keep]
    kept_labels = labels[keep]
    kept_dist = dist_all[np.ix_(keep, keep)]
    groups = group_by_similarity(kept_hashes, kept_md5, threshold, dist=kept_dist)
    group_stats = summarize_groups(groups, kept_labels)
    print(f"\nChosen threshold {threshold}: {group_stats}", flush=True)

    group_of = np.full(len(paths), -1, dtype=np.int64)
    group_of[keep] = groups
    with open(out_dir / "groups.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "label", "md5", "phash_hex", "group", "is_exact_duplicate", "excluded"])
        for i, rel in enumerate(rel_paths):
            writer.writerow([rel, int(labels[i]), md5s[i], f"{int(hashes[i]):016x}", int(group_of[i]),
                             int(exact_dup[i]), int(excluded[i])])

    fingerprint = hashlib.sha256("".join(sorted(md5s)).encode()).hexdigest()
    kept_rel = [rel_paths[i] for i in keep]
    audits = {}
    for seed in cfg["splits"]["seeds"]:
        folds = make_group_folds(kept_labels, groups, cfg["splits"]["n_folds"], cfg["splits"]["val_fraction"], int(seed))
        audit = audit_folds(folds, groups, hashes=kept_hashes, threshold=threshold)
        if audit["leaked_groups_total"] or audit["cross_partition_near_duplicates_total"]:
            raise SystemExit(f"Leakage detected for seed {seed}: {audit}")
        residual = audit_folds(folds, groups, hashes=kept_hashes, threshold=audit_threshold)
        audit["residual_near_duplicates_at_audit_threshold"] = residual["cross_partition_near_duplicates_total"]
        for f in folds:
            row = next(r for r in audit["folds"] if r["fold"] == f["fold"])
            row["test_tumor_ratio"] = round(float(kept_labels[f["test"]].mean()), 4)
        save_splits(splits_file_for_seed(out_dir, int(seed)), folds, kept_rel, kept_labels, meta={
            "seed": int(seed),
            "phash_hamming_threshold": threshold,
            "val_fraction_of_dev": cfg["splits"]["val_fraction"],
            "dataset_fingerprint_sha256": fingerprint,
        })
        audits[str(seed)] = audit
        sizes = [(r["n_train"], r["n_val"], r["n_test"]) for r in audit["folds"]]
        print(f"seed {seed}: (train, val, test) per fold = {sizes} | leaks = 0 | residual held-out images "
              f"with a train neighbor at d<={audit_threshold}: {audit['residual_near_duplicates_at_audit_threshold']}",
              flush=True)

    report = {
        "dataset_dir": str(data_dir),
        "dataset_fingerprint_sha256": fingerprint,
        "n_images": len(paths),
        "n_exact_duplicates": int(exact_dup.sum()),
        "n_label_conflicting_md5_copies": int(conflicting_md5.sum()),
        "n_excluded": int(excluded.sum()),
        "n_kept": int(len(keep)),
        "phash_hamming_threshold": threshold,
        "audit_hamming_threshold": audit_threshold,
        "groups_at_threshold": group_stats,
        "threshold_sweep": sweep,
        "audit_per_seed": audits,
    }
    with open(out_dir / "dedup_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nWrote groups.csv, folds_seed*.json and dedup_report.json to {out_dir} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
