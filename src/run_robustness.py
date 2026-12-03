"""Reviewer robustness experiments (odd/tasks/reviewer-robustness.md).

Usage:
    python -m src.run_robustness loeo        # S3: train on 640x640 JPG only, test on other exports
    python -m src.run_robustness neighbors   # S1: label-conflicting groups + near-duplicate strata
    python -m src.run_robustness harmonize   # S4: write intensity-harmonized external slices
    python -m src.run_robustness lr_overlap  # H1 without the images that tuned the learning rate
    python -m src.run_robustness report      # consolidated markdown report

The background-only model (S2) uses the regular grid:
    python -m src.run_grid --mask_mode background --seeds 42 --treatments t3_full \
        --output_dir results/robustness/background_only
"""

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.clinical import _rel, load_prob_runs, metadata_subgroup, read_metadata
from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.robustness import (closest_cross_label_pairs, f1_excluding, image_key, group_metrics, label_conflicting_groups, leave_one_export_out, match_to_reference,
                            min_hamming_to, reference_quantiles, stratum_metrics)

TRAIN_EXPORT = "640x640 jpg"
NEAR_THRESHOLD = 6


def kaggle_table(cfg: Dict) -> pd.DataFrame:
    """Kept Kaggle images with label, similarity group, pHash and export id (order of groups.csv)."""
    data_dir = Path(cfg["data"]["dataset_dir"])
    groups = pd.read_csv(resolve_path(cfg["splits"]["output_dir"]) / "groups.csv")
    meta = read_metadata(data_dir, list(groups.path), resolve_path("results/clinical/metadata.csv"))
    groups["export"] = [metadata_subgroup(m) for m in meta.to_dict("records")]
    groups["phash"] = [np.uint64(int(h, 16)) for h in groups.phash_hex]
    return groups


# ---------------------------------------------------------------- S3 leave-one-export-out

def run_loeo(cfg: Dict, seeds: List[int], models: List[str], out_root: Path) -> None:
    import torch
    from src.train_comparison import run_experiment

    table = kaggle_table(cfg)
    kept = table[~table.excluded.astype(bool)].reset_index(drop=True)
    data_dir = Path(cfg["data"]["dataset_dir"])
    lr_map = json.loads(resolve_path(cfg["tuning"]["output_file"]).read_text(encoding="utf-8"))["selected"]
    run_cfg = copy.deepcopy(cfg)
    run_cfg["training"]["treatment"] = "t3_full"
    run_cfg["data"]["mask_mode"] = "head"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for seed in seeds:
        split = leave_one_export_out(kept.export.to_numpy(), kept.group.to_numpy(), kept.label.to_numpy(),
                                     TRAIN_EXPORT, val_fraction=float(cfg["splits"]["val_fraction"]), seed=seed)
        partitions = {p: ([data_dir / x for x in kept.path[idx]], kept.label.to_numpy()[idx].astype(np.int64))
                      for p, idx in split.items()}
        out_dir = out_root / f"seed{seed}" / "t3_full" / "fold0"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "split.json").write_text(json.dumps(
            {p: kept.path[idx].tolist() for p, idx in split.items()}, indent=0), encoding="utf-8")
        print(f"\n# LOEO seed {seed}: train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")
        run_experiment(partitions, run_cfg, seed, out_dir, device, fold=0, models=models, lr_map=lr_map,
                       save_checkpoints=False, make_plots=False)


# ---------------------------------------------------------------- S1 neighbors and label conflicts

def pair_sheet(pairs: pd.DataFrame, data_dir: Path, out_path: Path, thumb: int = 160, per_row: int = 4) -> None:
    """Closest healthy/tumor pair of each conflicting group, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n_rows = int(np.ceil(len(pairs) / per_row))
    fig, axes = plt.subplots(n_rows, 2 * per_row, figsize=(2.0 * 2 * per_row, 2.3 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, row in enumerate(pairs.itertuples()):
        r, c = divmod(k, per_row)
        for side, (path, tag) in enumerate(((row.path_healthy, "S"), (row.path_tumor, "T"))):
            ax = axes[r, 2 * c + side]
            with Image.open(data_dir / path) as im:
                ax.imshow(im.convert("L").resize((thumb, thumb)), cmap="gray")
            ax.set_title(f"g{row.group} d={row.distance} {tag}\n{Path(path).name[:22]}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_neighbors(cfg: Dict, out_dir: Path, threshold: int = NEAR_THRESHOLD) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = kaggle_table(cfg)
    data_dir = Path(cfg["data"]["dataset_dir"])
    conflicts = label_conflicting_groups(table)
    conflicts[["group", "label", "path", "export", "phash_hex"]].to_csv(out_dir / "label_conflicts.csv", index=False)
    if len(conflicts):
        pairs = closest_cross_label_pairs(conflicts)
        pairs.to_csv(out_dir / "label_conflict_pairs.csv", index=False)
        pair_sheet(pairs, data_dir, out_dir / "label_conflict_pairs.png")
    hash_of = dict(zip(table.path, table.phash))
    splits_dir = resolve_path(cfg["splits"]["output_dir"])

    rows = []
    for condition, results_dir in (("original", "results/group_cv"), ("masked", "results/masked/group_cv")):
        runs = load_prob_runs(resolve_path(results_dir))
        runs = runs[runs.treatment == "t3_full"]
        train_hashes = {}
        for r in runs.itertuples():
            key = (r.seed, r.fold)
            if key not in train_hashes:
                payload = json.loads((splits_dir / f"folds_seed{r.seed}.json").read_text(encoding="utf-8"))
                entry = next(f for f in payload["folds"] if f["fold"] == r.fold)
                train_hashes[key] = np.array([hash_of[payload["images"][i]["path"]] for i in entry["train"]],
                                             dtype=np.uint64)
            d = min_hamming_to(np.array([hash_of[k] for k in r.keys], dtype=np.uint64), train_hashes[key])
            strata = stratum_metrics(r.y, r.p, d <= threshold)
            for name, m in strata.items():
                rows.append({"condition": condition, "model_key": r.model_key, "seed": r.seed, "fold": r.fold,
                             "stratum": name, **m})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_dir / "neighbor_strata_per_run.csv", index=False)
    summary = (per_run.groupby(["condition", "model_key", "stratum"])
               .agg(n_mean=("n", "mean"), tumor_share=("n_tumor", "sum"), n_total=("n", "sum"),
                    f1_mean=("f1_macro", "mean"), f1_sd=("f1_macro", "std"),
                    auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"))
               .reset_index())
    summary["tumor_share"] = summary.tumor_share / summary.n_total
    summary.drop(columns="n_total").to_csv(out_dir / "neighbor_strata_summary.csv", index=False)
    wide = summary.pivot_table(index=["condition", "model_key"], columns="stratum",
                               values=["n_mean", "tumor_share", "f1_mean", "auroc_mean"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide["f1_diff_far_minus_near"] = wide.f1_mean_far - wide.f1_mean_near
    wide.round(4).to_csv(out_dir / "neighbor_strata_wide.csv")
    print(f"Label-conflicting groups: {conflicts.group.nunique()} ({len(conflicts)} images)")
    print(wide.round(3).to_string())


# ---------------------------------------------------------------- S4 harmonization

PREPARED = Path("D:/datasets/external/prepared")
HARMONIZED = Path("D:/datasets/external/harmonized")


def kaggle_head_quantiles(cfg: Dict, per_image: int = 2000, seed: int = 0) -> np.ndarray:
    """Quantiles of head-pixel grey levels pooled over all kept Kaggle images (224 px, as the model sees them).

    Labels are not used, and nothing external enters the reference.
    """
    from PIL import Image
    from src.masking import head_mask

    table = kaggle_table(cfg)
    kept = table[~table.excluded.astype(bool)]
    data_dir = Path(cfg["data"]["dataset_dir"])
    size = int(cfg["data"]["img_size"])
    rng = np.random.default_rng(seed)
    pooled = []
    for rel in kept.path:
        with Image.open(data_dir / rel) as im:
            gray = np.asarray(im.convert("RGB").resize((size, size)).convert("L"))
        vals = gray[head_mask(gray)]
        pooled.append(rng.choice(vals, size=min(per_image, vals.size), replace=False))
    return reference_quantiles(np.concatenate(pooled))


def run_harmonize(cfg: Dict, out_dir: Path) -> None:
    from PIL import Image
    from src.masking import head_mask

    out_dir.mkdir(parents=True, exist_ok=True)
    q_file = out_dir / "kaggle_head_quantiles.npy"
    if q_file.is_file():
        ref_q = np.load(q_file)
    else:
        ref_q = kaggle_head_quantiles(cfg)
        np.save(q_file, ref_q)
    stats = []
    for source in ("sysu", "cq500"):
        manifest = pd.read_csv(PREPARED / f"manifest_{source}.csv")
        new_paths = []
        for path in manifest.path:
            src = Path(path)
            dst = HARMONIZED / src.relative_to(PREPARED)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as im:
                gray = np.asarray(im.convert("L"))
            mask = head_mask(gray)
            matched = match_to_reference(gray, mask, ref_q)
            Image.fromarray(np.stack([matched] * 3, axis=-1)).save(dst)
            stats.append({"source": source, "mean_before": float(gray[mask].mean()),
                          "mean_after": float(matched[mask].mean())})
            new_paths.append(str(dst))
        manifest.assign(path=new_paths).to_csv(HARMONIZED / f"manifest_{source}.csv", index=False)
    summary = pd.DataFrame(stats).groupby("source").mean()
    summary.loc["kaggle_reference_median"] = [np.nan, float(np.median(ref_q))]
    summary.to_csv(out_dir / "harmonization_intensity.csv")
    print(summary.round(1).to_string())
    print(f"Manifests written to {HARMONIZED}")


# ---------------------------------------------------------------- report

METADATA_BALANCED_ACCURACY = 0.643  # src.clinical metadata classifier (paper, section 4.2)


def _per_run_by_export(runs: pd.DataFrame, export_of: Dict[str, str]) -> pd.DataFrame:
    frames = []
    for r in runs.itertuples():
        keys = np.array([export_of[k] for k in r.keys])
        frames.append(group_metrics(r.y, r.p, keys).assign(model_key=r.model_key, seed=r.seed, fold=r.fold))
    return pd.concat(frames, ignore_index=True).rename(columns={"key": "export"})


def _md(df: pd.DataFrame) -> str:
    df = df.reset_index()
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def run_report(cfg: Dict, out_root: Path) -> None:
    table = kaggle_table(cfg)
    export_of = dict(zip(table.path, table.export))
    agg = dict(f1=("f1_macro", "mean"), f1_sd=("f1_macro", "std"), auroc=("auroc", "mean"),
               auroc_sd=("auroc", "std"), sens=("sensitivity", "mean"), spec=("specificity", "mean"),
               n=("n", "mean"), runs=("n", "size"))
    lines = ["# Reviewer robustness experiments", "",
             "Spec: odd/tasks/reviewer-robustness.md. All Kaggle numbers are slice-level, threshold 0.5.", ""]

    nb = out_root / "neighbors"
    if (nb / "neighbor_strata_wide.csv").is_file():
        pairs = pd.read_csv(nb / "label_conflict_pairs.csv")
        lines += ["## S1 Near-duplicate strata and label conflicts", "",
                  f"Label-conflicting pHash groups (d<=4): {len(pairs)}; closest cross-label distance per group: "
                  f"{pairs.distance.value_counts().sort_index().to_dict()}.", "",
                  "Test images with a training neighbour at d<=6 (`near`) vs without (`far`), mean over 15 runs:", "",
                  _md(pd.read_csv(nb / "neighbor_strata_wide.csv").set_index(["condition", "model_key"])), ""]

    bg = out_root / "background_only" / "group_cv"
    if bg.is_dir():
        runs = load_prob_runs(bg)
        rows = [{"model_key": r.model_key, "fold": r.fold, **group_metrics(r.y, r.p, np.zeros(len(r.y))).iloc[0]}
                for r in runs.itertuples()]
        res = pd.DataFrame(rows)
        res["balanced_accuracy"] = (res.sensitivity + res.specificity) / 2
        summary = res.groupby("model_key").agg(**agg, bal_acc=("balanced_accuracy", "mean"))
        summary.to_csv(out_root / "background_summary.csv")
        lines += ["## S2 Background-only model (head removed; T3, seed 42, 5 folds)", "",
                  f"Reference: metadata classifier balanced accuracy {METADATA_BALANCED_ACCURACY}; chance 0.5.", "",
                  _md(summary), ""]

    lo = out_root / "loeo"
    if lo.is_dir():
        loeo = _per_run_by_export(load_prob_runs(lo), export_of)
        base_runs = load_prob_runs(resolve_path("results/masked/group_cv"))
        base = _per_run_by_export(base_runs[base_runs.treatment == "t3_full"], export_of)
        both = pd.concat([loeo.assign(setting="loeo (train 640x640 jpg)"),
                          base[base.export != TRAIN_EXPORT].assign(setting="grouped CV (all exports)")])
        summary = both.groupby(["export", "setting", "model_key"]).agg(**agg)
        summary.to_csv(out_root / "loeo_summary.csv")
        lines += ["## S3 Leave-one-export-out (masked T3)", "",
                  "LOEO: trained on the 640x640 JPG export only, tested on the other exports with every "
                  "near-duplicate group of the training export removed (3 seeds). Grouped CV: same exports "
                  "inside the main masked grid (15 runs).", "", _md(summary), ""]

    hz = out_root / "external_harmonized" / "summary.csv"
    if hz.is_file():
        lines += ["## S4 External validation after intensity harmonization", "",
                  "CDF matching of head pixels to the pooled Kaggle distribution; same checkpoints and protocol.",
                  "", _md(pd.read_csv(hz).set_index("model_key")), ""]

    pc = out_root / "probe_controls" / "external_probe.csv"
    if pc.is_file():
        probe = pd.read_csv(pc)
        lines += ["## S5 External linear-probe controls", "",
                  "`histogram`: 32-bin head histogram; `random`: randomly initialized encoder (seed 0).", "",
                  _md(probe[probe.cohort == "sysu"].set_index(["encoder", "model_key"])
                      [["auc_pooled", "ci_low", "ci_high", "auc_repeat_mean"]]), ""]

    (out_root / "robustness_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def run_lr_overlap(cfg: Dict, seeds: List[int], out_dir: Path, results_dir: str = "results/masked/group_cv",
                   treatment: str = "t3_full") -> None:
    """Repeat the H1 corrected t-tests leaving out of every test set the images used to pick the learning rate
    (validation of the tuning fold) and, stricter, its training images too."""
    from src.splits import load_fold, splits_file_for_seed
    from src.stats import corrected_resampled_ttest, holm, load_runs, split_sizes

    out_dir.mkdir(parents=True, exist_ok=True)
    tune = cfg["tuning"]
    fold = load_fold(splits_file_for_seed(resolve_path(cfg["splits"]["output_dir"]), int(tune["seed"])),
                     int(tune["fold"]), Path(cfg["data"]["dataset_dir"]))
    val = {image_key(p) for p in fold["val"][0]}
    exclusions = {"none": set(), "tuning_val": val, "tuning_train_val": val | {image_key(p) for p in fold["train"][0]}}
    runs = load_runs(resolve_path(results_dir))
    runs = runs[(runs.treatment == treatment) & runs.seed.isin(seeds)]
    n_train, n_test = split_sizes(cfg, seeds)
    rows, tests = [], []
    for name, excl in exclusions.items():
        for r in runs.itertuples():
            rows.append({"exclusion": name, "model_key": r.model_key, "seed": r.seed, "fold": r.fold,
                         **f1_excluding(r.y_true, r.y_pred, r.paths, excl)})
        per = pd.DataFrame([x for x in rows if x["exclusion"] == name]).set_index(["model_key", "seed", "fold"]).f1
        pair_tests = []
        for other in ("repvit", "shvit"):
            d = (per[other] - per["mobilenetv4"]).dropna()
            pair_tests.append({"exclusion": name, "contrast": f"{other} - mobilenetv4", "n_blocks": len(d),
                               **corrected_resampled_ttest(d.to_numpy(), n_train, n_test)})
        for t, p_holm in zip(pair_tests, holm([t["p"] for t in pair_tests])):
            t["p_holm"] = float(p_holm)
        tests.extend(pair_tests)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_dir / "per_run_f1.csv", index=False)
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / "h1_tests.csv", index=False)
    means = per_run.groupby(["exclusion", "model_key"]).agg(f1=("f1", "mean"), n_test=("n", "mean")).reset_index()
    report = ["# H1 without the learning-rate tuning images", "",
              f"Tuning fold: seed {tune['seed']}, fold {tune['fold']}; {len(val)} validation images. "
              "`tuning_train_val` also drops its training images.", "",
              "## Corrected t-test (Nadeau-Bengio), Holm over the two contrasts", "",
              _md(tests[["exclusion", "contrast", "n_blocks", "mean_diff", "ci_low", "ci_high", "p", "p_holm"]]), "",
              "## Mean macro F1 and test images per run", "", _md(means), ""]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["loeo", "neighbors", "harmonize", "lr_overlap", "report"])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--output_dir", default="results/robustness")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or [int(s) for s in cfg["splits"]["seeds"]]
    models = args.models or cfg["training"]["models"] + cfg["training"].get("baselines", [])
    out_root = resolve_path(args.output_dir)
    if args.command == "loeo":
        run_loeo(cfg, seeds, models, out_root / "loeo")
    elif args.command == "neighbors":
        run_neighbors(cfg, out_root / "neighbors")
    elif args.command == "harmonize":
        run_harmonize(cfg, out_root / "harmonized")
    elif args.command == "lr_overlap":
        run_lr_overlap(cfg, seeds, out_root / "lr_overlap")
    elif args.command == "report":
        run_report(cfg, out_root)


if __name__ == "__main__":
    main()
