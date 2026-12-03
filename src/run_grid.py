"""Run the full resumable grid: seeds x treatments x folds x models.

Usage:
    .venv\\Scripts\\python.exe -m src.tune_lr     # once, writes results/lr_selection.json
    .venv\\Scripts\\python.exe -m src.run_grid    # resumable; rerun to continue
    .venv\\Scripts\\python.exe -m src.aggregate   # tables in results/group_cv

Each run is saved as results/group_cv/seed{S}/{treatment}/fold{k}/{model}.json
and skipped when it already exists, so the grid can be stopped at any time.
"""

import argparse
import copy
import json
from pathlib import Path

import torch

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.masking import MASK_MODES
from src.splits import load_fold, splits_file_for_seed
from src.train_comparison import _limit_per_class, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable models x treatments x folds x seeds grid")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--treatments", nargs="+", default=None)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Default: training.models + training.baselines")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs (smoke tests)")
    parser.add_argument("--max_samples", type=int, default=None, help="Per-class cap per partition (smoke tests)")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output_dir")
    parser.add_argument("--mask_background", action="store_true",
                        help="Black out everything outside the head (removes burned-in text shortcuts)")
    parser.add_argument("--mask_mode", choices=MASK_MODES, default=None,
                        help="none | head (same as --mask_background) | background (keep only the outside: "
                             "shortcut probe)")
    parser.add_argument("--allow_default_lr", action="store_true",
                        help="Use training.lr when results/lr_selection.json is missing")
    parser.add_argument("--save_checkpoints", action="store_true",
                        help="Keep best_<model>.pt per run (needed for external validation)")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides={"training.epochs": args.epochs, "output_dir": args.output_dir,
                                                "data.mask_background": True if args.mask_background else None,
                                                "data.mask_mode": args.mask_mode})
    tr_cfg = cfg["training"]
    seeds = args.seeds or [int(s) for s in cfg["splits"]["seeds"]]
    treatments = args.treatments or tr_cfg["treatments"]
    models = args.models or tr_cfg["models"] + tr_cfg.get("baselines", [])
    splits_dir = resolve_path(cfg["splits"]["output_dir"])
    out_root = resolve_path(cfg["output_dir"]) / "group_cv"
    data_dir = Path(cfg["data"]["dataset_dir"])

    lr_file = resolve_path(cfg["tuning"]["output_file"])
    if lr_file.is_file():
        lr_map = json.loads(lr_file.read_text(encoding="utf-8"))["selected"]
        missing = [f"{m}/{t}" for m in models for t in treatments if f"{m}/{t}" not in lr_map]
        if missing and not args.allow_default_lr:
            raise SystemExit(f"No tuned LR for {missing}. Run src.tune_lr or pass --allow_default_lr.")
    elif args.allow_default_lr:
        lr_map = {}
        print(f"WARNING: {lr_file} not found; every run uses training.lr={tr_cfg['lr']}")
    else:
        raise SystemExit(f"{lr_file} not found. Run: python -m src.tune_lr (or pass --allow_default_lr)")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    total = 0
    for seed in seeds:
        splits_path = splits_file_for_seed(splits_dir, seed)
        n_folds = int(json.loads(splits_path.read_text(encoding="utf-8"))["meta"]["n_folds"])
        folds = args.folds if args.folds is not None else list(range(n_folds))
        total += len(folds) * len(treatments) * len(models)
    print(f"Grid: seeds={seeds} treatments={treatments} models={models} -> {total} runs on {device}")

    for seed in seeds:
        splits_path = splits_file_for_seed(splits_dir, seed)
        n_folds = int(json.loads(splits_path.read_text(encoding="utf-8"))["meta"]["n_folds"])
        for treatment in treatments:
            run_cfg = copy.deepcopy(cfg)
            run_cfg["training"]["treatment"] = treatment
            for k in (args.folds if args.folds is not None else range(n_folds)):
                print(f"\n{'#' * 70}\n# seed {seed} | {treatment} | fold {k + 1}/{n_folds}\n{'#' * 70}", flush=True)
                fold = load_fold(splits_path, k, data_dir)
                partitions = {p: _limit_per_class(*fold[p], args.max_samples) for p in ("train", "val", "test")}
                run_experiment(partitions, run_cfg, seed, out_root / f"seed{seed}" / treatment / f"fold{k}",
                               device, fold=k, models=models, lr_map=lr_map,
                               save_checkpoints=args.save_checkpoints, make_plots=False)
    print("\nGrid finished. Aggregate with: python -m src.aggregate")


if __name__ == "__main__":
    main()
