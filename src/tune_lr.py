"""Learning-rate selection per model x treatment on validation data only.

Usage:
    .venv\\Scripts\\python.exe -m src.tune_lr --config configs/experiment.yaml

For every model x treatment and every LR in ``tuning.lr_grid`` the model is
trained on the training partition of ``tuning.fold`` (split seed
``tuning.seed``) and scored on that fold's validation partition; the test
partition is never touched. The LR with the highest validation macro-F1 wins
(ties: lower validation loss). Results go to ``tuning.output_file`` and are
read by ``src.run_grid``. Finished trials are cached, so the script resumes.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path


def lr_grid_for(tune_cfg: Dict, treatment: str) -> List[float]:
    """LR grid for a treatment: ``lr_grid_by_treatment[treatment]`` or the default ``lr_grid``."""
    return [float(lr) for lr in tune_cfg.get("lr_grid_by_treatment", {}).get(treatment, tune_cfg["lr_grid"])]


def select_best_lr(trials: List[Dict]) -> float:
    """Highest validation macro-F1, ties broken by lower validation loss."""
    best = max(trials, key=lambda t: (round(t["val_f1"], 6), -t["val_loss"]))
    return float(best["lr"])


def main() -> None:
    # Heavy imports are local so unit tests of select_best_lr stay fast.
    from src.train_comparison import _build_loaders, _limit_per_class, train_and_evaluate_model
    from src.reproducibility import set_seed
    from src.splits import load_fold, splits_file_for_seed
    from src.dataset import CLASS_NAMES

    parser = argparse.ArgumentParser(description="Select LR per model x treatment on validation")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--treatments", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override tuning.epochs (smoke tests)")
    parser.add_argument("--max_samples", type=int, default=None, help="Per-class cap per partition (smoke tests)")
    parser.add_argument("--output_file", type=str, default=None, help="Override tuning.output_file")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides={"tuning.epochs": args.epochs, "tuning.output_file": args.output_file})
    tr_cfg, tune = cfg["training"], cfg["tuning"]
    models = args.models or tr_cfg["models"] + tr_cfg.get("baselines", [])
    treatments = args.treatments or tr_cfg["treatments"]
    seed, fold_id = int(tune["seed"]), int(tune["fold"])

    out_path = resolve_path(tune["output_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {"trials": {}, "selected": {}}

    fold = load_fold(splits_file_for_seed(resolve_path(cfg["splits"]["output_dir"]), seed), fold_id,
                     Path(cfg["data"]["dataset_dir"]))
    partitions = {p: _limit_per_class(*fold[p], args.max_samples) for p in ("train", "val")}
    loaders = _build_loaders(partitions, cfg["data"]["img_size"], tr_cfg["batch_size"], tr_cfg["num_workers"], seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for model_key in models:
        for treatment in treatments:
            key = f"{model_key}/{treatment}"
            trials = state["trials"].setdefault(key, [])
            done = {t["lr"] for t in trials}
            for lr in lr_grid_for(tune, treatment):
                if float(lr) in done:
                    continue
                set_seed(seed, deterministic=tr_cfg.get("deterministic", True))
                # The validation loader is passed as "test": scores are validation scores.
                res = train_and_evaluate_model(
                    model_key=model_key, train_loader=loaders["train"], val_loader=loaders["val"],
                    test_loader=loaders["val"], num_classes=len(CLASS_NAMES), epochs=int(tune["epochs"]),
                    lr=float(lr), patience=tr_cfg["patience"], treatment=treatment,
                    weight_decay=tr_cfg["weight_decay"], device=device, verbose=False,
                )
                trials.append({"lr": float(lr), "val_f1": res["f1_score"], "val_loss": res["test_loss"],
                               "epochs_trained": res["epochs_trained"]})
                print(f"{key:<28} lr={float(lr):.0e}  val F1={res['f1_score']:.4f}  val loss={res['test_loss']:.4f}",
                      flush=True)
                out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            state["selected"][key] = select_best_lr(trials)
            out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"  -> selected {key}: {state['selected'][key]:.0e}", flush=True)


if __name__ == "__main__":
    main()
