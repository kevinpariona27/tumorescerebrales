# Phase 0-1: reproducible pipeline and leak-free splits

Objective: clean the experimental codebase (Phase 0) and replace the image-level random split with deduplicated, group-aware, seeded cross-validation splits (Phase 1). Branch: current working tree (no commits: pre-existing uncommitted user changes in notebooks/src). Test runner: stdlib `unittest` via `.venv\Scripts\python.exe -m unittest` (pytest is not installed; no new dependency added).

## Specs
- S1 (Phase 0) "Borrar los scripts sueltos de la raíz y los duplicados de `evaluate.py`." Implemented least-destructively: root scratch scripts are moved to `archive/legacy_scripts/` (git-ignored), not deleted; duplicated function definitions removed from `src/evaluate.py`.
- S2 (Phase 0) "Pasar los parámetros a un config (YAML) y fijar todas las semillas con `cudnn.deterministic`."
- S3 (Phase 0) "Que un solo comando CLI genere todos los resultados; los notebooks solo los leen." Scope here: CLI entry points for splits and training read the YAML config; notebooks are not edited (they hold uncommitted user work).
- S4 (Phase 1) "Deduplicar con pHash usando una distancia de Hamming ≤ k."
- S5 (Phase 1) "Armar grupos por similitud como sustituto del paciente y usar `StratifiedGroupKFold` con 5 folds."
- S6 (Phase 1) "Documentar todo esto en el paper." Scope here: README section plus a machine-readable dedup/split audit report; LaTeX paper is not edited.
- S7 (bug fix carried with S3, flagged in the review) "Sensitivity" must be the Tumor-class recall, not macro recall.

## Tasks
- [x] T1 S1 inline - evaluate.py dedupe (3 copies -> 1 of mcnemar/wilson/pareto) + 8 root scripts moved to `archive/legacy_scripts/`.
- [x] T2 S2,S3,S7 inline - `configs/experiment.yaml`, `src/config.py`, `src/reproducibility.py`, `--config/--seed/--split/--fold` in `src/train_comparison.py`, `compute_binary_test_metrics` in `src/evaluate.py`.
- [x] T3 S4,S5 inline - `src/dedup.py`, `src/splits.py`, `src/build_splits.py`; `splits/` generated.
- [x] T4 S6 inline - README sections 2.1/2.2/3 + `splits/dedup_report.json`.
- [x] T5 all - 18 unittest tests (RED: ModuleNotFoundError before implementation; GREEN after); smoke runs in group and legacy mode; determinism check.

## Log
- L1 (2026-11-25) User: "Sí, Fase 0–1" (accepting the proposed Phase 0 and Phase 1 of the Q1 plan).
- L2 Evidence: dataset has 4,618 files, 3 exact MD5 duplicates, 28/693 test images with identical dHash in train under the old split. `CT image source.txt` lists 6 aggregated public sources and no patient IDs, so similarity groups are a proxy, not true patient grouping. File format correlates with label (Tumor: 2157 jpg / 161 png; Healthy: 1716 jpg / 584 png) - shortcut risk to address in Phase 5.
- L3 Route: all tasks inline (one understood change set, no Writer trigger). No commits because the tree carries pre-existing uncommitted user edits. Engram mirror: pending (not attempted).
- L4 Threshold sweep (pHash Hamming 0-16): largest group 5 (d<=0), 171 (d<=4), 487 (d<=6), 2338 (d<=8), 4613 (d<=16). Distances are always even (every hash has 32 set bits). Visual inspection of random pairs: d<=4 same study, d=6 mixed, d>=8 unrelated. Chosen k=4; d<=6 residual reported only.
- L5 Results k=4: 3 exact duplicates excluded, 4615 kept, 3630 groups, 16 label-conflicting groups. 3 seeds x 5 folds: 0 leaked groups, 0 cross-partition pairs at d<=4; residual held-out images with a train neighbor at d<=6: 1964 / 1897 / 1896 (of 7250 held-out per seed). Old image-level split: 16/693 test with d=0 train neighbor, 164/693 at d<=4, 272/693 at d<=6.
- L6 Verification: unittest 18/18 OK; `train_comparison.py --fold 0` and `--split legacy` smoke runs (mobilenetv4, 1 epoch, 16/class) complete; two identical-seed runs give identical history and test probabilities.
- L7 Finding for Phase 5: some Tumor images carry burned-in DICOM text overlays (scanner/patient metadata) that Healthy images lack - shortcut-learning and privacy risk.
- L8 Risk: none of items 1-5. Behavior change requested: `sensitivity` now Tumor recall; default split is now group CV (old behavior via `--split legacy`).
