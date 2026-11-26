# Phase 2: full experiment grid on leak-free splits

Objective: correct treatments, add baselines, select learning rates fairly and run models x treatments x folds x seeds on the Phase 1 group CV splits, resumable. Branch: `feat/phase0-1-leakfree-splits` (continues). Test runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs
- S1 "Diseño: 3 modelos × 3 tratamientos × 5 folds × 3 semillas."
- S2 "T2 por bloques reales y BatchNorm en modo `eval` para T1."
- S3 "Ajustar el learning rate de cada combinación sobre validación, para que la comparación sea justa."
- S4 "Baselines: MobileNetV3, ResNet18 o EfficientNet-B0, y la réplica de Ghasemi (ya tenés `train_hybrid.py`)."
- S5 (from Phase 2 scope) Long runs must be resumable: one result file per run, completed runs skipped.
- S6 Results aggregated into one table (per run and mean ± std per model x treatment). Statistical tests are Phase 4.

Assumptions: T2 = last 25% of backbone layer groups (timm fine-grained groups; stage/block regex fallback for RepViT) plus head; T1 = linear probe (only `get_classifier()` params). LR is tuned once per model x treatment on seed 42 / fold 0 validation (test never used), grid {1e-4, 3e-4, 1e-3}, selected by validation macro-F1 (tie: lower validation loss). Baselines: MobileNetV3-Large and ResNet18 in the default grid (ResNet18 matches Almadhor et al.); EfficientNet-B0 available but off by default.

## Tasks
- [x] T1 S2 inline - `src/treatments.py` (layer groups, apply_treatment, frozen-norm eval) wired into `train_comparison.py`. Groups: MNv4 19, RepViT 24 (fallback), SHViT 13, MNv3 18, ResNet18 9.
- [x] T2 S4,S5 inline - catalog baselines (resnet18, efficientnet_b0), per-run JSON + skip existing, optional checkpoints.
- [x] T3 S3 inline - `src/tune_lr.py` -> `results/lr_selection.json`; resumes per trial (smoke verified).
- [x] T4 S1,S5,S6 inline - `src/run_grid.py`, `src/aggregate.py`; smoke: 15 runs, rerun skips 15, aggregation OK.
- [x] T5 S4 inline - hybrid baseline on group folds (`train_hybrid.py --splits_seed`); smoke seed 42 fold 0 (3 epochs) in 53 s.
- [x] T6 all - 32 unittest tests OK; smoke grid; in-RAM resized-image cache; forecast measured.
- [x] T7 S1 - tuning + full grid + T1 probe + hybrid for seeds 42/1337/2024; aggregated 2026-11-26 04:46 (15 runs per model x treatment).

## Log
- L1 (2026-11-25) User: "sigamos con la Fase 2".
- L2 Evidence: timm fine groups - MobileNetV4 19, SHViT 13, MobileNetV3 18, ResNet18 10, EfficientNet-B0 18, RepViT only 2 (needs fallback). Feature cache `notebooks/results/ct_features_cache.npz` stores `paths`, so hybrid folds can be mapped by path.
- L3 Route: inline (no Writer trigger). Engram mirror pending.
- L4 Bug caught by smoke run: a literal newline inside an f-string in `run_experiment` (SyntaxError) was invisible to tests that never import `train_comparison`; added a test compiling every `src/*.py`.
- L5 Timing (fold 0 train+val, RTX 4050 Laptop, deterministic): without cache T1 ~52 s/epoch vs T3 ~60 s/epoch, i.e. disk decode bound. With the resized-image RAM cache (bit-identical samples, tested): MNv4 T1 20.8 / T3 21.5 s, RepViT T1 20.0 / T3 32.6 s per epoch (first epoch fills the cache, ~56 s).
- L7 (2026-11-25) T1 LR edge: first tuning pass picked 1e-3 (grid max) for all 5 models; extending to {3e-3, 1e-2} moved 3/5 to the new edge 1e-2 and almost every trial still used all 20 epochs -> SGD probe not converged. User: "Sí, cambiá T1 a regresión logística". T1 is now `src/linear_probe.py` (frozen pooled features, StandardScaler + L2 logistic regression, C on validation). CNN grid runs only T2/T3. One old-protocol T1 run (mobilenetv4 fold 0) was deleted.
- L8 Seed 42 T1 probe: 25/25 converged, 1/25 C at grid edge (resnet18 fold 2, C=100). Test F1 range 0.932-0.971. RepViT/SHViT `num_classes=0` drop the pretrained head BatchNorm1d (an affine map in eval, subsumed by StandardScaler).
- L6 Forecast: ~6 min per run (~15 epochs avg with patience 5) -> grid 225 runs ~22 h, LR tuning 45 runs ~4.5 h, hybrid 15 runs ~15 min. Total ~27 h, resumable; ~7.5 h per seed.
