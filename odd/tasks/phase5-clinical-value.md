# Phase 5: clinical value and shortcut checks

Objective: check whether the models are clinically usable and whether they rely on acquisition shortcuts. Branch: `feat/phase0-1-leakfree-splits` (continues). Test runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs
- S1 "Sí, Fase 5" - user go-ahead for the plan's Phase 5: "valor clínico (validación externa, Grad-CAM para descartar atajos, calibración ECE, sensibilidad a especificidad fija)".
- S2 Calibration: ECE (15 equal-width bins on P(Tumor)), Brier score, reliability diagrams per model x treatment.
- S3 Operating points: sensitivity at fixed specificity (0.95, 0.98), with the threshold chosen out-of-fold (other folds of the same seed) so the evaluated fold never sets its own threshold; ROC-optimal values reported as descriptive.
- S4 Shortcut via metadata: a classifier that sees only file metadata (size, format, colour mode) under the same group folds; model performance per metadata subgroup.
- S5 Shortcut via image content: Grad-CAM on fold-0 T3 checkpoints (MobileNetV4, RepViT, SHViT), fraction of attention inside the head region, and the effect of blanking everything outside the head.
- S7 User: "Sí, reentrenar T3" - retrain T3 with everything outside the head blacked out and compare with the unmasked grid.
- S6 External validation needs a second CT dataset (not available locally): pending a user decision.

Assumptions: validation probabilities were not stored by the grid, so temperature scaling is not fitted; the out-of-fold threshold replaces a validation threshold. Checkpoints are retrained deterministically for seed 42 fold 0 with each model's tuned T3 LR (results/phase5/).

## Tasks
- [x] T1 S2-S4 inline - `src/clinical.py` (calibration, operating points, metadata shortcut, subgroups) + tests.
- [x] T2 S5 inline - fold-0 T3 checkpoints (background) + `src/shortcut_cam.py` (Grad-CAM, head mask, masked evaluation) + tests.
- [x] T3 S1 inline - README section, report, commit.
- [x] T4 S7 inline - `data.mask_background` option (src/masking.py), masked T3 grid (3 seeds, all 5 models, same tuned LRs) in results/masked/, masked fold-0 checkpoints in results/masked_ckpt/, comparison vs unmasked. Done 2026-11-26 (code in 6f94d40, fa0e1d0; results not versioned).
- [x] T5 S7 inline - Phase 4 statistics and Phase 5 clinical analysis rerun on the masked grid (results/masked/stats, results/masked/clinical); `anova_table` reports only the model effect when one treatment is present.

## Log
- L1 (2026-11-26) User: "Sí, Fase 5".
- L2 Evidence: metadata is label-correlated. 512x512 images: Healthy 692 vs Tumor 80; PNG greyscale: Healthy 484 vs Tumor 61; 640x640: Healthy 1481 vs Tumor 2098.
- L3 Route: inline. Engram mirror pending.
- L4 Calibration: T3 ECE 0.010-0.018. Spec 0.98 out-of-fold: RepViT T3 sens 0.988, MNv4 0.976. Hybrid ECE 0.082.
- L5 Metadata shortcut: metadata-only random forest balanced accuracy 0.643 +- 0.012. T3 sensitivity on 512x512 PNG drops to 0.57 (MNv4), 0.68 (RepViT), 0.59 (SHViT) vs >= 0.995 on 640x640 JPG.
- L6 Grad-CAM (seed 42 fold 0): CAM mass inside head ~ head area (MNv4 0.39 vs 0.46), i.e. no concentration on the head. Blanking outside the head drops sensitivity 0.98 -> 0.90 for all three. Overlays: on 640x640 JPG tumor images MobileNetV4 and SHViT attend to the burned-in "Actual" date/time text in the top-right corner; RepViT attends to the lesion. The overlay text is also a privacy issue (scan dates).
- L7 Reproducibility: the retrained fold-0 checkpoints reproduce the grid F1 exactly for MobileNetV4 (0.9805) and RepViT (0.9881) but not SHViT (0.9816 vs 0.9892): some SHViT op is not deterministic on CUDA. Open item.
- L8 S6 external validation still pending a dataset.
- L9 (2026-11-26) User: "Sí, reentrenar T3". The tuned unmasked LRs are reused so that masking is the only change between conditions. Masked grid launched in background (log results/logs/masked-t3-grid.log).
- L10 (2026-11-26) Masked T3 grid finished (75 runs) and compared with the original grid (results/masked/masking_report.md). F1 masked - unmasked: MNv3 -0.005, MNv4 -0.012, RepViT -0.005 (CI [-0.010, -0.001], p 0.031, Holm 0.15), ResNet18 -0.007, SHViT -0.013 (p 0.054); no difference survives Holm. Masked F1 ranking: RepViT 0.9825 > MNv3 0.9819 > ResNet18 0.9807 > SHViT 0.9698 > MNv4 0.9671. Sensitivity on 512x512 PNG rises for every model (MNv4 0.57 -> 0.66, SHViT 0.59 -> 0.70, RepViT 0.68 -> 0.75), still well below 640x640 JPEG (about 0.97-0.99): masking removes part of the gap, the rest is source/domain shift.
- L11 (2026-11-26) Grad-CAM on masked fold-0 checkpoints (results/clinical_masked): CAM mass inside the head rises from 0.39/0.46/0.43 (MNv4/RepViT/SHViT, about the head area 0.46, i.e. no head focus) to 0.75/0.79/0.75. The masked models attend to the head. Next: report masked T3 as the primary result in the thesis; external validation still pending a dataset decision.
- L12 (2026-11-26) User accepted rerunning Phases 4-5 on the masked grid ("si"). Masked T3, one-way RM ANOVA on model: F1 F(4,56)=12.3, p_GG 4e-5, partial eta2 0.47. Friedman ranks F1: MNv3 1.90, RepViT 2.13, ResNet18 2.53, MNv4 4.10, SHViT 4.33 (CD 1.58). H1 corrected t: RepViT - MNv4 +0.015 (CI [0.0004, 0.030], p 0.045, Holm 0.090); SHViT - MNv4 +0.003 (p 0.71). McNemar RepViT vs MNv4 significant in all 3 seeds (p <= 1.4e-5); SHViT vs MNv4 in none. H2: MNv4 GPU median 2.59 ms, p95 4.42 ms, not on the GPU Pareto front (ResNet18, MNv3, RepViT dominate); fastest point on ONNX CPU (1.30 ms). Calibration: ECE 0.013-0.019, MNv4 and SHViT worst (Brier 0.025/0.024 vs 0.014-0.016). OOF sensitivity at 98% specificity: RepViT 0.984, MNv3 0.983, ResNet18 0.982, SHViT 0.958, MNv4 0.956.
