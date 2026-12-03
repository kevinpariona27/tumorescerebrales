Second external review: act on the feasible critiques, keep the paper in Spanish.
Branch: feat/reviewer-round2 (from feat/phase0-1-leakfree-splits). Delivery: ask-on-risk. Tests: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs

- S1 Language stays Spanish: "me dijeron estas recomendaciones sobre el idioma mantenlo en español aun".
- S2 Thesis narrative: "las secciones 1.4, 1.5 y 1.6 narran el historial interno de una \"propuesta aprobada\" (evolución de pregunta V1 a V2, objetivos etiquetados como `[Línea base]` o `[Comparativo]`, el subapartado \"Necesidad y suficiencia\" ...)". Rewrite as a normal study design; PE1-PE3 become part of the design.
- S3 External validation with all runs: "extender la inferencia externa a las 15 corridas elimina cualquier sospecha de selección arbitraria y reduce la varianza."
- S4 Probe attribution: "verifica en la sonda lineal externa (PE3) mediante mapas de atribución (Grad-CAM) qué regiones explican el AUROC de 0.90."
- S5 Minor edits: decimal separators ("Se alternan puntos y comas"), "(MINSA, 2023)" vs "[7] Centro Nacional de Epidemiología ... [CDC Perú]", references numbered [1]-[48] while citations are author-year, small figure text ("En la Figura 6, la tipografía de los títulos sobre cada subimagen es demasiado pequeña").
- S6 LR-selection overlap: "Conviene explicitar si la sensibilidad de los resultados cambia".
- Out of scope (need people or data we do not have): radiologist audit of Kaggle labels, MRI-based visibility check, second external cohort, domain-generalization methods, English translation.
- Verified false (no change): Table 3 "3,973" (PDF shows 0,973); cropped legends in Figures 10, 12, 13 (complete in source and compiled PDF); "SHVIT" spelling (not in main.tex or figures).

## Tasks

- [x] T1 S3 inline - `run_grid --save_checkpoints`, `evaluate_external --folds`; retrain masked T3 folds 1-4 (60 runs, background); evaluate 15 runs per model.
- [x] T2 S4 inline - CAM of the linear probe on external slices; fraction inside the brain.
- [x] T3 S5 inline - decimal point, citation fixes, author-year reference list, larger figure text.
- [x] T4 S2 inline - rewrite sections 1.4-1.6.
- [x] T5 S6 inline - sensitivity of H1 excluding the tuning images from test sets.
- [x] T6 S1-S6 inline - update paper with T1-T5 results, rebuild PDF.

## Log

- L1 (2026-12-02) User: "me dijeron estas recomendaciones sobre el idioma mantenlo en español aun;" followed by the pasted review (major critiques 1-5, minor critiques, roadmap for Q1/Q2/Q3).
- L2 Only fold-0 checkpoints exist (results/masked_ckpt). 15 fold-0 runs took 64 min, so folds 1-4 need about 4.5 h on the RTX 4050.
- L3 Commits: T1 code 7a490ca; T3 36c2f5f; T4 bd590c9; T5 00bc2d8 (H1 unchanged: RepViT-MNV4 +0.016, Holm p 0.076 without the 528 tuning-validation images); T2 504c5fd.
- L4 T2 result: probe Grad-CAM. ImageNet RepViT probe puts 23% of tumor CAM inside the skull (area 30%) and 54% on the blanked background; Kaggle ResNet18 probe 58% inside (area 33%). For the 80 skull-base tumors, 43% / 63% of the top-3 slices lie in the upper half of the stack. The probe AUROC 0.90 is not lesion detection; abstract, discussion and conclusions reworded.
- L5 Bug found and fixed during T2: ProbeNet logits [-z, z] gave sigmoid(2z); now [0, z], pinned by test.
- L6 T1 result: 75 checkpoints (5 models x 3 seeds x 5 folds). 15-run ensemble AUROC vs same-site negatives 0.47-0.55 (was 0.47-0.57 with fold 0), per-run means 0.48-0.55, specificity <= 0.03, patient ECE 0.63-0.68. Paper table, text, figures (roc, external_scores, external_probe) and CLAIM item 27 updated; limitation narrowed to harmonization and probe.
