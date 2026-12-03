# Reviewer robustness experiments

Objective: run the prioritized experiments from the Q1-style review of the paper so the shortcut / generalization claim is isolated from alternatives.
Branch: feat/reviewer-robustness. Delivery: ask-on-risk. Tests: `.\.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs

Review priority list accepted by the user ("Sí, los de prioridad"):

> 1. Reportar ítems 1–2 + sensibilidad d≤6.
> 2. Leave-one-export-out y modelo solo-fondo.
> 3. Armonización de intensidad en externos.
> 4. Controles de la sonda (histograma, encoder aleatorio).
> 5. Unificar prueba primaria.

- S1 (P1) List the 16 label-conflicting pHash groups (d<=4) with paths and a contact sheet for visual inspection. Post-hoc sensitivity: F1 macro and AUROC of the masked T3 test predictions stratified by the minimum Hamming distance from each test image to its fold's training set (no neighbor at d<=6 vs neighbor at d<=6), per model over the 15 runs. No retraining.
- S2 (P2a) Background-only model: same T3 protocol and LRs as the masked grid, but the head is blacked out and only the outside is kept. 5 models, seed 42, folds 0-4. Report F1 macro / AUROC against the metadata classifier (balanced accuracy 0.643) and chance.
- S3 (P2b) Leave-one-export-out: masked T3 trained on the 640x640 JPG export only (group-aware train/val), tested on each other export (512x512 PNG, 512x512 JPG, other) separately. 5 models, seeds 42/1337/2024. Compare with the per-export AUROC of the in-distribution grouped-CV masked predictions. Test images whose pHash group appears in training are excluded.
- S4 (P3) External intensity harmonization: map head pixels of each external slice to the pooled Kaggle head-intensity distribution (CDF matching, reference built from Kaggle only, no external labels). Re-evaluate the existing masked T3 checkpoints with the unchanged external protocol (top-3 patient score, threshold 0.5).
- S5 (P4) Linear-probe controls: run the external probe also on head-histogram features and on randomly initialized encoders (fixed seed), next to the ImageNet and Kaggle encoders.
- S6 (P5) Paper: one primary inferential test for H1, McNemar pooling caveat, ANOVA dependence caveat, "preregistered" wording, and the new results (S1-S5). Primary-test choice is a user decision, asked after results.

- S7 (remaining review items, after user "Continua") External power (Hanley-McNeil minimum detectable AUROC), CQ500 cohort flow and contrast status, CQ500 specificity and external calibration in the paper, one primary latency figure with CPU threads, abstract tone (Ayacucho) and new shortcut evidence, limitations for disease spectrum and missing medical-encoder baseline.

- S8 Medical-encoder baseline (BiomedCLIP ViT-B/16, frozen) in the domain classifier and external probe, next to ImageNet, Kaggle and controls.
- S9 (user: "implementemos todo eso menos el 1 el idioma") Journal format with the course line kept behind a switch, public-release metadata (LICENSE MIT, CITATION.cff, .zenodo.json, README), CLAIM 2020 checklist as supplement. Paper stays in Spanish.

## Tasks

| ID | Specs | Route | Status | Commit |
|----|-------|-------|--------|--------|
| T1 | S1 | inline | done | (this commit) |
| T2 | S2 | inline (code) + background GPU run | done | |
| T3 | S3 | inline (code) + background GPU run | done | |
| T4 | S4 | inline | done | |
| T5 | S5 | inline | done | fad747d (code) |
| T6 | S6 | inline | done | 0ad0cea |
| T7 | S7 | inline | done | 9f4d0ab |
| T8 | S8 | inline | done | 43a58e9 (code), (this commit) |
| T9 | S9 | inline | done | 4130c90, bc66f3e |

Route evidence: one coherent experiment set on shared training code; no parallel writer reason. GPU forecast: S2 25 runs + S3 15 runs at ~6 min/run, about 4 h, run in background.

## Log

- L1 (2026-12-02) User: "Sí, los de prioridad" (accepting the prioritized list in Specs).
- L3 T1 result: 16 label-conflicting groups (456 images); closest cross-label pHash distance 0 in 1 group (g697, same study in both classes), 2 in 5, 4 in 10. Visual check: most pairs are different slices/patients chained by pHash, not label noise; several "tumor" slices look like non-tumor pathology (hematoma) -> needs radiologist review, report as construct-validity threat.
- L4 T1 result: ~24% of test images (218.5/923 per run) have a train neighbor at d<=6; F1 far minus near = -0.002..+0.006 (masked and original), so near-duplicates do not inflate internal F1.
- L5 LOEO split: removing groups shared with the 640x640 JPG export drops 110/227 images of the 512x512 JPG export -> the same studies were exported in more than one format. Test: 512 jpg 117 (7 tumor), 512 png 368 (56 tumor), other 260 (135 tumor).
- L6 Background-only first run leaked a faint head edge? Inspection: the remaining arc is the scanner head holder (true background); added a 1.5% dilation margin anyway, cleared partial runs, relaunched into results/robustness/background_only. Pre-fix fold 0 MobileNetV4: F1 0.939, AUROC 0.982 (discarded).
- L7 Harmonization: CDF matching aligns intensity but amplifies texture noise of the narrow-band external CT; declare as limitation.
- L8 (2026-12-02) User: "t corregida primaria". Paper: corrected t-test is the primary inference for H1 (H1a now "No apoyada", p=0.090), McNemar secondary with pooling caveat, ANOVA/Friedman descriptive, "preregistrada" replaced by "propuesta aprobada"; declared as post-hoc deviation. Builds with latexmk. Remaining T6: integrate S2-S5 results.
- L9 T5 result (SYSU, 100 tumors vs 20 cerebrovascular, patient AUROC [95% CI]): histogram 0.67 [0.54, 0.79]; random encoders 0.48-0.68; ImageNet 0.75-0.90; Kaggle 0.76-0.88 (ImageNet/Kaggle reproduce the paper). Pretrained features beat both controls, but CIs partly overlap (n=20 negatives). Cohort "all" (+CQ500) is site-confounded: random encoders reach 0.87-0.91. Domain classifier: random encoders 0.95-0.98, so domain separation needs no learned features.
- L2 Repo map: per-run JSONs carry test_probs/test_labels/test_paths; masked checkpoints only for fold 0 (3 seeds x 5 models); export id derivable via clinical.metadata_subgroup; external manifests in D:/datasets/external/prepared.
- L10 T2 result (background-only, seed 42, 5 folds): F1 macro 0.929-0.941, AUROC 0.978-0.989 for all 5 models, far above the metadata classifier (0.643). Head silhouette stays visible, so it cannot separate acquisition artefacts from slice level/shape; neither is the lesion.
- L11 T3 result (LOEO, 3 seeds): AUROC 0.73-0.86 on 512 PNG (grouped CV 0.93-0.97) and 0.66-0.76 on "other" (0.93-0.96); specificity 0.09-0.75, F1 0.42-0.66. 512 JPG has only 7 tumors (AUROC 0.66-0.97). Paper: methods, results (tab:robustez), discussion and limitations updated; harmonization pending.
- L12 T4 result (harmonized external, 3-seed ensemble, top3): AUROC vs same-hospital cerebrovascular 0.48-0.56 (CIs include 0.5), sensitivity 0.98-1.00, specificity 0.00. Intensity harmonization does not recover discrimination. Paper: results, discussion (mechanism 3) and conclusion updated.
- L13 (2026-12-02) User: "Continua".
- L14 T7 result: min detectable AUROC vs 0.5 (80% power, two-sided 0.05) 0.69 with 100/20, 0.60 with 100/220; CI half-width at 0.5 about 0.14. CQ500 flow 491 -> 222 all-reader negatives -> 220 (CT-357 gantry tilt 30 deg, CT-336 no plain series). SYSU contrast not documented. External patient ECE 0.60-0.67 (internal 0.013-0.019); CQ500 specificity <=0.01, so the failure is not explained by cerebrovascular negatives. CPU: Intel 13th gen laptop, 4 threads. Not done (user decisions): medical-encoder baseline, English/journal format, public code DOI, CLAIM/TRIPOD checklist, literature search strings.
- L15 (2026-12-02) User: "Sí, descargalo" (BiomedCLIP open_clip_pytorch_model.bin, 784 MB, revision 9f341de). Vision trunk maps 1:1 onto timm vit_base_patch16_224; features = CLS token 768-d, CLIP normalization.
- L16 (2026-12-02) User: "queremos obtener un buen nivel en nuestra investigacion y aprobar el curso talvez no un nivel q1 pero si talvez un vinel q2 o q3 o q4".
- L17 (2026-12-02) User: "implementemos todo eso menos el 1 el idioma ya despues lo veremos , por ahora tengamoslo en español". CLAIM 2024 unreachable (RSNA 403, PMC captcha); CLAIM 2020 (42 items, the version the paper cites) used. Pending user actions: make the GitHub repo public, link Zenodo and cut a release for the DOI; declare funding (CLAIM item 42).
- L18 T8 result: BiomedCLIP probe on SYSU 0.86 [0.78, 0.93] (ImageNet 0.75-0.90, best RepViT 0.90); cohort all 0.95; domain classifier AUROC 1.00. Medical pretraining gives no clear advantage. Paper and CLAIM item 24 updated; reference Zhang et al. 2025 NEJM AI verified on Crossref.
