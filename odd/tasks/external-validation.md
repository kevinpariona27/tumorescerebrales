# External validation on independent head CT

Objective: evaluate the frozen masked T3 models on head CT from sources unrelated to the Kaggle training set. Branch: `feat/phase0-1-leakfree-splits` (continues). Test runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs
- S1 User: "Sí, buscar dataset", then "Sí, descargá" for the Sun Yat-sen paired CT-MRI cohort (Zenodo 10.5281/zenodo.17486320, CC BY 4.0) plus CQ500 normals, and "descarga un clieente torrent y realizalo tu" for CQ500 (Academic Torrents 47e9d8aa..., CC BY-NC-SA).
- S2 Data: Sun Yat-sen CT-BRAIN volumes (NIfTI, HU): 60 pituitary tumors, 20 meningiomas and 20 vestibular schwannomas as positives, 20 cerebrovascular cases as same-site negatives; CQ500 scans negative for every finding by all 3 readers (222 patients) as a second negative source.
- S3 Preprocessing matches the training images: axial slices in radiological orientation (anterior up, patient right on image left), 5 mm slabs (mean HU), brain window L40/W80 to 8-bit RGB, slices kept when they contain brain parenchyma; the models see the head-masked image, as in training.
- S4 Models: frozen masked T3 checkpoints, fold 0 of seeds 42, 1337 and 2024, for all 5 models with their tuned T3 LRs. No retraining or threshold tuning on external data.
- S5 Labels are patient-level (no tumor masks), so evaluation is per patient: the primary score is the mean of the 3 highest slice probabilities; max and mean are secondary. Report sensitivity per tumor type and specificity per negative source at threshold 0.5, AUROC of tumors vs each negative source, mean and range over seeds, and patient-bootstrap 95% CIs for the seed-averaged score.

Assumptions: CQ500 "negative for every finding" means no hemorrhage, fracture, mass effect or midline shift, not a confirmed absence of tumor. Sun Yat-sen tumors are mostly small skull-base lesions, harder than the Kaggle tumors. Tumor and healthy cases come from different sources, so the same-site cerebrovascular negatives are reported separately.

## Tasks
- [x] T1 S2-S3 inline - `src/external.py`: volume readers (NIfTI in zip, DICOM series in zip), slab, window, orientation, slice selection, PNG export and manifest; tests on synthetic volumes.
- [ ] T2 S4 inline - masked fold-0 checkpoints for the 12 missing model x seed pairs (results/masked_ckpt, log results/logs/masked-external-ckpts.log).
- [ ] T3 S5 inline - `src/evaluate_external.py`: slice inference, patient aggregation, metrics, report; tests.
- [ ] T4 S1-S5 inline - run on the full data, README section, log results, commit.

## Log
- L1 (2026-11-26) User: "Sí, buscar dataset". Reviewed IEEE DataPort Brain-CT (provenance unknown, likely Kaggle overlap, paywalled), Ultralytics brain-tumor (MRI only), TCIA GLIS-RT (post-op planning CT, controlled access) and Sun Yat-sen + CQ500 (chosen).
- L2 (2026-11-26) User: "Sí, descargá", then "descarga un clieente torrent y realizalo tu". aria2 1.37.0 installed with winget; CQ500 reads.csv fetched first and only the 222 all-negative patients downloaded (no seeding); all 222 zips pass CRC. Sun Yat-sen (40 GB, includes MRI) downloading to D:\datasets\external\sysu_ct_mri. Added nibabel, pydicom and openpyxl (with et-xmlfile) to requirements.txt. Risk: item 5 (new dependencies).
- L3 (2026-11-26) Sun Yat-sen CT-BRAIN: 0.5 mm isotropic, LAS, HU. CQ500: DICOM series per patient (for example "CT Plain 3mm" and "CT Plain THIN"), HU via rescale.
- L4 (2026-11-26) CQ500 needs pylibjpeg + pylibjpeg-libjpeg (JPEG Lossless DICOM), added to requirements. Many CQ500 scans have gantry tilt (column direction with a z component); slices stay parallel axial images, so tilts up to 30 deg are accepted and slices are sorted along the slice normal. Slices are cropped square around the head (8% margin) to normalize the field of view. Visual check of SYSU and CQ500 slices: anterior up, brain window as in Kaggle.
