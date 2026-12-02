# Paper reframe (SIMBig course paper)

Objective: turn `latex_simbig/main.tex` from a course progress report into a full paper whose main contribution is benchmark validity (shortcuts + external failure), keeping the preregistered H1/H2 for the course. Branch: `feat/phase0-1-leakfree-splits`. Delivery: single commit set on the branch. Check: `pdflatex` (MiKTeX) compiles with no errors or undefined references.

## Specs

- S1 "creo que estaria bien recuadrar quiero aprobar el curso pero con un buen paper" - reframe the paper; keep course header, objectives and preregistered H1/H2 verbatim.
- S2 "para que latex compile instala latex" - LaTeX installed and the paper compiles.
- S3 "Replace it" - drop the unverifiable Ali et al. (2025) reference; replace with a verified one. Fix the metadata of Almadhor, Esfahani and Gorenshtein to the Crossref records.
- S4 Add Methods, Results, Discussion and Conclusions using only numbers present in `results/` reports.

Assumptions: paper stays in Spanish (course language, existing text). No page limit known.

## Tasks

- [x] T1 S2 inline - MiKTeX via winget, AutoInstall on, `latex_simbig/build/` ignored.
- [x] T2 S3 inline - references checked on Crossref.
- [x] T3 S1,S3,S4 inline - rewrite `main.tex`.
- [x] T4 S2 inline - compile, check log.

## Log

- L1 (2026-11-26) "creo que estaria bien recuadrar quiero aprobar el curso pero con un buen paper , para que latex compile instala latex"
- L2 Crossref check: Mathivanan 2024 and Ghasemi 2025 correct. Almadhor 2026 is "Bridging modalities..." Front. Comput. Neurosci. 10.3389/fncom.2026.1798561. Esfahani 2026 is Sci. Rep. 10.1038/s41598-026-50158-1 (Esfahani, Jalili, Sajedi). Gorenshtein is J. Imaging Inform. Med. 2025, 10.1007/s10278-025-01686-1 (Gorenshtein, Liba, Goren). Ali 2025 not found anywhere.
- L3 "Replace it" - Ali replaced by Chilamkurthy et al. 2018 (Lancet, CQ500), which also documents the external negatives. Added Geirhos 2020, DeGrave 2021, Zech 2018 (shortcuts), Nadeau-Bengio 2003, SYSU dataset (Zenodo 10.5281/zenodo.17486320).
- L4 Content claims about cited papers beyond title/venue/headline metrics (e.g. Ghasemi feature dimensions, dataset sizes) were kept from the original draft and not checked against full texts. Engram mirror pending.
- L5 (2026-11-26) "no le faltan grficos y esas cosas , osea en un cuaderno nose si tengo un cuaderno para correr en mi navegador" - added `src/paper_figures.py` (9 figures + Grad-CAM from saved results, 4 unittest helpers RED->GREEN), `notebooks/03_figuras_paper.ipynb` (executed end to end with nbconvert), TikZ pipeline diagram, 11 figures in the paper (9 pages, compiles clean). Full suite 100 tests OK.
- L6 (2026-12-02) "realiza los inprencidibles 1 y 2" - (1) private GitHub repo kevinpariona27/tumorescerebrales created, both branches pushed; results/ (691 MB, ignored) is NOT in git. (2) Full texts read via Europe PMC (Ghasemi PMC12508457, Esfahani PMC13319430, Gorenshtein PMC13230449), Frontiers (Almadhor), arXiv (Chilamkurthy), local PDF (Mathivanan). Claims confirmed: Ghasemi Radiopaedia 1,388 CT, 4 classes, LBP 65,536 / HOG 72,900, SelectKBest, MLP, 94.82%; Almadhor same Kaggle CT set (4,618), 80:20 split, no dedup or external validation reported; Esfahani ConvNeXt-Base + Swin with cross-attention on 8 MRI/CT datasets; Gorenshtein 7,023 MRI, ResNet18/34/50 + custom CNN; Chilamkurthy CQ500 491 scans, 3 readers, no tumor target. Fixed: SHViT authors were fabricated (now Yun and Ro, CVPR 2024, pp. 5756-5767); RepViT author Pu -> Han; MobileNetV4 author list; full metadata for Almadhor, Esfahani, Gorenshtein, Ghasemi DOI; tumor definition attributed to Ghasemi reduced to what the source says. Not verifiable online: MINSA/CDC and DIRESA figures, "more than 800,000 cases" sentence.
