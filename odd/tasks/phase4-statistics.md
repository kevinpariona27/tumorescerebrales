# Phase 4: statistical analysis of the group-CV grid

Objective: turn the 3 seeds x 5 folds grid into defensible inference for H1/H2 and the treatment effect. Branch: `feat/phase0-1-leakfree-splits` (continues). Test runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs
- S1 "Fase 4 (ANOVA de dos vías, Friedman/Nemenyi, Nadeau-Bengio, McNemar con Holm y bootstrap)" - user go-ahead: "Sí, Fase 4".
- S2 (from the plan) Two-way repeated-measures ANOVA: model x treatment, blocks = seed x fold, with partial eta squared.
- S3 (from the plan) Friedman + Nemenyi per treatment (average ranks, critical difference, pairwise p).
- S4 (from the plan) Nadeau-Bengio corrected resampled t-test for paired comparisons (H1 contrasts, treatment contrasts, hybrid baseline), Holm-adjusted per family, with corrected 95% CIs.
- S5 (from the plan) Exact McNemar per seed x fold on the shared test images, Holm across the 15 folds of each comparison.
- S6 (from the plan) Bootstrap CIs and a Pareto frontier (F1 vs measured latency) with CIs; H2 check (<5 ms GPU, on the frontier).

Assumptions: no statsmodels/scikit-posthocs installed, so tests are implemented on numpy/scipy and unit-tested against hand-computable cases. Primary metric macro-F1; sensitivity analysed too. The hybrid baseline only exists for T3-equivalent full training and enters pairwise tests only. CV folds overlap in training data, so the ANOVA and Friedman p-values are optimistic; the Nadeau-Bengio test is the primary inference.

## Tasks
- [x] T1 S2-S6 inline - `src/stats.py` statistical functions + 13 unit tests (RED observed: module missing; GREEN).
- [x] T2 S1-S6 inline - CLI producing `results/stats/`; ran on 240 runs (3 seeds x 5 folds).
- [x] T3 S1 inline - README section 2.5 and commit.

## Log
- L1 (2026-11-26) User: "Sí, Fase 4".
- L2 Route: inline (single unit, no Writer trigger). Engram mirror pending.
- L3 Bug caught on the real run: McNemar count key `b` overwrote the model-B label column; counts renamed to `only_a_correct`/`only_b_correct`.
- L4 Results (F1): treatment effect dominant (partial eta2 0.93). H1 corrected t-test: only SHViT<MNv4 at T2 significant (Holm p 0.022); RepViT>MNv4 at T3 +0.009, p 0.011, Holm 0.055 (McNemar per seed significant in 3/3). All models beat the hybrid by ~0.13 (Holm p<0.001). H2: MNv4 GPU median 2.59 ms, p95 4.42 ms (<5 ms) but dominated on the GPU frontier; on the ONNX CPU frontier it is the fastest point.
