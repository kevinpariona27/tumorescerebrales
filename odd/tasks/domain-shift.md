# Domain shift and external linear probe

Objective: explain the external failure (improvements 3 and 4 proposed on 2026-12-02): measure how separable Kaggle and external slices are, and test whether frozen features discriminate tumors on external data when a linear probe is fitted there with patient-level CV. Branch: `feat/phase0-1-leakfree-splits`. Runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs

- S1 (improvement 3, as proposed) "Medir el cambio de dominio: un clasificador que solo distinga 'imagen de Kaggle' de 'imagen externa'. Si los separa casi perfecto, queda demostrado que las imágenes externas son estadísticamente distintas."
- S2 (improvement 4, as proposed) "Ajuste mínimo con datos externos: sobre las características congeladas de cada modelo, entrenamos una regresión logística con CV a nivel de paciente en los datos externos."
- S3 Integrate both into the paper (methods, results, discussion, figure) as exploratory analyses.

Assumptions: inputs are head-masked, as in the evaluated models. Encoders: ImageNet weights and the masked T3 seed-42 fold-0 checkpoints. Domain CV groups: pHash groups (Kaggle) and patients (external). Probe cohorts: SYSU only (100 tumors vs 20 same-site cerebrovascular, primary) and all external (100 vs 240, site-confounded). Slice-level L2 logistic regression with balanced class weights, C chosen by inner patient-grouped CV, patient score = mean of the top 3 slices, 5 repeats of 5-fold StratifiedGroupKFold.

## Tasks

- [ ] T1 S1,S2 inline - `src/domain_shift.py` + `tests/test_domain_shift.py`.
- [ ] T2 S1,S2 inline - run, `results/domain_shift/` report.
- [ ] T3 S3 inline - paper, figure, compile.

## Log

- L1 (2026-12-02) "si arranca" (go-ahead for improvements 3 and 4).
