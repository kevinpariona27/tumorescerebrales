# Paper alignment with the IS-481 rubric

Objective: align `latex_simbig/main.tex` with the course rules (materiales_is481, first exam): question iteration, one hypothesis per claim with the right test, typed objectives with products, design table, 4-sentence problem statement, declarations. Branch: `feat/phase0-1-leakfree-splits`. Runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs

- S1 "si arranca con los 5 cambios" - the five changes proposed on 2026-12-02:
  1. Question: show version 1 (approved) and version 2 (refined after the shortcut finding) as iteration, without changing the preregistered hypotheses (no HARKing).
  2. Hypotheses: split H1 into H1a (RepViT) and H1b (SHViT); split H2 into H2a (latency threshold, upper CI bound < 5 ms), H2b (paired latency difference vs RepViT/SHViT), H2c (Pareto membership under resampling). Remove the post hoc reinterpretation "apoyada entre las arquitecturas propuestas"; report H2 as partially supported.
  3. Experimental design subsection with a variables table (independent factors and levels, dependent variables per hypothesis, controls, confounders, experimental vs observation unit, baselines, leakage controls, test per hypothesis) and internal/external validity threats.
  4. Specific objectives rewritten as results, each typed (baseline, comparative, verification, validity) with its product (metric, table, test); drop O5; O1 without architectural-mechanism attribution.
  5. Problem statement in 4 sentences ending with a refutable contribution; shorter encyclopedic motivation; declarations of code/data, ethics and generative-AI use; writing fixes (PE count, cite the SOTA table, define metrics).

Assumptions: latency CIs come from a new interleaved GPU FP32 batch-1 measurement (rounds with shuffled model order), bootstrap over rounds; Pareto frequency bootstraps the 15 masked T3 runs (F1) and the rounds (latency).

## Tasks

- [x] T1 S1.2 inline - `src/latency_ci.py` + tests, run, `results/latency_ci/`.
- [x] T2 S1.1,S1.2 inline - question iteration, hypotheses, decision table.
- [x] T3 S1.4 inline - objectives.
- [x] T4 S1.3 inline - design subsection.
- [x] T5 S1.5 inline - problem statement, declarations, writing fixes.
- [x] T6 all - compile, suite, commit, push.

## Log

- L1 (2026-12-02) "si arranca con los 5 cambios"
- L2 T1: 4 unittest tests RED (module missing) -> GREEN; first run failed (newline literal from a heredoc edit), fixed and rerun. 60 rounds x 30 passes, shuffled order. MobileNetV4 median 3.20 ms [3.17, 3.22] (block benchmark 2.59); MNv4-RepViT -0.97 [-1.01, -0.91]; MNv4-SHViT -1.77 [-1.81, -1.70]; Pareto frequency: proposed set MNv4 1.00, all models 0.00 (ResNet18 1.00).
- L3 Gap check (OpenAlex, 2026-12-02): Almadhor 4 citations, Ghasemi 16; no CT citing work mentions external validation or patient leakage in its abstract; Bassi 2026 (Research Square preprint) documents patient leakage in an MRI benchmark -> cited, gap narrowed to CT + external validation.
- L4 T2-T5: new Introduction (context, 4-sentence problem statement with refutable claim, gap verification, V1 -> V2 question iteration, typed objectives with products and necessity/sufficiency, preregistered hypotheses split into H1a/H1b/H2a-c with refutation criteria, non-inferiority note, 5 declared deviations, 3 PEs, refutable contributions); design table and validity threats in Methods; latency-CI method; metric definitions; hypothesis table updated (H1b refuted, H2a-c supported, H2c not with baselines); conclusion answers V2 in order; declarations (code/data, ethics, generative AI). 12 pages, compiles clean, full suite OK.
- L5 (2026-12-02) "Sí, ampliala" - literature review rebuilt in 5 themes (brain-tumor transfer learning, CT tumors, lightweight architectures, shortcut learning, leakage/external validation/statistics) with a positioning sentence per theme and a 15-row review matrix (data, method, metric/result, limitation). 22 new references, each checked on OpenAlex/Crossref/Semantic Scholar (title, venue, volume, DOI; abstract for every claimed number), including the professor's paper (Navarro-Guillén et al., 2026, iJOE). Bibliography 24 -> 46, sorted. Paper 13 pages, compiles clean.
