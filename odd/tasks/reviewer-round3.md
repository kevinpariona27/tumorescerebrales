Third external review (major revision): fix overclaims, numeric inconsistencies and novelty scope; lesion-visibility check pending a user decision.
Branch: feat/reviewer-round3 (from feat/phase0-1-leakfree-splits). Delivery: ask-on-risk. Tests: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs

- S1 External claim: "\"Ningún modelo supera el azar en pacientes externos\". Frente a CQ500, el AUROC de MobileNetV4 es 0.58 [0.52, 0.65], así que tu propio criterio de refutación se cumple. RepViT queda en 0.37, es decir, discrimina al revés. Lo que sí se sostiene es \"ninguno supera el azar frente a los negativos del mismo hospital\"."
- S2 Probe claim: "\"La información discriminativa existe\". La sonda lineal podría estar separando dos protocolos de adquisición o dos patologías, no tumor frente a no tumor."
- S3 Lesion visibility: "Comprueba que el tumor se vea en los cortes externos que usaste. ... Como el conjunto trae la resonancia del mismo paciente, puedes usarla para ubicar la lesión y quedarte con los cortes de CT que la contienen."
- S4 "Ajusta las conclusiones a lo que muestran los datos."
- S5 Numbers: "Las latencias de la Tabla 5 salen de otro protocolo que las de la Tabla 6. El análisis \"LOEO\" en realidad entrena con una sola exportación y evalúa en las otras tres. El control de F1 de §4.4 no coincide con ninguna tabla."
- S6 Novelty: "la frase de que Bassi es \"el único trabajo\" sobre fuga por paciente ya no es cierta. Encontré tres preprints de 2026 sobre bancos de resonancia de Kaggle que no citas. ... La novedad se sostiene si la limitas a tomografía."
- Out of scope now: English translation (user deferred it), journal submission.

## Tasks

- [x] T1 S1,S2,S4 inline - reword external and probe claims in abstract, contributions, results, discussion, conclusions.
- [x] T2 S5 inline - hypothesis table latencies from the interleaved protocol; rename LOEO; replace F1 control with checkpoint-vs-reported comparison.
- [x] T3 S6 inline - drop "único trabajo"; limit the gap to CT; cite the 2026 MRI preprints if identifiable.
- [x] T4 S3 dropped by user - declared as limitation; annotation tool kept for a future radiologist.

## Log

- L1 (2026-12-03) User pasted review: "Mi recomendación es revisión mayor." followed by defensible points, overclaims, corrections, novelty and journal advice.
- L2 Verified: 15-run table already replaced the 0.58/0.37 numbers; CQ500 now MNV4 0.56 [0.49, 0.62], ResNet18 0.59 [0.52, 0.65] (above chance), RepViT 0.39 [0.33, 0.46] (inverted). Hypothesis table mixes the continuous-block median 2.59 ms with the interleaved CI [3.17, 3.22] and paired differences. F1 control 0.988/0.984 is the seed-42 fold-0 F1 of the checkpoint retrain; across 75 runs the retrain matches the reported runs (63 identical, max |diff| 0.022, model means within 0.002).
- L3 SYSU zips hold CT-BRAIN, CT-BONE, CE-T1W (and NCE-T1W for pituitary); no lesion masks.
- L4 T1-T3 done: claims limited to same-site negatives, CQ500 range 0.39-0.59 reported, probe framed as possibly separating pathology or protocol; H2 latencies from the interleaved protocol (3.20 ms [3.17, 3.22]); LOEO renamed to single-export training; F1 control replaced by the 75-run checkpoint comparison; novelty limited to CT, citing Vangala et al., Asare, Li and Oluwadare (arXiv 2610.00421, 2611.11793, 2611.28161; abstracts verified, PDFs not read).
- L5 (2026-12-03) User chose "Build annotation tool". CE-T1W is already on the CT grid (same canonical affine; some files differ only by a z flip), so no registration is needed. Page: results/lesion_annotation/index.html (100 patients, slabs checked against the external manifest, 0 skipped); export goes to annotations/sysu_lesion_slabs.json. Fixed aggregate_patients crash on single-slice patients.
- L6 (2026-12-03) User: "osea pero yo no soy radilogo nose como marcar creo que eso ya lo deberiamos dejar afuera". Lesion check dropped; limitation in main.tex now states that the cohort has CE-T1W aligned with CT, that annotation needs a radiologist, and that the repository includes the tool.
- L7 (2026-12-03) User asked for a Gentle AI RDD review of PR #4: approved (readability, reliability; lineage review-d665d2092e697c8e acknowledged), RDD switched back off globally afterwards. User: "Yes, fix them" for the 7 advisory findings. Fixed: refutation criterion formally met by ResNet18 vs CQ500 now stated in results and conclusions (criterion not changed); abstract latency names its protocol; build records any per-patient error; state constants shared with the page; unused import; derived test bound. R3-001 (crash without CT-visible marks) did not reproduce: AUROC is NaN; pinned by test.
