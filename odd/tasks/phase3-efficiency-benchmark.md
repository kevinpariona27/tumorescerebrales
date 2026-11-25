# Phase 3: deployment-grade efficiency benchmark

Objective: replace the in-training latency number with a dedicated, reproducible benchmark of the deployed (reparameterized) models. Code and CPU tests now; GPU measurements only after the Phase 2 grid frees the GPU. Branch: `feat/phase0-1-leakfree-splits`. Test runner: `.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Specs
- S1 "Medir los modelos fusionados (reparametrizados)."
- S2 "Batch 1 y batch 32, en FP32 y FP16."
- S3 "En GPU **y en CPU**, que es lo realista para un hospital, más ONNX Runtime."
- S4 "Reportar FLOPs, y mediana con IQR sobre unas 1000 corridas."
- S5 (constraint, 2026-11-25) Do not modify modules used by the running Phase 2 grid; do not measure on the GPU while it trains.

Assumptions: ONNX Runtime is measured on CPU (`onnxruntime` CPU build; the GPU build needs separate CUDA/cuDNN runtime wiring). FP16 only on GPU. FLOPs via `torch.utils.flop_counter` (reported as GFLOPs = 2 x GMACs). Latency weights are irrelevant, so models are built with `pretrained=False`.

## Tasks
- [x] T1 S3 - install `onnx==1.23.2`, `onnxruntime==1.32.0`, `onnxscript==0.7.2` (dry-run: only new packages, no upgrades; `pip check` clean); pinned in requirements.txt.
- [x] T2 S1,S4 - `src/benchmark.py`: deploy (reparameterize + parity check), FLOPs, timing stats.
- [x] T3 S2,S3 - PyTorch GPU/CPU and ONNX Runtime CPU measurement + parity, CLI, JSON/CSV output.
- [x] T4 S5 - busy-GPU guard (nvidia-smi utilization) refusing GPU runs unless `--force`.
- [x] T5 all - 9 new unittest tests (RED: ImportError; GREEN), README 2.4. 
- [ ] T6 - full measurement run on an idle machine (after the Phase 2 grid).

## Log
- L1 (2026-11-25) User: "Sí, arrancá la Fase 3 con ONNX Runtime".
- L2 Route: inline, new module only (S5). Engram mirror pending.
- L3 `reparameterize_model`: RepViT BN 108->0, SHViT 74->0 (max logit diff ~1e-10); MobileNetV4/V3 and ResNet18 unchanged. PyTorch eager therefore keeps BN only for the latter; ONNX Runtime fuses Conv+BN for all, so onnx-cpu is the architecture-fair backend.
- L4 Export uses the TorchScript exporter (`dynamo=False`, deprecation warning in torch 2.10); dynamic batch and ORT parity are tested.
- L5 Smoke (2026-11-25, GPU busy with the grid): guard refused GPU at 51% utilization. CPU smoke ran (10 runs) but CPU was shared with training, so those numbers are not valid results.
