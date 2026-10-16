# Local CT research environment

## Objective and scope
Prepare and verify a project-local CUDA-enabled Python environment for MobileNetV4, RepViT and SHViT. Do not train, split, copy, download or modify the dataset. Dataset location: `C:\Users\kevin\Downloads\Brain Tumor CT scan Images`; only CT Healthy and Tumor are in scope.

## Constraints and decisions
- Windows x64; RTX 4050 Laptop, 6141 MiB; NVIDIA driver 610.74.
- Python PATH entries are unusable Windows Store aliases; no usable installation found in bounded discovery.
- Install stable CPython per user without administrator rights or PATH changes; install all research packages exclusively in `.venv`.
- Candidate: Python 3.13.16, torch 2.10.0 CUDA 12.8, torchvision 0.25.0, timm 1.0.30, subject to actual installation checks.
- No standalone CUDA Toolkit/cuDNN, driver changes, global PowerShell policy changes or dataset writes.
- Initial inspection reported no Git repository. Final read-only inspection found a project-local `.git` with an unborn `master` branch; its creation provenance is unconfirmed. No commits or publishing were performed; do not initialize, delete, or commit without explicit authorization.
- Delivery strategy: single local environment handoff, no PR requested. Forecast: approximately 300 authored lines; generated notebook and dependency snapshot excluded.
- RDD mode is on by default. Final assessment was unassessable because intended untracked-file selection is required; native STATUS returned that selection step. Additional native review is pending, not approved. Independent verification and the parent script rerun passed.

## Tasks
- [x] T1 Inspect local tools, directory, GPU and consult official compatibility sources.
  - Route: delegated read-only research; trigger: broad compatibility research and Python discovery.
  - Evidence: VS Code 1.138.0, only Live Server extension; GPU identified; empty project; 355 GB free on C:.
- [x] T2 Install per-user Python, create `.venv`, install dependencies and local VS Code/kernel configuration.
  - Route: delegated direct; trigger: environment installation plus multi-file preparation.
  - Checks: Python executable/x64, pip check, installed extensions, sys-prefix kernel registration.
  - Verified: Python 3.13.16 x64; CUDA wheels and research dependencies installed in `.venv`; Microsoft Python/Jupyter extensions installed; kernel `tumorescerebrales` registered with `--sys-prefix`.
- [x] T3 Create and execute script/notebook; pin exact working versions; document beginner instructions.
  - Route: same single bounded writer; trigger: multiple non-trivial files.
  - Checks: three independent CUDA synthetic inference runs, shapes [2,2], finite values, notebook execution, no downloaded weights.

## Verification policy
Environment bootstrap has no meaningful runnable RED before Python exists. Verification is actual installation/import/GPU execution and focused script contract checks; do not invent RED/GREEN evidence. Use explicit `.venv\Scripts\python.exe` for every project command. Test each model in evaluation/inference mode, pretrained=False, num_classes=2, input [2,3,224,224], releasing CUDA memory between models.

## Progress and next step
T1/T2/T3 complete after the resumed installation below. CUDA script and notebook passed. Commit evidence: none; final inspection found an unborn local Git repository, creation provenance unconfirmed. Dataset, driver, Toolkit, PATH and policies untouched. Native review is pending intended untracked-file selection; no approval is claimed. Independent verifier confirmed pip consistency, local kernel, extensions and saved notebook outputs. Parent reran all three CUDA model checks and imported numpy, pandas, Pillow, matplotlib, scikit-learn, jupyterlab, ipykernel and tqdm successfully.

### Bounded recovery evidence (2026-10-10)
- Official CUDA 12.8 indexes link to `https://download-r2.pytorch.org/whl/cu128/` for these exact Windows CPython 3.13 wheels. No CPU substitution or version change was attempted.
- Official torch wheel: `torch-2.10.0+cu128-cp313-cp313-win_amd64.whl`, HTTP Content-Length **2,867,408,009 bytes**, SHA-256 `4d1b0b49c54223c7c04050b49eac141d77b6edbc34aea1dfc74a6fdb661baa8c`.
- Existing `pip-unpack-9h50ahp7` torch artifact: **1,069,023,232 bytes**, SHA-256 `5c160645eaf00755b91b550c14060f310c9d84a7c7a9f05dee930f21ec138c48`; hash operation 2.145 seconds. It does not match the official wheel and was not installed.
- Existing `pip-unpack-zl2_e8uc` torch artifact: **254,017,536 bytes**, SHA-256 `4b31792426291703407878390b287ab78fd04e73d5aeedb859e7b11631a8fc0e`; hash operation 0.641 seconds. It does not match the official wheel and was not installed. Both existing files were preserved.
- Official torchvision wheel: `torchvision-0.25.0+cu128-cp313-cp313-win_amd64.whl`, SHA-256 `e2e0317e3861bba1b5aeba7c1cb4bcd50937cf0bffdbea478619d1f5f73e9050`; not downloaded because the torch transfer probe timed out.
- Index retrieval took 1.817 seconds; torch HEAD returned HTTP 200 in 0.547 seconds. HEAD is not a throughput measurement.
- Transfer probe: `curl.exe --connect-timeout 5 --max-time 10 --fail --location --range 0-33554431 --output NUL --write-out 'http=%{http_code} bytes=%{size_download} speed_bytes_per_second=%{speed_download} time_seconds=%{time_total}\n' 'https://download-r2.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp313-cp313-win_amd64.whl'`.
  - HTTP 206; 5,846,144 bytes received in 9.999165 seconds; 584,663 bytes/second. Exit 28: `Operation timed out after 10000 milliseconds with 5846144 out of 33554432 bytes received`.
  - Full-wheel forecast at that observed rate is approximately 82 minutes, not a guarantee of sustained speed. No further downloads or pip installation were attempted after this timeout. The prior pip interruption's precise cause remains unproven; this probe establishes slow payload transfer, not a metadata hang.
- `.venv\Scripts\python.exe -m pip check`: `No broken requirements found.` This does not establish environment completeness; only pip is installed.
- `.venv\Scripts\python.exe -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); x=torch.ones(2,2,device='cuda'); print((x@x).cpu()); torch.cuda.synchronize()"`: failed with `ModuleNotFoundError: No module named 'torch'`. CUDA execution remains unverified.

### Practical next action
Open this project in VS Code, select `.venv\Scripts\python.exe`, then manually select **Python (tumorescerebrales)** for `notebooks/00_verificar_entorno.ipynb`. Follow the Spanish README. Future CT-only dataset exploration requires a separate task; no splits or training have been performed.

### Resumed installation and final verification (2026-10-11 UTC)
- User authorized continuation after improving connectivity. A fresh `download.pytorch.org` HTTP 206 range probe transferred 33,554,432 bytes in 2.101625 seconds at 15,965,946 bytes/second, forecasting approximately 180 seconds for the full wheel. No assumption of improved speed was used.
- Resumable bounded download: `curl.exe --continue-at - --connect-timeout 15 --max-time 480 --fail --location --silent --show-error --output 'C:\Users\kevin\AppData\Local\Temp\opencode\torch-2.10.0+cu128-cp313-cp313-win_amd64.whl' --write-out 'http=%{http_code} bytes=%{size_download} speed_bytes_per_second=%{speed_download} time_seconds=%{time_total}\n' 'https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp313-cp313-win_amd64.whl'`: HTTP 200, 2,867,408,009 bytes in 65.178084 seconds at 43,993,438 bytes/second; SHA-256 matches the official hash above. New scratch file used; old partial files preserved.
- Matching torchvision downloaded from the same official domain: HTTP 200, 9,651,102 bytes in 1.398256 seconds; official SHA-256 above matched.
- Installation: `.\.venv\Scripts\python.exe -m pip --isolated install --no-cache-dir --only-binary=:all: --timeout 20 --retries 0` with both validated local wheel paths, `timm==1.0.30 numpy pandas Pillow matplotlib scikit-learn jupyterlab ipykernel tqdm`: successful with dependency resolution, no compilation. TEMP/TMP restricted to authorized scratch. Exact transitive pins from `pip freeze` are in `requirements.txt`; machine-local wheel references replaced with official hash-qualified URLs.
- Kernel command `.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name tumorescerebrales --display-name 'Python (tumorescerebrales)'`: installed under `.venv/share/jupyter/kernels/tumorescerebrales`.
- `code --install-extension ms-python.python` and `code --install-extension ms-toolsai.jupyter`: successful, preserving Live Server; CLI emitted a Node `url.parse()` deprecation warning.
- `.\.venv\Scripts\python.exe -m pip check`: passed, `No broken requirements found.`
- `.\.venv\Scripts\python.exe src\verificar_entorno.py`: passed; Python 3.13.16, torch 2.10.0+cu128, torchvision 0.25.0+cu128, timm 1.0.30, CUDA runtime 12.8 and CUDA available. GPU `NVIDIA GeForce RTX 4050 Laptop GPU`, torch total 6,438,780,928 bytes (6140 MiB; differs from earlier driver-reported 6141 MiB). Tensor multiplication passed.
- Models `mobilenetv4_conv_small.e2400_r224_in1k`, `repvit_m1.dist_in1k`, `shvit_s1.in1k`: all passed individually with finite `[2,2]` output on `cuda:0`, no pretrained weights; memory freed between models. Observed free memory after each cleanup 5,280,628,736 bytes. This is not a benchmark or clinical validation.
- `.\.venv\Scripts\python.exe -m jupyter kernelspec list`: lists `python3` and `tumorescerebrales`, both within `.venv`.
- `code --list-extensions`: confirms `ms-python.python` and `ms-toolsai.jupyter` plus intrinsic dependencies and original Live Server.
- `.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\00_verificar_entorno.ipynb --output 00_verificar_entorno.ipynb --output-dir notebooks --ExecutePreprocessor.kernel_name=tumorescerebrales --ExecutePreprocessor.timeout=600`: passed; executed outputs saved and read back, same three CUDA model results. Environment variables constrained runtime scratch and IPython/matplotlib/Jupyter configuration to allowed locations. Non-fatal warnings: Windows Proactor/ZeroMQ selector thread, local kernel TCP without encryption, and missing optional IProgress widgets. No extra package installation or policy change to suppress warnings.
- Major installed packages: numpy 2.5.4, pandas 3.0.6, Pillow 12.3.0, matplotlib 3.11.2, scikit-learn 1.9.1, jupyterlab 4.6.4, ipykernel 7.4.0, tqdm 4.70.1. `configs/environment.json` records observed versions and checks.
- Test-first exception: environment bootstrap is verified through real runtime checks, not invented RED/GREEN. Script has an import-safe main guard and callable verification reused by notebook. No arbitrary normalizers or extra runners were introduced. Every major foreground action was limited to at most 600,000 ms; no background jobs or retry loops.
