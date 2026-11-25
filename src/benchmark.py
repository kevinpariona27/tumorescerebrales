"""Deployment-grade efficiency benchmark (Phase 3).

Measures each architecture in the form it would be deployed in:
reparameterized/BN-fused (``timm.utils.reparameterize_model``: RepViT and
SHViT fuse every BatchNorm; MobileNetV4/V3 and ResNet18 have no structural
reparameterization), in eval mode.

Backends
    torch-gpu  PyTorch eager on CUDA, FP32 and FP16, CUDA-event timing
    torch-cpu  PyTorch eager on CPU, FP32
    onnx-cpu   ONNX Runtime CPU (full graph optimization: Conv+BN fusion for
               every model, so this is the architecture-fair comparison)

Per configuration it reports the median and IQR (p25-p75) of per-batch
latency over many runs after warm-up, per-image latency and throughput, plus
parameters and FLOPs (``torch.utils.flop_counter``; GFLOPs = 2 x GMACs).

GPU measurements are refused while the GPU is busy (e.g. a training run)
unless ``--force`` is passed, because shared-GPU latencies are not valid.

Usage:
    .venv\\Scripts\\python.exe -m src.benchmark
    .venv\\Scripts\\python.exe -m src.benchmark --skip_gpu      # CPU-only while training
"""

import argparse
import copy
import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from timm.utils import reparameterize_model
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.flop_counter import FlopCounterMode

from src.train_comparison import MODELS_CATALOG

# Single source of model identifiers: the training catalog.
MODEL_IDS = {key: entry["timm_id"] for key, entry in MODELS_CATALOG.items()}


class GpuBusyError(RuntimeError):
    """Raised when GPU latency would be measured on a GPU that is in use."""


def _count_batchnorm(model: nn.Module) -> int:
    return sum(isinstance(m, _BatchNorm) for m in model.modules())


@torch.inference_mode()
def build_deploy_model(model_key: str, num_classes: int = 2, reparameterize: bool = True,
                       checkpoint: Optional[Path] = None, img_size: int = 224) -> Tuple[nn.Module, Dict]:
    """Eval-mode model, reparameterized when the architecture supports it.

    Weights do not change latency, so ImageNet weights are not downloaded
    unless a fine-tuned ``checkpoint`` is given.
    """
    model = timm.create_model(MODEL_IDS[model_key], pretrained=False, num_classes=num_classes)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    bn_before = _count_batchnorm(model)
    info = {"model_key": model_key, "timm_id": MODEL_IDS[model_key], "batchnorm_before": bn_before,
            "params_before": sum(p.numel() for p in model.parameters())}
    if not reparameterize:
        info.update(reparameterized=False, batchnorm_after=bn_before, max_abs_diff=0.0,
                    params=info["params_before"])
        return model, info

    probe = torch.randn(2, 3, img_size, img_size, generator=torch.Generator().manual_seed(0))
    reference = model(probe)
    deployed = reparameterize_model(copy.deepcopy(model)).eval()
    diff = float((deployed(probe) - reference).abs().max())
    bn_after = _count_batchnorm(deployed)
    info.update(
        reparameterized=bn_after < bn_before,
        batchnorm_after=bn_after,
        max_abs_diff=diff,
        params=sum(p.numel() for p in deployed.parameters()),
    )
    if diff > 1e-3:
        raise RuntimeError(f"Reparameterization changed {model_key} outputs (max abs diff {diff:.2e})")
    return deployed, info


def count_flops(model: nn.Module, batch_size: int = 1, img_size: int = 224) -> int:
    """Total floating-point operations of one forward pass (2 per multiply-add)."""
    x = torch.randn(batch_size, 3, img_size, img_size)
    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), counter:
        model(x)
    return int(counter.get_total_flops())


def summarize_timings(times_ms: Sequence[float], batch_size: int) -> Dict[str, float]:
    """Median, IQR and derived per-image latency / throughput of batch timings."""
    t = np.asarray(times_ms, dtype=float)
    median = float(np.median(t))
    p25, p75 = (float(v) for v in np.percentile(t, [25, 75]))
    return {
        "n": int(len(t)),
        "median_ms": median,
        "p25_ms": p25,
        "p75_ms": p75,
        "iqr_ms": p75 - p25,
        "mean_ms": float(t.mean()),
        "p95_ms": float(np.percentile(t, 95)),
        "per_image_median_ms": median / batch_size,
        "throughput_img_s": batch_size / (median / 1000.0),
    }


@torch.inference_mode()
def time_torch(model: nn.Module, device: torch.device, batch_size: int, img_size: int = 224,
               warmup: int = 50, runs: int = 1000, dtype: torch.dtype = torch.float32) -> List[float]:
    """Per-batch latencies in ms (CUDA events on GPU, perf_counter on CPU)."""
    if dtype == torch.float16 and device.type != "cuda":
        raise ValueError("FP16 is only benchmarked on CUDA")
    model = copy.deepcopy(model).to(device=device, dtype=dtype).eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device, dtype=dtype)
    for _ in range(warmup):
        model(x)
    times: List[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        for _ in range(runs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    else:
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return times


def export_onnx(model: nn.Module, path: Path, img_size: int = 224, opset: int = 17) -> Path:
    """Export with a dynamic batch dimension (input ``input``, output ``logits``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = copy.deepcopy(model).cpu().float().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model, (dummy,), str(path), dynamo=False, opset_version=opset,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return path


def _ort_session(path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


@torch.inference_mode()
def onnx_max_abs_diff(model: nn.Module, path: Path, batch_size: int = 2, img_size: int = 224) -> float:
    """Largest absolute logit difference between ONNX Runtime and PyTorch."""
    x = torch.randn(batch_size, 3, img_size, img_size, generator=torch.Generator().manual_seed(1))
    ref = copy.deepcopy(model).cpu().float().eval()(x).numpy()
    out = _ort_session(path, threads=1).run(["logits"], {"input": x.numpy()})[0]
    return float(np.abs(out - ref).max())


def time_onnx(path: Path, batch_size: int, img_size: int = 224, warmup: int = 20,
              runs: int = 200, threads: int = 4) -> List[float]:
    """Per-batch ONNX Runtime CPU latencies in ms."""
    session = _ort_session(path, threads)
    x = np.random.default_rng(0).standard_normal((batch_size, 3, img_size, img_size)).astype(np.float32)
    feed = {"input": x}
    for _ in range(warmup):
        session.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def parse_gpu_utilization(nvidia_smi_output: str) -> List[int]:
    """Parse ``nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits``."""
    return [int(line.strip()) for line in nvidia_smi_output.splitlines() if line.strip()]


def query_gpu_utilization(samples: int = 5, interval_s: float = 0.5) -> List[int]:
    """Max utilization per GPU over a few samples; empty when nvidia-smi is unavailable."""
    peak: List[int] = []
    for _ in range(samples):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        values = parse_gpu_utilization(out)
        peak = values if not peak else [max(a, b) for a, b in zip(peak, values)]
        time.sleep(interval_s)
    return peak


def check_gpu_idle(utilization: Sequence[int], threshold: int = 10, force: bool = False) -> None:
    """Refuse GPU timing when any GPU is above ``threshold`` % utilization."""
    busy = [u for u in utilization if u > threshold]
    if busy and not force:
        raise GpuBusyError(f"GPU utilization {list(utilization)}% > {threshold}%: another process is using the GPU "
                           "(e.g. the Phase 2 grid). Wait for it to finish, use --skip_gpu, or --force.")


def _environment(cpu_threads: int) -> Dict:
    import onnxruntime as ort

    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "cpu_threads_used": cpu_threads,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "onnxruntime": ort.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Deployment-grade latency/FLOPs benchmark")
    parser.add_argument("--models", nargs="+", default=["mobilenetv4", "repvit", "shvit", "mobilenetv3", "resnet18"],
                        choices=list(MODEL_IDS))
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--gpu_runs", type=int, default=1000)
    parser.add_argument("--cpu_runs", type=int, default=200,
                        help="CPU runs at batch 1; batch > 1 uses max(20, cpu_runs // 10)")
    parser.add_argument("--cpu_threads", type=int, default=4, help="Threads for PyTorch CPU and ONNX Runtime")
    parser.add_argument("--skip_gpu", action="store_true")
    parser.add_argument("--skip_cpu", action="store_true")
    parser.add_argument("--skip_onnx", action="store_true")
    parser.add_argument("--force", action="store_true", help="Measure on a busy GPU (results not valid)")
    parser.add_argument("--output_dir", type=str, default="results/efficiency")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = torch.cuda.is_available() and not args.skip_gpu
    if use_gpu:
        check_gpu_idle(query_gpu_utilization(), force=args.force)
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(args.cpu_threads)
    cpu_runs = lambda b: args.cpu_runs if b == 1 else max(20, args.cpu_runs // 10)

    rows: List[Dict] = []
    models_info: Dict[str, Dict] = {}
    for key in args.models:
        model, info = build_deploy_model(key, img_size=args.img_size)
        info["gflops_b1"] = count_flops(model, 1, args.img_size) / 1e9
        models_info[key] = info
        print(f"\n[{key}] reparameterized={info['reparameterized']} BN {info['batchnorm_before']}->"
              f"{info['batchnorm_after']} params={info['params'] / 1e6:.2f}M GFLOPs={info['gflops_b1']:.3f}",
              flush=True)

        configs: List[Tuple[str, str, int]] = []
        if use_gpu:
            configs += [("torch-gpu", p, b) for p in ("fp32", "fp16") for b in args.batches]
        if not args.skip_cpu:
            configs += [("torch-cpu", "fp32", b) for b in args.batches]
        onnx_path = None
        if not args.skip_onnx:
            onnx_path = export_onnx(model, out_dir / "onnx" / f"{key}.onnx", args.img_size)
            info["onnx_max_abs_diff"] = onnx_max_abs_diff(model, onnx_path, 2, args.img_size)
            configs += [("onnx-cpu", "fp32", b) for b in args.batches]

        for backend, precision, batch in configs:
            if backend == "torch-gpu":
                times = time_torch(model, torch.device("cuda:0"), batch, args.img_size, args.warmup, args.gpu_runs,
                                   torch.float16 if precision == "fp16" else torch.float32)
            elif backend == "torch-cpu":
                times = time_torch(model, torch.device("cpu"), batch, args.img_size,
                                   min(args.warmup, 20), cpu_runs(batch))
            else:
                times = time_onnx(onnx_path, batch, args.img_size, min(args.warmup, 20), cpu_runs(batch),
                                  args.cpu_threads)
            stats = summarize_timings(times, batch)
            row = {"model_key": key, "backend": backend, "precision": precision, "batch": batch,
                   "params_m": info["params"] / 1e6, "gflops_per_image": info["gflops_b1"], **stats}
            rows.append(row)
            print(f"  {backend:<9} {precision} b={batch:<3} median {stats['median_ms']:8.3f} ms "
                  f"[IQR {stats['p25_ms']:.3f}-{stats['p75_ms']:.3f}] -> {stats['per_image_median_ms']:.3f} ms/img",
                  flush=True)

    report = {"environment": _environment(args.cpu_threads), "settings": vars(args), "models": models_info,
              "results": rows}
    (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out_dir / "benchmark.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {out_dir / 'benchmark.csv'}")


if __name__ == "__main__":
    main()
