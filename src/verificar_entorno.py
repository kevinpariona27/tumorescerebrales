"""Verify CUDA and synthetic inference without reading data or downloading weights."""

import gc
import json
import platform
import sys
from importlib.metadata import version

MODEL_IDS = (
    "mobilenetv4_conv_small.e2400_r224_in1k",
    "repvit_m1.dist_in1k",
    "shvit_s1.in1k",
)
PACKAGES = (
    "torch", "torchvision", "timm", "numpy", "pandas", "Pillow",
    "matplotlib", "scikit-learn", "jupyterlab", "ipykernel", "tqdm",
)


def verify_environment():
    """Return observed checks; raise on missing CUDA or invalid model outputs."""
    import torch
    import torchvision
    import timm

    report = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "models": [],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not report["cuda_available"]:
        raise RuntimeError("CUDA is required; CPU fallback is disabled.")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    report["gpu_name"] = properties.name
    report["gpu_total_bytes"] = properties.total_memory
    print(f"GPU: {properties.name}; VRAM: {properties.total_memory / 2**20:.0f} MiB")
    x = torch.ones(2, 2, device=device)
    product = x @ x
    assert bool(torch.isfinite(product).all()), "Non-finite CUDA multiplication"
    assert torch.equal(product, torch.full_like(product, 2)), "Invalid CUDA multiplication"
    torch.cuda.synchronize(device)
    report["tensor_check"] = product.cpu().tolist()
    del x, product

    for model_id in MODEL_IDS:
        model = inputs = outputs = None
        try:
            model = timm.create_model(model_id, pretrained=False, num_classes=2)
            model = model.to(device).eval()
            with torch.inference_mode():
                inputs = torch.randn(2, 3, 224, 224, device=device)
                outputs = model(inputs)
                assert tuple(outputs.shape) == (2, 2), f"Invalid shape: {model_id}"
                assert bool(torch.isfinite(outputs).all()), f"Non-finite output: {model_id}"
            torch.cuda.synchronize(device)
            result = {
                "id": model_id, "shape": list(outputs.shape),
                "finite": True, "device": str(outputs.device), "pretrained": False,
            }
        finally:
            del outputs, inputs, model
            gc.collect()
            torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        result["free_bytes_after_cleanup"] = free
        result["total_bytes"] = total
        report["models"].append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    print("Verificacion completada: CUDA y tres inferencias sinteticas; no es un benchmark.")
    return report


if __name__ == "__main__":
    verify_environment()
