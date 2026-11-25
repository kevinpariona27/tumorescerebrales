"""Phase 3 tests: deployment models, FLOPs, timing statistics and ONNX parity (CPU only)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.benchmark import (
    GpuBusyError,
    build_deploy_model,
    check_gpu_idle,
    count_flops,
    export_onnx,
    onnx_max_abs_diff,
    parse_gpu_utilization,
    summarize_timings,
    time_onnx,
    time_torch,
)


class TimingStatsTests(unittest.TestCase):
    def test_median_iqr_and_throughput(self):
        times = np.arange(1, 101, dtype=float)  # 1..100 ms
        s = summarize_timings(times, batch_size=4)
        self.assertEqual(s["n"], 100)
        self.assertAlmostEqual(s["median_ms"], 50.5)
        self.assertAlmostEqual(s["p25_ms"], np.percentile(times, 25))
        self.assertAlmostEqual(s["p75_ms"], np.percentile(times, 75))
        self.assertAlmostEqual(s["iqr_ms"], s["p75_ms"] - s["p25_ms"])
        self.assertAlmostEqual(s["per_image_median_ms"], 50.5 / 4)
        self.assertAlmostEqual(s["throughput_img_s"], 4 / 0.0505, places=3)


class DeployModelTests(unittest.TestCase):
    def test_repvit_is_reparameterized_without_changing_outputs(self):
        model, info = build_deploy_model("repvit")
        self.assertTrue(info["reparameterized"])
        self.assertGreater(info["batchnorm_before"], 0)
        self.assertEqual(info["batchnorm_after"], 0)
        self.assertLess(info["max_abs_diff"], 1e-4)
        self.assertFalse(model.training)

    def test_models_without_reparameterization_are_unchanged(self):
        _, info = build_deploy_model("mobilenetv4")
        self.assertFalse(info["reparameterized"])
        self.assertEqual(info["batchnorm_before"], info["batchnorm_after"])
        self.assertEqual(info["max_abs_diff"], 0.0)


class FlopsTests(unittest.TestCase):
    def test_resnet18_flops_match_known_value_and_scale_with_batch(self):
        model, _ = build_deploy_model("resnet18", reparameterize=False)
        one = count_flops(model, batch_size=1, img_size=224)
        two = count_flops(model, batch_size=2, img_size=224)
        self.assertTrue(3.0e9 < one < 4.2e9, one)  # ResNet18 ~1.8 GMACs = ~3.6 GFLOPs
        self.assertEqual(two, 2 * one)


class TimingTests(unittest.TestCase):
    def test_time_torch_on_cpu_returns_one_time_per_run(self):
        model, _ = build_deploy_model("resnet18", reparameterize=False)
        times = time_torch(model, torch.device("cpu"), batch_size=2, img_size=64, warmup=1, runs=4)
        self.assertEqual(len(times), 4)
        self.assertTrue(all(t > 0 for t in times))

    def test_fp16_is_rejected_on_cpu(self):
        model, _ = build_deploy_model("resnet18", reparameterize=False)
        with self.assertRaises(ValueError):
            time_torch(model, torch.device("cpu"), batch_size=1, img_size=64, warmup=0, runs=1, dtype=torch.float16)


class OnnxTests(unittest.TestCase):
    def test_reparameterized_repvit_exports_with_dynamic_batch_and_matches_torch(self):
        model, _ = build_deploy_model("repvit")
        with tempfile.TemporaryDirectory() as tmp:
            path = export_onnx(model, Path(tmp) / "repvit.onnx", img_size=224)
            self.assertTrue(path.is_file())
            self.assertLess(onnx_max_abs_diff(model, path, batch_size=2, img_size=224), 1e-3)
            times = time_onnx(path, batch_size=2, img_size=224, warmup=1, runs=3, threads=2)
            self.assertEqual(len(times), 3)


class GpuGuardTests(unittest.TestCase):
    def test_parse_nvidia_smi_utilization(self):
        self.assertEqual(parse_gpu_utilization("35\n 0 \n"), [35, 0])
        self.assertEqual(parse_gpu_utilization(""), [])

    def test_busy_gpu_is_refused_unless_forced(self):
        with self.assertRaises(GpuBusyError):
            check_gpu_idle([97], threshold=10)
        check_gpu_idle([97], threshold=10, force=True)
        check_gpu_idle([3], threshold=10)


if __name__ == "__main__":
    unittest.main()
