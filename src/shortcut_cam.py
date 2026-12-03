"""Phase 5: image-content shortcut checks with Grad-CAM and background masking.

For each fold-0 T3 checkpoint (seed 42) and every test image:
  * head mask: Otsu-like intensity threshold, largest connected component,
    holes filled; burned-in text, rulers and the scanner bed fall outside it;
  * Grad-CAM on the last spatial feature map (timm ``forward_features``) for
    the predicted class, and the fraction of CAM mass inside the head mask,
    compared with the fraction of image area the head occupies;
  * re-evaluation with everything outside the head blanked to black. If the
    model relied on text overlays or borders, sensitivity drops.

Usage:
    .venv\\Scripts\\python.exe -m src.shortcut_cam
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.clinical import metadata_subgroup, sens_spec
from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.evaluate import compute_binary_test_metrics
from src.masking import apply_mask, head_mask
from src.splits import load_fold, splits_file_for_seed
from src.train_comparison import MODELS_CATALOG

NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def grad_cam(model: torch.nn.Module, x: torch.Tensor, target: int) -> np.ndarray:
    """Grad-CAM for one image on the last spatial feature map, normalized to [0, 1]."""
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        feats = model.forward_features(x)
        feats.retain_grad()
        logits = model.forward_head(feats)
        logits[0, target].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def cam_fraction_inside(cam: np.ndarray, mask: np.ndarray) -> float:
    total = float(cam.sum())
    return float(cam[mask].sum()) / total if total > 0 else 0.0


def _tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    return NORMALIZE(transforms.functional.to_tensor(image)).unsqueeze(0).to(device)


def _load_resized(path: Path, img_size: int) -> Image.Image:
    """Same decoding and resize as the training dataset."""
    with Image.open(path) as raw:
        return transforms.Resize((img_size, img_size))(raw.convert("RGB"))


def analyse_model(model_key: str, ckpt: Path, paths: List[Path], labels: np.ndarray, img_size: int,
                  device: torch.device, masked_input: bool = False) -> pd.DataFrame:
    """``masked_input``: the model was trained on masked images, so CAM and ``p`` use the masked input."""
    model = timm.create_model(MODELS_CATALOG[model_key]["timm_id"], pretrained=False, num_classes=2)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model = model.to(device).eval()
    rows = []
    for path, label in zip(paths, labels):
        image = _load_resized(path, img_size)
        mask = head_mask(np.asarray(image.convert("L")))
        x = _tensor(apply_mask(image, mask) if masked_input else image, device)
        with torch.inference_mode():
            p = float(torch.softmax(model(x), dim=1)[0, 1])
            p_masked = float(torch.softmax(model(_tensor(apply_mask(image, mask), device)), dim=1)[0, 1])
        cam = grad_cam(model, x, int(p >= 0.5))
        rows.append({"model_key": model_key, "path": str(path), "label": int(label), "p": p, "p_masked": p_masked,
                     "head_area_fraction": float(mask.mean()), "cam_inside_head": cam_fraction_inside(cam, mask)})
    return pd.DataFrame(rows)


def overlay_figure(model_keys: List[str], ckpt_dir: Path, examples: List[Path], img_size: int,
                   device: torch.device, out_path: Path, masked_input: bool = False,
                   panel_in: float = 2.2, fontsize: float = 7, names: dict = None, dpi: int = 160) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(examples), len(model_keys) + 1,
                             figsize=(panel_in * (len(model_keys) + 1), panel_in * len(examples)))
    names = names or {}
    models = {}
    for m in model_keys:
        net = timm.create_model(MODELS_CATALOG[m]["timm_id"], pretrained=False, num_classes=2)
        net.load_state_dict(torch.load(ckpt_dir / f"best_{m}.pt", map_location="cpu"))
        models[m] = net.to(device).eval()
    for i, path in enumerate(examples):
        image = _load_resized(path, img_size)
        mask = head_mask(np.asarray(image.convert("L")))
        if masked_input:
            image = apply_mask(image, mask)
        axes[i, 0].imshow(image)
        axes[i, 0].contour(mask, levels=[0.5], colors="lime", linewidths=0.6)
        axes[i, 0].set_title(re.split(r"[\\/]", str(path))[-2], fontsize=fontsize)
        for j, m in enumerate(model_keys, start=1):
            x = _tensor(image, device)
            with torch.inference_mode():
                p = float(torch.softmax(models[m](x), dim=1)[0, 1])
            cam = grad_cam(models[m], x, int(p >= 0.5))
            axes[i, j].imshow(image)
            axes[i, j].imshow(cam, cmap="jet", alpha=0.45)
            axes[i, j].set_title(f"{names.get(m, m)} P(T)={p:.2f}", fontsize=fontsize)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def summarize(cams: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    group_of = {r["path"]: metadata_subgroup(r) for r in meta.to_dict("records")}
    cams = cams.assign(subgroup=[group_of["/".join(re.split(r"[\\/]", p)[-2:])] for p in cams.path])
    groups = [((m, "all"), g) for m, g in cams.groupby("model_key")]
    groups += [((m, s), g) for (m, s), g in cams.groupby(["model_key", "subgroup"])]
    rows = []
    for (m, s), g in groups:
        y = g.label.to_numpy()
        orig, masked = sens_spec(y, g.p.to_numpy(), 0.5), sens_spec(y, g.p_masked.to_numpy(), 0.5)
        rows.append({"model_key": m, "subgroup": s, "n": len(g), "n_tumor": int(y.sum()),
                     "cam_inside_head": g.cam_inside_head.mean(), "head_area_fraction": g.head_area_fraction.mean(),
                     "sens": orig["sensitivity"], "sens_masked": masked["sensitivity"],
                     "spec": orig["specificity"], "spec_masked": masked["specificity"]})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM and background-masking shortcut checks")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--ckpt_dir", type=str, default="results/phase5/group_cv/seed42/t3_full/fold0/checkpoints")
    parser.add_argument("--models", nargs="+", default=["mobilenetv4", "repvit", "shvit"])
    parser.add_argument("--output_dir", type=str, default="results/clinical")
    parser.add_argument("--metadata", type=str, default="results/clinical/metadata.csv",
                        help="Written by src.clinical")
    parser.add_argument("--masked_input", action="store_true",
                        help="Checkpoints trained with data.mask_background: feed masked images")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg["data"]["dataset_dir"])
    img_size = int(cfg["data"]["img_size"])
    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(args.ckpt_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fold = load_fold(splits_file_for_seed(resolve_path(cfg["splits"]["output_dir"]), args.seed), args.fold, data_dir)
    paths, labels = fold["test"]

    frames = []
    for m in args.models:
        df = analyse_model(m, ckpt_dir / f"best_{m}.pt", paths, labels, img_size, device, args.masked_input)
        metrics = compute_binary_test_metrics(df.label.to_numpy(), (df.p >= 0.5).astype(int), df.p.to_numpy())
        print(f"{m}: F1 {metrics['f1_score']:.4f} | CAM inside head {df.cam_inside_head.mean():.3f} "
              f"(head area {df.head_area_fraction.mean():.3f})", flush=True)
        frames.append(df)
    cams = pd.concat(frames, ignore_index=True)
    cams.to_csv(out_dir / "gradcam_per_image.csv", index=False)
    meta = pd.read_csv(resolve_path(args.metadata))
    summary = summarize(cams, meta)
    summary.to_csv(out_dir / "gradcam_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Examples: tumor images from the minority 512x512 PNG source and the main 640x640 JPEG source.
    first = cams[cams.model_key == args.models[0]]
    first = first.assign(rel=["/".join(re.split(r"[\\/]", p)[-2:]) for p in first.path])
    sub = {r["path"]: metadata_subgroup(r) for r in meta.to_dict("records")}
    first = first.assign(subgroup=[sub[r] for r in first.rel])
    picks = []
    for s, lab in (("512x512 png", 1), ("512x512 png", 0), ("640x640 jpg", 1), ("640x640 jpg", 0)):
        picks += list(first[(first.subgroup == s) & (first.label == lab)].path.head(2))
    overlay_figure(args.models, ckpt_dir, [Path(p) for p in picks], img_size, device, out_dir / "gradcam_examples.png",
                   args.masked_input)
    print(f"Wrote Grad-CAM outputs to {out_dir}")


if __name__ == "__main__":
    main()
