"""Where does the external linear probe look? (odd/tasks/reviewer-round2.md, S4)

The probe of ``src.domain_shift`` is a logistic regression on the pooled
features of a frozen encoder. Here it is refitted on every Sun Yat-sen slice
and folded into the encoder as a linear head, so Grad-CAM can be taken on the
probe logit itself. For the 3 highest-scoring slices of every patient (the
slices that make the patient score), the CAM mass is split into bone, the
intracranial region enclosed by the skull, other head tissue (scalp,
skull-base soft tissue) and the blacked-out background. Slices are in the 40/80 HU brain window, so bone is
saturated (>= 250).

Usage:
    .venv\\Scripts\\python.exe -m src.probe_cam --encoder imagenet --model repvit --figure
"""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from sklearn.pipeline import Pipeline

from src.config import resolve_path
from src.domain_shift import _choose_c, _encoder, _logreg, encoder_transform
from src.masking import apply_mask, head_mask
from src.shortcut_cam import _load_resized, grad_cam

BONE_LEVEL = 250
TOP_K = 3


class ProbeNet(torch.nn.Module):
    """Frozen encoder followed by a fitted ``StandardScaler`` + ``LogisticRegression`` pipeline.

    Logits are ``[0, z]`` with ``z`` the pipeline's decision function, so the softmax of class 1 is the probe's
    probability and its logit is ``z``.
    ``forward_features``/``forward_head`` follow timm, which is what ``grad_cam`` needs.
    """

    def __init__(self, encoder: torch.nn.Module, pipeline: Pipeline):
        super().__init__()
        scaler, logreg = pipeline.named_steps["scaler"], pipeline.named_steps["logreg"]
        coef = logreg.coef_[0] / scaler.scale_
        self.encoder = encoder
        self.register_buffer("w", torch.tensor(coef, dtype=torch.float32))
        self.register_buffer("b", torch.tensor(float(logreg.intercept_[0] - coef @ scaler.mean_), dtype=torch.float32))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.forward_features(x)

    def forward_head(self, feats: torch.Tensor) -> torch.Tensor:
        z = self.encoder.forward_head(feats) @ self.w + self.b
        return torch.stack([torch.zeros_like(z), z], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


def tissue_masks(gray: np.ndarray, bone_level: int = BONE_LEVEL) -> Dict[str, np.ndarray]:
    """Head, bone (saturated in the brain window) and the region the skull encloses."""
    head = head_mask(gray)
    bone = head & (gray >= bone_level)
    closed = ndimage.binary_closing(bone, iterations=3)
    intracranial = ndimage.binary_fill_holes(closed) & ~closed & head
    return {"head": head, "bone": bone, "intracranial": intracranial}


def cam_fractions(cam: np.ndarray, masks: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Share of CAM mass and of image area in bone, intracranial region, other head tissue and background."""
    regions = {"bone": masks["bone"], "intracranial": masks["intracranial"],
               "other_head": masks["head"] & ~masks["bone"] & ~masks["intracranial"], "outside_head": ~masks["head"]}
    total = float(cam.sum()) or 1.0
    out = {f"cam_{k}": float(cam[m].sum()) / total for k, m in regions.items()}
    out.update({f"area_{k}": float(m.mean()) for k, m in regions.items()})
    return out


def fit_probe(kind: str, model_key: str, images: pd.DataFrame, feature_dir: Path, seed: int = 0):
    """Probe on every SYSU slice, with C picked by the same inner grouped CV as ``external_probe``."""
    data = np.load(feature_dir / f"{kind}_{model_key}.npz", allow_pickle=False)
    feats = pd.DataFrame(data["features"], index=data["paths"].astype(str))
    sysu = images[images.source == "sysu"].reset_index(drop=True)
    X = feats.loc[sysu.path.astype(str)].to_numpy()
    y, groups = sysu.label.to_numpy(), sysu.patient.to_numpy()
    c = _choose_c(X, y, groups, (1e-4, 1e-3, 1e-2, 1e-1, 1.0), seed)
    pipe = _logreg(c).fit(X, y)
    return pipe, sysu.assign(p=pipe.predict_proba(X)[:, 1]), c


def analyse(kind: str, model_key: str, images: pd.DataFrame, feature_dir: Path, device: torch.device,
            img_size: int = 224, top_k: int = TOP_K):
    pipe, sysu, c = fit_probe(kind, model_key, images, feature_dir)
    net = ProbeNet(_encoder(kind, model_key), pipe).to(device).eval()
    tf = encoder_transform(kind, img_size)
    top = sysu.sort_values("p", ascending=False).groupby("patient", sort=False).head(top_k)
    rows, cams = [], {}
    for r in top.itertuples():
        image = _load_resized(Path(r.path), img_size)
        gray = np.asarray(image.convert("L"))
        image = apply_mask(image, head_mask(gray))
        x = tf(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            p_tensor = float(torch.softmax(net(x), dim=1)[0, 1])
        cam = grad_cam(net, x, 1)
        cams[r.path] = (np.asarray(image), cam)
        rows.append({"path": r.path, "patient": r.patient, "group": r.group, "label": r.label, "p": r.p,
                     "p_from_image": p_tensor, **cam_fractions(cam, tissue_masks(gray))})
    return pd.DataFrame(rows), cams, c


SKULL_BASE_TUMORS = ("pituitary-tumor", "vestibular-schwannoma")


def relative_position(slices: pd.DataFrame, images: pd.DataFrame) -> pd.DataFrame:
    """Adds ``rel_position``: 0 = most inferior and 1 = most superior slice of the patient's selected stack."""
    rng = images.groupby("patient").slab.agg(["min", "max"])
    out = slices.merge(images[["path", "slab"]], on="path", how="left").join(rng, on="patient")
    span = (out["max"] - out["min"]).where(lambda s: s > 0)
    out["rel_position"] = ((out.slab - out["min"]) / span).fillna(0.5)
    return out.drop(columns=["min", "max"])


def figure(slices: pd.DataFrame, cams: Dict, out_path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.paper_figures import style

    style()
    names = {"pituitary-tumor": "Hipofisario", "meningioma": "Meningioma", "vestibular-schwannoma": "Schwannoma",
             "cerebrovascular-disease": "Cerebrovascular"}
    best = slices.sort_values("p", ascending=False).drop_duplicates("patient")
    picks = pd.concat([best[best.group == g].head(n) for g, n in
                       (("pituitary-tumor", 1), ("meningioma", 1), ("vestibular-schwannoma", 1),
                        ("cerebrovascular-disease", 1))])
    fig, axes = plt.subplots(2, len(picks), figsize=(1.1 * len(picks), 2.5))
    for j, r in enumerate(picks.itertuples()):
        image, cam = cams[r.path]
        axes[0, j].imshow(image)
        axes[0, j].set_title(f"{names[r.group]}\np = {r.p:.2f}", fontsize=8)
        axes[1, j].imshow(image)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", default="imagenet", choices=["imagenet", "kaggle"])
    parser.add_argument("--model", default="repvit")
    parser.add_argument("--feature_dir", default="results/domain_shift/features")
    parser.add_argument("--images", default="results/domain_shift/images.csv")
    parser.add_argument("--output_dir", default="results/robustness/probe_cam")
    parser.add_argument("--figure", action="store_true", help="Also write latex_simbig/figures/probe_cam.png")
    args = parser.parse_args()

    out_dir = resolve_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = pd.read_csv(resolve_path(args.images))
    slices, cams, c = analyse(args.encoder, args.model, images, resolve_path(args.feature_dir), device)
    tag = f"{args.encoder}_{args.model}"
    slices = relative_position(slices, images[images.source == "sysu"])
    slices.to_csv(out_dir / f"{tag}_slices.csv", index=False)
    base = slices[slices.group.isin(SKULL_BASE_TUMORS)]
    print(f"skull-base tumors ({base.patient.nunique()} patients): {(base.rel_position > 0.5).mean():.3f} of their "
          f"top-{TOP_K} slices lie in the upper half of the stack; "
          f"{base.groupby('patient').rel_position.max().gt(0.5).mean():.3f} of patients have at least one there")
    cols = [f"{q}_{k}" for q in ("cam", "area") for k in ("bone", "intracranial", "other_head", "outside_head")]
    summary = slices.groupby("group")[cols + ["p"]].mean()
    summary.loc["all tumors"] = slices[slices.label == 1][cols + ["p"]].mean()
    summary.to_csv(out_dir / f"{tag}_summary.csv")
    print(f"{tag}: C={c}, max |p - p_from_image| = {(slices.p - slices.p_from_image).abs().max():.4f}")
    print(summary.round(3).to_string())
    if args.figure:
        figure(slices, cams, resolve_path("latex_simbig/figures/probe_cam.png"), "")


if __name__ == "__main__":
    main()
