"""Prepare external head CT (Sun Yat-sen paired CT-MRI, CQ500 normals) as 2D slices.

Each volume becomes axial PNG slices that look like the Kaggle training images:
radiological orientation (anterior up, patient right on image left), 5 mm slabs
(mean HU), brain window (L40/W80) to 8-bit RGB. Only slices with brain
parenchyma are kept. Labels are patient-level; the manifest records them.

Usage:
    .venv\\Scripts\\python.exe -m src.external --sysu_dir D:/datasets/external/sysu_ct_mri ^
        --cq500_dir D:/datasets/external/cq500 --output_dir D:/datasets/external/prepared
"""

import argparse
import gzip
import io
import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src.masking import head_mask

WINDOW_LEVEL, WINDOW_WIDTH = 40.0, 80.0
SLAB_MM = 5.0
PARENCHYMA_HU = (15.0, 50.0)
MIN_BRAIN_FRACTION = 0.25  # of the slice with the most parenchyma
CROP_MARGIN = 0.08
MAX_GANTRY_TILT_DEG = 30.0

SYSU_GROUPS = {"pituitary-tumor": 1, "meningioma": 1, "vestibular-schwannoma": 1, "cerebrovascular-disease": 0}
CQ500_EXCLUDE = re.compile(r"BONE|POST|\bC\b|C THIN|CONTRAST(?<!PRE CONTRAST)|I To S", re.IGNORECASE)


# --- volume -> slices -------------------------------------------------------

def slabs(volume: np.ndarray, spacing_z: float, slab_mm: float = SLAB_MM) -> Tuple[np.ndarray, np.ndarray]:
    """Average consecutive axial slices into slabs of about ``slab_mm``.

    ``volume`` is (z, rows, cols) in HU. Returns (slabs, z centre in mm).
    """
    k = max(1, int(round(slab_mm / spacing_z)))
    n = volume.shape[0] // k
    if n == 0:
        return volume.mean(axis=0, keepdims=True), np.array([0.0])
    out = volume[: n * k].reshape(n, k, *volume.shape[1:]).mean(axis=1)
    centres = (np.arange(n) * k + (k - 1) / 2) * spacing_z
    return out, centres


def window_to_uint8(hu: np.ndarray, level: float = WINDOW_LEVEL, width: float = WINDOW_WIDTH) -> np.ndarray:
    lo = level - width / 2
    return (np.clip((hu - lo) / width, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def brain_fraction(hu_slice: np.ndarray) -> float:
    lo, hi = PARENCHYMA_HU
    return float(((hu_slice >= lo) & (hu_slice <= hi)).mean())


def select_slices(fractions: np.ndarray, min_fraction: float = MIN_BRAIN_FRACTION) -> np.ndarray:
    """Indices of slices whose parenchyma area is at least ``min_fraction`` of the largest."""
    fractions = np.asarray(fractions, dtype=float)
    if fractions.size == 0 or fractions.max() <= 0:
        return np.array([], dtype=int)
    return np.flatnonzero(fractions >= min_fraction * fractions.max())


# --- readers ----------------------------------------------------------------

def nifti_to_radiological(data: np.ndarray, affine: np.ndarray) -> Tuple[np.ndarray, float]:
    """(z, rows, cols) volume, anterior up and patient right on image left, plus z spacing."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine))
    vol = np.asarray(img.dataobj, dtype=np.float32)  # RAS+: indices grow towards Right, Anterior, Superior
    # Display: row 0 = most anterior (flip y), column 0 = patient right (flip x), then (z, y, x).
    vol = vol[::-1, ::-1, :].transpose(2, 1, 0)
    return np.ascontiguousarray(vol), float(img.header.get_zooms()[2])


def read_nifti_bytes(raw: bytes) -> Tuple[np.ndarray, float]:
    import nibabel as nib

    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    img = nib.Nifti1Image.from_bytes(raw)
    return nifti_to_radiological(img.get_fdata(dtype=np.float32), img.affine)


def dicom_series_to_volume(datasets: List, max_tilt_deg: float = MAX_GANTRY_TILT_DEG) -> Tuple[np.ndarray, float]:
    """Axial DICOM slices (LPS) to an HU volume sorted inferior to superior.

    Rows must run patient right to left and columns anterior to posterior,
    as in a standard axial display; a gantry tilt (rotation about the
    left-right axis) up to ``max_tilt_deg`` is accepted, since the slices
    stay parallel. Slices are sorted along the slice normal.
    """
    orient = np.asarray(datasets[0].ImageOrientationPatient, dtype=float)
    row_dir, col_dir = orient[:3], orient[3:]
    tilt = np.degrees(np.arccos(np.clip(col_dir[1], -1.0, 1.0)))
    if row_dir[0] < 0.99 or tilt > max_tilt_deg:
        raise ValueError(f"non-axial orientation {np.round(orient, 2).tolist()}")
    normal = np.cross(row_dir, col_dir)
    pos = np.array([float(np.dot(np.asarray(d.ImagePositionPatient, dtype=float), normal)) for d in datasets])
    if normal[2] < 0:
        pos = -pos  # inferior to superior
    order = np.argsort(pos)
    datasets, pos = [datasets[i] for i in order], pos[order]
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
                    + float(getattr(d, "RescaleIntercept", 0)) for d in datasets])
    spacing = float(np.median(np.diff(pos))) if len(pos) > 1 else float(getattr(datasets[0], "SliceThickness", SLAB_MM))
    return vol, spacing


def choose_cq500_series(series: Dict[str, int]) -> Optional[str]:
    """Plain soft-tissue series with the most slices; bone, contrast and post-contrast are skipped."""
    plain = {name: n for name, n in series.items() if not CQ500_EXCLUDE.search(name)}
    return max(plain, key=lambda k: (plain[k], k)) if plain else None


def read_cq500_zip(path: Path) -> Tuple[np.ndarray, float, str]:
    import pydicom

    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".dcm")]
        by_series: Dict[str, List[str]] = {}
        for n in names:
            by_series.setdefault(n.split("/")[-2], []).append(n)
        chosen = choose_cq500_series({k: len(v) for k, v in by_series.items()})
        if chosen is None:
            raise ValueError("no plain series")
        datasets = [pydicom.dcmread(io.BytesIO(z.read(n))) for n in by_series[chosen]]
    vol, spacing = dicom_series_to_volume(datasets)
    return vol, spacing, chosen


# --- export -----------------------------------------------------------------

def head_crop_box(gray: np.ndarray, margin: float = CROP_MARGIN) -> Optional[Tuple[int, int, int]]:
    """(top, left, size) of the square around the head mask, or None when no head is found."""
    mask = head_mask(gray)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    cy, cx = (rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2
    half = max(rows[-1] - rows[0], cols[-1] - cols[0]) / 2 * (1 + margin) + 1
    return int(round(cy - half)), int(round(cx - half)), int(round(2 * half))


def crop_to_head(gray: np.ndarray, margin: float = CROP_MARGIN) -> np.ndarray:
    """Square crop around the head mask with a relative margin, zero-padded at the borders.

    Normalizes the field of view, which differs between scanners (the Kaggle
    images are mostly framed tightly around the head).
    """
    return apply_crop(gray, head_crop_box(gray, margin))


def apply_crop(gray: np.ndarray, box: Optional[Tuple[int, int, int]]) -> np.ndarray:
    """Cut ``box`` from ``gray`` (zero-padded outside); ``None`` returns the image unchanged."""
    if box is None:
        return gray
    top, left, size = box
    out = np.zeros((size, size), dtype=gray.dtype)
    src_r0, src_c0 = max(top, 0), max(left, 0)
    src_r1, src_c1 = min(top + size, gray.shape[0]), min(left + size, gray.shape[1])
    out[src_r0 - top:src_r1 - top, src_c0 - left:src_c1 - left] = gray[src_r0:src_r1, src_c0:src_c1]
    return out


def volume_to_slices(vol: np.ndarray, spacing_z: float) -> List[Dict]:
    """Selected slabs as uint8 RGB arrays with their metadata."""
    slab_vol, centres = slabs(vol, spacing_z)
    fractions = np.array([brain_fraction(s) for s in slab_vol])
    out = []
    for i in select_slices(fractions):
        gray = crop_to_head(window_to_uint8(slab_vol[i]))
        out.append({"slab": int(i), "z_mm": float(centres[i]), "brain_fraction": float(fractions[i]),
                    "image": np.stack([gray] * 3, axis=-1)})
    return out


def export_patient(slices: Iterable[Dict], out_dir: Path, meta: Dict) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in slices:
        path = out_dir / f"slab_{s['slab']:03d}.png"
        Image.fromarray(s["image"]).save(path)
        rows.append({**meta, "slab": s["slab"], "z_mm": s["z_mm"], "brain_fraction": s["brain_fraction"],
                     "path": str(path)})
    return rows


def prepare_sysu(sysu_dir: Path, out_root: Path) -> List[Dict]:
    rows = []
    for group, label in SYSU_GROUPS.items():
        zpath = sysu_dir / f"{group}.zip"
        if not zpath.is_file():
            print(f"missing {zpath}, skipped", flush=True)
            continue
        with zipfile.ZipFile(zpath) as z:
            members = sorted(n for n in z.namelist() if n.endswith("/CT-BRAIN.nii.gz") and "__MACOSX" not in n)
            for n in members:
                patient = n.split("/")[-2]
                vol, dz = read_nifti_bytes(z.read(n))
                meta = {"source": "sysu", "group": group, "patient": f"{group}/{patient}", "label": label,
                        "series": "CT-BRAIN"}
                rows += export_patient(volume_to_slices(vol, dz), out_root / "sysu" / group / patient, meta)
                print(f"sysu {group}/{patient}: {vol.shape}, dz {dz:.2f}", flush=True)
    return rows


def cq500_negatives(reads: pd.DataFrame) -> List[str]:
    """Scans that all 3 readers marked negative for every finding."""
    findings = reads.drop(columns=["name", "Category"])
    return reads.loc[findings.sum(axis=1) == 0, "name"].tolist()


def prepare_cq500(cq500_dir: Path, out_root: Path) -> List[Dict]:
    rows = []
    for name in cq500_negatives(pd.read_csv(cq500_dir / "qure.headct.study" / "reads.csv")):
        zpath = cq500_dir / "qure.headct.study" / f"{name}.zip"
        try:
            vol, dz, series = read_cq500_zip(zpath)
        except Exception as exc:  # documented in the manifest log, never silently dropped
            print(f"cq500 {name}: skipped ({exc})", flush=True)
            continue
        meta = {"source": "cq500", "group": "cq500-normal", "patient": name, "label": 0, "series": series}
        rows += export_patient(volume_to_slices(vol, dz), out_root / "cq500" / name, meta)
        print(f"cq500 {name}: {series} {vol.shape}, dz {dz:.2f}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare external CT volumes as 2D slices")
    parser.add_argument("--sysu_dir", type=str, default="D:/datasets/external/sysu_ct_mri")
    parser.add_argument("--cq500_dir", type=str, default="D:/datasets/external/cq500")
    parser.add_argument("--output_dir", type=str, default="D:/datasets/external/prepared")
    parser.add_argument("--sources", nargs="+", default=["sysu", "cq500"], choices=["sysu", "cq500"])
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    rows = []
    if "sysu" in args.sources:
        rows += prepare_sysu(Path(args.sysu_dir), out_root)
    if "cq500" in args.sources:
        rows += prepare_cq500(Path(args.cq500_dir), out_root)
    manifest = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / f"manifest_{'_'.join(args.sources)}.csv"
    manifest.to_csv(manifest_path, index=False)
    print(manifest.groupby(["source", "group"]).agg(patients=("patient", "nunique"), slices=("path", "size")))
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
