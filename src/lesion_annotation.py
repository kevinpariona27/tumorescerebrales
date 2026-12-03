"""Annotation page for the tumor slices of the Sun Yat-sen cohort (odd/tasks/reviewer-round3.md, S3).

The cohort ships each patient's contrast-enhanced T1 MRI (CE-T1W) already resampled onto the CT grid (same shape
and affine). Each CT slab used by the external evaluation is shown next to the matching MRI slab, cut with the same
5 mm slabs and the same head crop, so the annotator can mark, slice by slice, where the tumor is on MRI and whether
it is also visible on CT. Model scores are never shown.

Usage:
    .venv\\Scripts\\python.exe -m src.lesion_annotation build
    (open results/lesion_annotation/index.html, annotate, press Export, save the file as
     annotations/sysu_lesion_slabs.json)
"""

import argparse
import gzip
import json
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src import external as ex
from src.config import resolve_path

TUMOR_GROUPS = ("pituitary-tumor", "meningioma", "vestibular-schwannoma")
MARGIN_SLABS = 3
THUMB_PX = 320
NO_LESION, LESION, LESION_CT_VISIBLE = 0, 1, 2  # click cycle on the page, in this order
STATES = {NO_LESION: "none", LESION: "lesion", LESION_CT_VISIBLE: "lesion_ct_visible"}


def volume_window(vol: np.ndarray, q: Tuple[float, float] = (1.0, 99.5)) -> Tuple[float, float]:
    """Intensity window of an MRI volume from the percentiles of its non-zero voxels."""
    values = vol[vol > 0]
    if values.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(values, q)
    return float(lo), float(max(hi, lo + 1e-6))


def mri_to_uint8(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip((img - lo) / (hi - lo), 0.0, 1.0) * 255.0).round().astype(np.uint8)


def paired_slabs(ct: np.ndarray, mr: np.ndarray, spacing_z: float, margin: int = MARGIN_SLABS) -> List[Dict]:
    """CT and MRI slabs over the evaluated range plus ``margin`` neighbours on each side.

    Slabs, slab selection and head crop are those of ``src.external.volume_to_slices``; the MRI slab gets the
    crop box of its CT slab. ``evaluated`` marks the slabs the models scored.
    """
    if ct.shape != mr.shape:
        raise ValueError(f"CT {ct.shape} and MRI {mr.shape} are not on the same grid")
    ct_slabs, centres = ex.slabs(ct, spacing_z)
    mr_slabs, _ = ex.slabs(mr, spacing_z)
    selected = set(ex.select_slices([ex.brain_fraction(s) for s in ct_slabs]).tolist())
    if not selected:
        return []
    lo, hi = volume_window(mr_slabs)
    first, last = max(min(selected) - margin, 0), min(max(selected) + margin, len(ct_slabs) - 1)
    out = []
    for i in range(first, last + 1):
        ct_gray = ex.window_to_uint8(ct_slabs[i])
        box = ex.head_crop_box(ct_gray)
        out.append({"slab": i, "z_mm": float(centres[i]), "evaluated": i in selected,
                    "ct": ex.apply_crop(ct_gray, box), "mr": ex.apply_crop(mri_to_uint8(mr_slabs[i], lo, hi), box)})
    return out


def same_grid(a, b, atol: float = 1e-3) -> bool:
    """True when two NIfTI images sample the same voxels once reoriented to RAS (axis flips allowed)."""
    import nibabel as nib

    ca, cb = nib.as_closest_canonical(a), nib.as_closest_canonical(b)
    return ca.shape[:3] == cb.shape[:3] and np.allclose(ca.affine, cb.affine, atol=atol)


def _read_pair(z: zipfile.ZipFile, group: str, patient: str) -> Tuple[np.ndarray, np.ndarray, float]:
    import nibabel as nib

    imgs = {}
    for name in ("CT-BRAIN", "CE-T1W"):
        imgs[name] = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(f"{group}/{patient}/{name}.nii.gz")))
    ct, mr = imgs["CT-BRAIN"], imgs["CE-T1W"]
    if not same_grid(ct, mr):
        raise ValueError(f"{group}/{patient}: CT and CE-T1W are not on the same grid")
    ct_vol, dz = ex.nifti_to_radiological(ct.get_fdata(dtype=np.float32), ct.affine)
    mr_vol, _ = ex.nifti_to_radiological(mr.get_fdata(dtype=np.float32), mr.affine)
    return ct_vol, mr_vol, dz


def _thumb(gray: np.ndarray, path: Path) -> None:
    Image.fromarray(gray).resize((THUMB_PX, THUMB_PX), Image.BILINEAR).save(path)


def build(sysu_dir: Path, manifest: pd.DataFrame, out_dir: Path, seed: int = 0) -> List[Dict]:
    """Write the thumbnails and index.html; checks the evaluated slabs against the external manifest."""
    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    expected = manifest.groupby("patient").slab.apply(lambda s: sorted(s.tolist())).to_dict()
    patients, skipped = [], []
    for group in TUMOR_GROUPS:
        with zipfile.ZipFile(sysu_dir / f"{group}.zip") as z:
            names = sorted({n.split("/")[1] for n in z.namelist()
                            if n.startswith(f"{group}/sub-") and n.endswith("/CT-BRAIN.nii.gz")})
            for patient in names:
                key = f"{group}/{patient}"
                try:
                    ct, mr, dz = _read_pair(z, group, patient)
                    slabs = paired_slabs(ct, mr, dz)
                    evaluated = [s["slab"] for s in slabs if s["evaluated"]]
                    if evaluated != expected.get(key):
                        raise ValueError(f"{key}: evaluated slabs {evaluated} differ from the manifest "
                                         f"{expected.get(key)}")
                except Exception as err:  # one bad patient (missing member, corrupt file, other grid) is recorded
                    skipped.append(f"{key}: {type(err).__name__}: {err}")
                    print(f"SKIPPED {skipped[-1]}", flush=True)
                    continue
                entries = []
                for s in slabs:
                    stem = f"{group}_{patient}_{s['slab']:03d}"
                    _thumb(s["ct"], img_dir / f"{stem}_ct.png")
                    _thumb(s["mr"], img_dir / f"{stem}_mr.png")
                    entries.append({"slab": s["slab"], "evaluated": s["evaluated"],
                                    "ct": f"img/{stem}_ct.png", "mr": f"img/{stem}_mr.png"})
                patients.append({"patient": key, "group": group, "slabs": entries})
                print(f"{key}: {len(entries)} slabs ({len(evaluated)} evaluated)", flush=True)
    random.Random(seed).shuffle(patients)
    (out_dir / "index.html").write_text(render_page(patients), encoding="utf-8")
    (out_dir / "skipped.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
    print(f"{len(skipped)} patients skipped", flush=True)
    return patients


def parse_annotations(raw: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exported JSON -> (per-slab lesion flags, per-patient flags). Patients not marked done are left out."""
    data = json.loads(raw)
    slab_rows, patient_rows = [], []
    for patient, entry in data["patients"].items():
        if not entry.get("done"):
            continue
        patient_rows.append({"patient": patient, "no_lesion": bool(entry.get("no_lesion"))})
        for slab, state in entry.get("slabs", {}).items():
            if state not in STATES:
                raise ValueError(f"{patient} slab {slab}: unknown state {state}")
            if state:
                slab_rows.append({"patient": patient, "slab": int(slab), "lesion": True, "ct_visible": state == LESION_CT_VISIBLE})
    slabs = pd.DataFrame(slab_rows, columns=["patient", "slab", "lesion", "ct_visible"])
    return slabs, pd.DataFrame(patient_rows, columns=["patient", "no_lesion"])


def lesion_overlap(slices: pd.DataFrame, lesions: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """For each tumor patient, how many of its ``k`` highest-scoring slices contain the annotated lesion."""
    tumor = slices[slices.label == 1]
    top = tumor.sort_values("p", ascending=False).groupby("patient", sort=False).head(k)
    hit = top.merge(lesions[["patient", "slab"]].assign(in_lesion=True), on=["patient", "slab"], how="left")
    hit["in_lesion"] = hit.in_lesion.fillna(False).astype(bool)
    return hit.groupby("patient").agg(n_top=("slab", "size"), n_in_lesion=("in_lesion", "sum")).reset_index()


def lesion_restricted(slices: pd.DataFrame, lesions: pd.DataFrame, k: int = 3,
                      ct_visible_only: bool = False) -> pd.DataFrame:
    """Patient scores where tumor patients keep only their annotated lesion slices (negatives keep all).

    Tumor patients without an evaluated lesion slice are dropped. Score ``top3`` is the mean of the ``k``
    highest probabilities, as in the external evaluation.
    """
    from src.evaluate_external import aggregate_patients

    keep = lesions[lesions.ct_visible] if ct_visible_only else lesions
    tumor = slices[slices.label == 1].merge(keep[["patient", "slab"]], on=["patient", "slab"])
    return aggregate_patients(pd.concat([tumor, slices[slices.label == 0]], ignore_index=True), k=k)


def analyse(annotations: Path, predictions: Path, probe_dir: Path, out_dir: Path, n_boot: int = 2000) -> str:
    """Lesion coverage of the evaluated slabs, overlap of the deciding slices with the lesion and AUROC
    against same-site negatives when tumor patients keep only their lesion slices. Returns the report."""
    from src.evaluate_external import _md, aggregate_patients, bootstrap_ci

    out_dir.mkdir(parents=True, exist_ok=True)
    lesions, annotated = parse_annotations(annotations.read_text(encoding="utf-8"))
    preds = pd.read_csv(predictions)
    preds = preds[preds.source == "sysu"]
    keys = ["model_key", "group", "patient", "label", "slab"]
    ens = preds.groupby(keys, as_index=False).p.mean()  # run ensemble, as in the external evaluation
    ens = ens[(ens.label == 0) | ens.patient.isin(annotated.patient)]
    evaluated = ens[ens.label == 1][["patient", "slab"]].drop_duplicates()

    on_eval = lesions.merge(evaluated, on=["patient", "slab"])
    cov = annotated.assign(
        lesion_any=annotated.patient.isin(lesions.patient),
        lesion_evaluated=annotated.patient.isin(on_eval.patient),
        ct_visible_evaluated=annotated.patient.isin(on_eval[on_eval.ct_visible].patient))
    cov["group"] = cov.patient.str.split("/").str[0]
    coverage = cov.groupby("group")[["no_lesion", "lesion_any", "lesion_evaluated", "ct_visible_evaluated"]].mean()
    coverage.loc["all"] = cov[["no_lesion", "lesion_any", "lesion_evaluated", "ct_visible_evaluated"]].mean()
    coverage.insert(0, "n", cov.groupby("group").size().reindex(coverage.index).fillna(len(cov)).astype(int))
    coverage.to_csv(out_dir / "coverage.csv")

    rows = []
    for model, g in ens.groupby("model_key"):
        ov = lesion_overlap(g, lesions)
        ov = ov[ov.patient.isin(on_eval.patient)]
        row = {"model_key": model, "n_tumor_with_lesion": len(ov),
               "top3_in_lesion": ov.n_in_lesion.sum() / ov.n_top.sum(), "patients_hit": (ov.n_in_lesion > 0).mean()}
        variants = {"all_slices": aggregate_patients(g[(g.label == 0) | g.patient.isin(on_eval.patient)]),
                    "lesion_slices": lesion_restricted(g, lesions),
                    "ct_visible_slices": lesion_restricted(g, lesions, ct_visible_only=True)}
        for name, pats in variants.items():
            ci = bootstrap_ci(pats, score="top3", n_boot=n_boot).set_index("metric").loc[
                "auc_vs_cerebrovascular-disease"]
            row.update({f"auc_{name}": ci.value, f"auc_{name}_lo": ci.ci_low, f"auc_{name}_hi": ci.ci_high,
                        f"n_tumor_{name}": int((pats.label == 1).sum())})
        rows.append(row)
    models = pd.DataFrame(rows)
    models.to_csv(out_dir / "models.csv", index=False)

    probe_rows = []
    for f in sorted(probe_dir.glob("*_slices.csv")):
        s = pd.read_csv(f)
        s = s[s.patient.isin(on_eval.patient)]
        ov = lesion_overlap(s, lesions)
        probe_rows.append({"probe": f.stem.replace("_slices", ""), "n": len(ov),
                           "top3_in_lesion": ov.n_in_lesion.sum() / ov.n_top.sum(),
                           "patients_hit": (ov.n_in_lesion > 0).mean()})
    probes = pd.DataFrame(probe_rows)
    probes.to_csv(out_dir / "probes.csv", index=False)

    report = "\n\n".join([
        "# Lesion-guided analysis of the Sun Yat-sen tumor slices",
        f"Annotated tumor patients: {len(annotated)}.",
        "## Coverage (share of patients)", _md(coverage.reset_index()),
        "## Frozen Kaggle models (run ensemble), patients with a lesion in the evaluated slabs",
        _md(models),
        "## External linear probes", _md(probes) if len(probes) else "none"])
    (out_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    return report


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SYSU lesion annotation</title>
<style>
body { font-family: system-ui, sans-serif; margin: 0; display: flex; height: 100vh; }
#side { width: 230px; overflow-y: auto; border-right: 1px solid #ccc; font-size: 12px; }
#side div { padding: 3px 8px; cursor: pointer; }
#side div.cur { background: #dde; } #side div.done { color: #070; }
#main { flex: 1; overflow: auto; padding: 10px 14px; }
#bar button, #bar label { margin-right: 6px; }
#slabs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.col { border: 3px solid transparent; text-align: center; font-size: 11px; cursor: pointer; }
.col img { display: block; width: var(--w); height: var(--w); }
.col.off { opacity: 0.55; }
.col.s1 { border-color: #e69f00; } .col.s2 { border-color: #009e73; }
#big { position: fixed; inset: 0; background: rgba(0,0,0,.85); display: none; justify-content: center; align-items: center; gap: 8px; }
#big img { width: 45vw; image-rendering: pixelated; }
.help { font-size: 12px; color: #444; max-width: 900px; }
</style></head><body>
<div id="side"></div>
<div id="main">
<div id="bar">
<button id="prev">&larr; Prev (p)</button><button id="next">Next (n) &rarr;</button>
<label><input type="checkbox" id="nolesion"> No lesion visible on MRI</label>
<button id="done">Mark done (d)</button>
<label>Size <input type="range" id="size" min="100" max="320" value="160"></label>
<button id="export">Export</button><label>Import <input type="file" id="import" accept=".json"></label>
<span id="count"></span>
</div>
<h3 id="title"></h3>
<p class="help">Each column is one 5 mm slab: CT on top, contrast-enhanced T1 MRI below, same crop. Click a column to
cycle: orange = tumor present on MRI, green = tumor present and also visible on CT, none. Faded columns were not
scored by the models (outside the evaluated range). Click the slab number to enlarge. Work is saved in this browser;
press Export at the end.</p>
<div id="slabs"></div>
</div>
<div id="big"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const N_STATES = __N_STATES__;
const P = JSON.parse(document.getElementById('data').textContent);
const KEY = 'sysu_lesion_annotation_v1';
let A = JSON.parse(localStorage.getItem(KEY) || '{"version":1,"patients":{}}');
let cur = 0;
const ent = p => (A.patients[p] = A.patients[p] || {slabs: {}, no_lesion: false, done: false});
const save = () => localStorage.setItem(KEY, JSON.stringify(A));
function side() {
  const s = document.getElementById('side'); s.innerHTML = '';
  P.forEach((p, i) => { const d = document.createElement('div');
    d.textContent = (i + 1) + '. ' + p.patient; if (i === cur) d.className = 'cur';
    if ((A.patients[p.patient] || {}).done) d.className += ' done';
    d.onclick = () => { cur = i; show(); }; s.appendChild(d); });
  const n = P.filter(p => (A.patients[p.patient] || {}).done).length;
  document.getElementById('count').textContent = n + ' / ' + P.length + ' done';
}
function show() {
  const p = P[cur], e = ent(p.patient);
  document.getElementById('title').textContent = (cur + 1) + '. ' + p.patient + (e.done ? '  (done)' : '');
  document.getElementById('nolesion').checked = e.no_lesion;
  const box = document.getElementById('slabs'); box.innerHTML = '';
  p.slabs.forEach(s => { const c = document.createElement('div');
    const st = e.slabs[s.slab] || 0; c.className = 'col s' + st + (s.evaluated ? '' : ' off');
    c.innerHTML = '<img src="' + s.ct + '"><img src="' + s.mr + '"><span class="lab">' + s.slab + (s.evaluated ? '' : ' (not scored)') + '</span>';
    c.onclick = ev => { if (ev.target.classList.contains('lab')) { big(s); return; }
      const v = ((e.slabs[s.slab] || 0) + 1) % N_STATES; if (v) e.slabs[s.slab] = v; else delete e.slabs[s.slab]; save(); show(); };
    box.appendChild(c); });
  side();
}
function big(s) { const b = document.getElementById('big');
  b.innerHTML = '<img src="' + s.ct + '"><img src="' + s.mr + '">'; b.style.display = 'flex'; }
document.getElementById('big').onclick = () => document.getElementById('big').style.display = 'none';
const move = d => { cur = Math.min(Math.max(cur + d, 0), P.length - 1); show(); };
document.getElementById('prev').onclick = () => move(-1);
document.getElementById('next').onclick = () => move(1);
document.getElementById('done').onclick = () => { ent(P[cur].patient).done = true; save(); move(1); };
document.getElementById('nolesion').onchange = ev => { ent(P[cur].patient).no_lesion = ev.target.checked; save(); };
document.getElementById('size').oninput = ev => document.documentElement.style.setProperty('--w', ev.target.value + 'px');
document.documentElement.style.setProperty('--w', '160px');
document.addEventListener('keydown', ev => { if (ev.target.tagName === 'INPUT' && ev.target.type !== 'checkbox') return;
  if (ev.key === 'n') move(1); if (ev.key === 'p') move(-1);
  if (ev.key === 'd') document.getElementById('done').click(); });
document.getElementById('export').onclick = () => { const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(A, null, 1)], {type: 'application/json'}));
  a.download = 'sysu_lesion_slabs.json'; a.click(); };
document.getElementById('import').onchange = ev => { const f = ev.target.files[0]; if (!f) return;
  f.text().then(t => { A = JSON.parse(t); save(); show(); }); };
show();
</script></body></html>
"""


def render_page(patients: List[Dict]) -> str:
    data = json.dumps(patients).replace("</", "<\\/")
    return PAGE.replace("__N_STATES__", str(len(STATES))).replace("__DATA__", data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Write the thumbnails and the annotation page")
    b.add_argument("--sysu_dir", default="D:/datasets/external/sysu_ct_mri")
    b.add_argument("--manifest", default="D:/datasets/external/prepared/manifest_sysu.csv")
    b.add_argument("--output_dir", default="results/lesion_annotation")
    a = sub.add_parser("analyse", help="Analyse the exported annotations")
    a.add_argument("--annotations", default="annotations/sysu_lesion_slabs.json")
    a.add_argument("--predictions", default="results/external_15/slice_predictions.csv")
    a.add_argument("--probe_dir", default="results/robustness/probe_cam")
    a.add_argument("--output_dir", default="results/lesion_annotation/analysis")
    a.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    if args.cmd == "analyse":
        print(analyse(resolve_path(args.annotations), resolve_path(args.predictions), resolve_path(args.probe_dir),
                      resolve_path(args.output_dir), args.n_boot))
    if args.cmd == "build":
        manifest = pd.read_csv(args.manifest)
        out = build(Path(args.sysu_dir), manifest[manifest.label == 1], resolve_path(args.output_dir))
        print(f"wrote {len(out)} patients to {resolve_path(args.output_dir) / 'index.html'}")


if __name__ == "__main__":
    main()
