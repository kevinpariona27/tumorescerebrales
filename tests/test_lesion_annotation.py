"""MRI-guided lesion annotation of the Sun Yat-sen CT slices (S3 of odd/tasks/reviewer-round3.md)."""

import json
import unittest

import numpy as np
import pandas as pd


def _head_volume(n_z=40, size=96):
    """(z, rows, cols) HU volume: air outside, an ellipse of brain-like HU inside."""
    yy, xx = np.mgrid[:size, :size]
    inside = ((yy - 50) / 38) ** 2 + ((xx - 46) / 30) ** 2 < 1
    vol = np.full((n_z, size, size), -1000.0, dtype=np.float32)
    for z in range(n_z):
        # parenchyma grows then shrinks along z, so only the middle slabs are selected
        vol[z][inside] = 30.0 if 10 <= z < 30 else -50.0
    return vol


class CropBoxTest(unittest.TestCase):
    def test_crop_to_head_equals_box_then_apply(self):
        from src import external as ex

        rng = np.random.default_rng(0)
        gray = np.zeros((120, 100), dtype=np.uint8)
        gray[20:90, 15:70] = rng.integers(60, 255, size=(70, 55))
        box = ex.head_crop_box(gray, margin=0.1)
        np.testing.assert_array_equal(ex.apply_crop(gray, box), ex.crop_to_head(gray, margin=0.1))

    def test_box_applies_to_another_image_of_the_same_grid(self):
        from src import external as ex

        gray = np.zeros((80, 80), dtype=np.uint8)
        gray[10:60, 20:70] = 200
        other = np.arange(80 * 80, dtype=np.int64).reshape(80, 80) % 251
        box = ex.head_crop_box(gray)
        out = ex.apply_crop(other.astype(np.uint8), box)
        self.assertEqual(out.shape, ex.crop_to_head(gray).shape)


class MriWindowTest(unittest.TestCase):
    def test_percentile_window_maps_to_full_uint8_range(self):
        from src.lesion_annotation import mri_to_uint8

        img = np.linspace(0, 1000, 10000, dtype=np.float32).reshape(100, 100)
        out = mri_to_uint8(img, lo=10.0, hi=900.0)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.min(), 0)
        self.assertEqual(out.max(), 255)

    def test_volume_window_ignores_background(self):
        from src.lesion_annotation import volume_window

        vol = np.zeros((4, 10, 10), dtype=np.float32)
        vol[:, 2:8, 2:8] = np.linspace(100, 200, 36).reshape(6, 6)
        lo, hi = volume_window(vol)
        self.assertGreaterEqual(lo, 100)
        self.assertLessEqual(hi, 200)


class PairedSlabsTest(unittest.TestCase):
    def test_ct_and_mri_share_slab_indices_and_crop(self):
        from src import external as ex
        from src.lesion_annotation import paired_slabs

        ct = _head_volume()
        mr = np.where(ct > -500, 500.0, 0.0).astype(np.float32)
        out = paired_slabs(ct, mr, spacing_z=1.0, margin=2)
        selected = [s for s in out if s["evaluated"]]
        expected = [s["slab"] for s in ex.volume_to_slices(ct, 1.0)]
        self.assertEqual([s["slab"] for s in selected], expected)
        for s in out:
            self.assertEqual(s["ct"].shape, s["mr"].shape)
        ct_ref = {s["slab"]: s["image"][..., 0] for s in ex.volume_to_slices(ct, 1.0)}
        for s in selected:
            np.testing.assert_array_equal(s["ct"], ct_ref[s["slab"]])

    def test_margin_adds_unevaluated_neighbours(self):
        from src import external as ex
        from src.lesion_annotation import paired_slabs

        ct = _head_volume()
        mr = np.zeros_like(ct)
        out = paired_slabs(ct, mr, spacing_z=1.0, margin=2)
        slabs = [s["slab"] for s in out]
        first, last = min(s["slab"] for s in out if s["evaluated"]), max(s["slab"] for s in out if s["evaluated"])
        last_slab = len(ex.slabs(ct, 1.0)[0]) - 1
        self.assertEqual(slabs, list(range(max(first - 2, 0), min(last + 2, last_slab) + 1)))
        self.assertFalse(out[0]["evaluated"])

    def test_mismatched_grids_are_rejected(self):
        from src.lesion_annotation import paired_slabs

        with self.assertRaises(ValueError):
            paired_slabs(_head_volume(), np.zeros((40, 90, 90), dtype=np.float32), spacing_z=1.0)


class SameGridTest(unittest.TestCase):
    def test_flipped_z_axis_is_the_same_grid(self):
        import nibabel as nib
        from src.lesion_annotation import same_grid

        data = np.zeros((4, 4, 6), dtype=np.float32)
        las = np.diag([-0.5, 0.5, 0.5, 1.0])
        las[:3, 3] = [134.0, -284.11, -178.95]
        lai = las.copy()
        lai[2, 2], lai[2, 3] = -0.5, -178.95 + 0.5 * 5
        self.assertTrue(same_grid(nib.Nifti1Image(data, lai), nib.Nifti1Image(data, las)))

    def test_shifted_grid_is_different(self):
        import nibabel as nib
        from src.lesion_annotation import same_grid

        data = np.zeros((4, 4, 6), dtype=np.float32)
        a = np.diag([0.5, 0.5, 0.5, 1.0])
        b = a.copy()
        b[2, 3] = 10.0
        self.assertFalse(same_grid(nib.Nifti1Image(data, a), nib.Nifti1Image(data, b)))


class AnnotationParseTest(unittest.TestCase):
    def test_states_become_per_slab_flags(self):
        from src.lesion_annotation import parse_annotations

        raw = json.dumps({"version": 1, "patients": {
            "pituitary-tumor/sub-01": {"slabs": {"7": 1, "8": 2}, "no_lesion": False, "done": True},
            "meningioma/sub-02": {"slabs": {}, "no_lesion": True, "done": True},
            "meningioma/sub-03": {"slabs": {"4": 1}, "no_lesion": False, "done": False}}})
        slabs, patients = parse_annotations(raw)
        self.assertEqual(sorted(slabs.columns), ["ct_visible", "lesion", "patient", "slab"])
        row = slabs.set_index(["patient", "slab"]).loc[("pituitary-tumor/sub-01", 8)]
        self.assertTrue(row.lesion)
        self.assertTrue(row.ct_visible)
        self.assertFalse(slabs.set_index(["patient", "slab"]).loc[("pituitary-tumor/sub-01", 7)].ct_visible)
        self.assertNotIn("meningioma/sub-03", set(slabs.patient))
        p = patients.set_index("patient")
        self.assertTrue(p.loc["meningioma/sub-02"].no_lesion)
        self.assertEqual(set(p.index), {"pituitary-tumor/sub-01", "meningioma/sub-02"})

    def test_unknown_state_is_rejected(self):
        from src.lesion_annotation import parse_annotations

        raw = json.dumps({"version": 1, "patients": {"a/b": {"slabs": {"1": 5}, "no_lesion": False, "done": True}}})
        with self.assertRaises(ValueError):
            parse_annotations(raw)


class AnalyseTest(unittest.TestCase):
    def test_report_from_exported_annotations(self):
        import tempfile
        from pathlib import Path
        from src.lesion_annotation import analyse

        rng = np.random.default_rng(0)
        rows = []
        for i in range(6):
            group, label = ("meningioma", 1) if i < 4 else ("cerebrovascular-disease", 0)
            for slab in range(3, 9):
                for seed in (42, 1337):
                    rows.append({"source": "sysu", "group": group, "patient": f"{group}/sub-{i:02d}", "label": label,
                                 "slab": slab, "model_key": "m", "seed": seed, "fold": 0, "p": rng.random()})
        ann = {"version": 1, "patients": {
            f"meningioma/sub-{i:02d}": {"slabs": {"5": 2, "6": 1}, "no_lesion": False, "done": True}
            for i in range(3)}}
        ann["patients"]["meningioma/sub-03"] = {"slabs": {}, "no_lesion": True, "done": True}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pd.DataFrame(rows).to_csv(d / "pred.csv", index=False)
            (d / "ann.json").write_text(json.dumps(ann), encoding="utf-8")
            (d / "probe").mkdir()
            top = pd.DataFrame(rows)
            top[top.seed == 42].drop(columns=["seed", "fold", "model_key"]).to_csv(
                d / "probe" / "imagenet_x_slices.csv", index=False)
            report = analyse(d / "ann.json", d / "pred.csv", d / "probe", d / "out", n_boot=20)
            models = pd.read_csv(d / "out" / "models.csv")
            cov = pd.read_csv(d / "out" / "coverage.csv", index_col=0)
        self.assertIn("Annotated tumor patients: 4", report)
        self.assertEqual(models.loc[0, "n_tumor_with_lesion"], 3)
        self.assertEqual(models.loc[0, "n_tumor_lesion_slices"], 3)
        self.assertAlmostEqual(cov.loc["all", "lesion_evaluated"], 0.75)
        self.assertAlmostEqual(cov.loc["all", "no_lesion"], 0.25)


class AnalyseWithoutPositivesTest(unittest.TestCase):
    def test_no_ct_visible_marks_gives_nan_not_a_crash(self):
        import tempfile
        from pathlib import Path
        from src.lesion_annotation import analyse

        rows = [{"source": "sysu", "group": g, "patient": f"{g}/sub-{i:02d}", "label": int(g != "cerebrovascular-disease"),
                 "slab": slab, "model_key": "m", "seed": 42, "fold": 0, "p": 0.1 * slab + 0.01 * i}
                for i, g in enumerate(["meningioma"] * 3 + ["cerebrovascular-disease"] * 2) for slab in range(3, 7)]
        ann = {"version": 1, "patients": {f"meningioma/sub-{i:02d}": {"slabs": {"4": 1}, "no_lesion": False, "done": True}
                                          for i in range(3)}}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pd.DataFrame(rows).to_csv(d / "pred.csv", index=False)
            (d / "ann.json").write_text(json.dumps(ann), encoding="utf-8")
            (d / "probe").mkdir()
            analyse(d / "ann.json", d / "pred.csv", d / "probe", d / "out", n_boot=10)
            models = pd.read_csv(d / "out" / "models.csv")
        self.assertEqual(models.loc[0, "n_tumor_ct_visible_slices"], 0)
        self.assertTrue(np.isnan(models.loc[0, "auc_ct_visible_slices"]))
        self.assertEqual(models.loc[0, "n_tumor_lesion_slices"], 3)


class BuildTest(unittest.TestCase):
    def test_patient_without_mri_is_skipped_not_fatal(self):
        import gzip
        import tempfile
        import zipfile
        from pathlib import Path
        import nibabel as nib
        from src import external as ex
        from src.lesion_annotation import build

        vol = _head_volume().transpose(2, 1, 0)  # (x, y, z) for NIfTI
        img = nib.Nifti1Image(vol, np.diag([1.0, 1.0, 1.0, 1.0]))
        raw = gzip.compress(img.to_bytes())
        ct_vol, dz = ex.nifti_to_radiological(vol, img.affine)
        slabs = [s["slab"] for s in ex.volume_to_slices(ct_vol, dz)]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for group in ("pituitary-tumor", "meningioma", "vestibular-schwannoma"):
                with zipfile.ZipFile(d / f"{group}.zip", "w") as z:
                    if group == "meningioma":
                        z.writestr(f"{group}/sub-01/CT-BRAIN.nii.gz", raw)
                        z.writestr(f"{group}/sub-01/CE-T1W.nii.gz", raw)
                        z.writestr(f"{group}/sub-02/CT-BRAIN.nii.gz", raw)  # no CE-T1W
            manifest = pd.DataFrame({"patient": "meningioma/sub-01", "slab": slabs, "label": 1})
            out = build(d, manifest, d / "out")
            skipped = (d / "out" / "skipped.txt").read_text(encoding="utf-8")
            page = (d / "out" / "index.html").read_text(encoding="utf-8")
        self.assertEqual([p["patient"] for p in out], ["meningioma/sub-01"])
        self.assertIn("meningioma/sub-02", skipped)
        self.assertIn("meningioma/sub-01", page)


class PageTest(unittest.TestCase):
    def test_page_embeds_patients_without_model_scores(self):
        from src.lesion_annotation import render_page

        patients = [{"patient": "meningioma/sub-01", "group": "meningioma",
                     "slabs": [{"slab": 3, "evaluated": True, "ct": "img/a_ct.png", "mr": "img/a_mr.png"}]}]
        html = render_page(patients)
        self.assertIn("meningioma/sub-01", html)
        self.assertIn("img/a_mr.png", html)
        self.assertNotIn("top3", html)
        from src.lesion_annotation import STATES
        self.assertIn(f"const N_STATES = {len(STATES)};", html)
        data = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(data[0]["slabs"][0]["slab"], 3)


def _slices():
    """Two tumor patients and one negative; probabilities make slab 1 the top slice of patient a."""
    return pd.DataFrame({
        "patient": ["a"] * 4 + ["b"] * 3 + ["n"] * 3,
        "group": ["meningioma"] * 7 + ["cerebrovascular-disease"] * 3,
        "label": [1] * 7 + [0] * 3,
        "slab": [0, 1, 2, 3, 5, 6, 7, 2, 3, 4],
        "p": [0.1, 0.9, 0.8, 0.2, 0.3, 0.6, 0.4, 0.7, 0.5, 0.2],
    })


def _lesions():
    return pd.DataFrame({"patient": ["a", "a", "b"], "slab": [2, 3, 9], "lesion": True,
                         "ct_visible": [True, False, False]})


class LesionOverlapTest(unittest.TestCase):
    def test_top_slices_inside_the_lesion(self):
        from src.lesion_annotation import lesion_overlap

        out = lesion_overlap(_slices(), _lesions(), k=2).set_index("patient")
        self.assertEqual(out.loc["a"].n_top, 2)
        self.assertEqual(out.loc["a"].n_in_lesion, 1)   # top-2 of a: slabs 1 and 2; lesion at 2 and 3
        self.assertEqual(out.loc["b"].n_in_lesion, 0)
        self.assertNotIn("n", out.index)                # negatives have no lesion to hit

    def test_lesion_restricted_scores(self):
        from src.lesion_annotation import lesion_restricted

        out = lesion_restricted(_slices(), _lesions(), k=3).set_index("patient")
        self.assertAlmostEqual(out.loc["a"].top3, (0.8 + 0.2) / 2)   # only slabs 2 and 3 of a
        self.assertNotIn("b", out.index)                               # its lesion slab was not evaluated
        self.assertAlmostEqual(out.loc["n"].top3, (0.7 + 0.5 + 0.2) / 3)

    def test_ct_visible_only(self):
        from src.lesion_annotation import lesion_restricted

        out = lesion_restricted(_slices(), _lesions(), k=3, ct_visible_only=True).set_index("patient")
        self.assertAlmostEqual(out.loc["a"].top3, 0.8)


if __name__ == "__main__":
    unittest.main()
