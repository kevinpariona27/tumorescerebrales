"""External CT preparation: slabs, window, orientation, series choice, slice selection."""

import random
import unittest
from types import SimpleNamespace

import numpy as np

from src import external as ex


class SlabWindowTest(unittest.TestCase):
    def test_slabs_average_consecutive_slices(self):
        vol = np.arange(10, dtype=np.float32)[:, None, None] * np.ones((10, 2, 2), dtype=np.float32)
        out, centres = ex.slabs(vol, spacing_z=1.0, slab_mm=5.0)
        self.assertEqual(out.shape, (2, 2, 2))
        self.assertEqual(out[:, 0, 0].tolist(), [2.0, 7.0])
        self.assertEqual(centres.tolist(), [2.0, 7.0])

    def test_thick_slices_are_kept_as_is(self):
        vol = np.random.default_rng(0).normal(size=(4, 3, 3)).astype(np.float32)
        out, _ = ex.slabs(vol, spacing_z=5.0)
        np.testing.assert_array_equal(out, vol)

    def test_brain_window(self):
        hu = np.array([-1000.0, 0.0, 40.0, 80.0, 1000.0])
        self.assertEqual(ex.window_to_uint8(hu).tolist(), [0, 0, 128, 255, 255])

    def test_crop_to_head_is_square_and_centred(self):
        gray = np.zeros((200, 300), dtype=np.uint8)
        yy, xx = np.mgrid[:200, :300]
        gray[(yy - 60) ** 2 + (xx - 220) ** 2 < 40 ** 2] = 120
        gray[190:192, :] = 255  # thin table line, removed by the head mask
        out = ex.crop_to_head(gray, margin=0.1)
        self.assertEqual(out.shape[0], out.shape[1])
        self.assertAlmostEqual(out.shape[0], 2 * 39 * 1.1 + 2, delta=3)
        c = out.shape[0] // 2
        self.assertEqual(out[c, c], 120)
        self.assertEqual(out[2, 2], 0)

    def test_crop_near_border_is_zero_padded(self):
        gray = np.zeros((100, 100), dtype=np.uint8)
        gray[:30, :30] = 120
        out = ex.crop_to_head(gray, margin=0.5)
        self.assertGreater(out.shape[0], 30)
        self.assertEqual(int((out == 120).sum()), 900)

    def test_select_slices_relative_to_largest(self):
        self.assertEqual(ex.select_slices(np.array([0.0, 0.1, 0.4, 0.2, 0.05])).tolist(), [1, 2, 3])
        self.assertEqual(ex.select_slices(np.zeros(3)).tolist(), [])


class OrientationTest(unittest.TestCase):
    def test_nifti_las_marker_ends_top_left(self):
        nx, ny, nz = 6, 5, 4
        data = np.zeros((nx, ny, nz), dtype=np.float32)
        data[0, ny - 1, 2] = 100.0  # LAS: i = 0 is patient right, j = ny - 1 is anterior
        affine = np.diag([-1.0, 1.0, 2.5, 1.0])
        affine[0, 3] = nx - 1
        vol, dz = ex.nifti_to_radiological(data, affine)
        self.assertEqual(vol.shape, (nz, ny, nx))
        self.assertEqual(dz, 2.5)
        self.assertEqual(np.unravel_index(vol.argmax(), vol.shape), (2, 0, 0))

    def test_nifti_ras_input_gives_same_display(self):
        nx, ny, nz = 6, 5, 4
        data = np.zeros((nx, ny, nz), dtype=np.float32)
        data[nx - 1, ny - 1, 1] = 100.0  # RAS: i = nx - 1 is patient right
        vol, _ = ex.nifti_to_radiological(data, np.eye(4))
        self.assertEqual(np.unravel_index(vol.argmax(), vol.shape), (1, 0, 0))

    def test_dicom_series_sorted_and_rescaled(self):
        def ds(z, value):
            return SimpleNamespace(ImagePositionPatient=[0, 0, z], ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
                                   RescaleSlope=1, RescaleIntercept=-1024,
                                   pixel_array=np.full((2, 2), value, dtype=np.int16), SliceThickness=3)
        items = [ds(z, 1024 + z) for z in (0.0, 3.0, 6.0, 9.0)]
        random.Random(0).shuffle(items)
        vol, dz = ex.dicom_series_to_volume(items)
        self.assertEqual(vol[:, 0, 0].tolist(), [0.0, 3.0, 6.0, 9.0])
        self.assertEqual(dz, 3.0)

    def test_dicom_accepts_gantry_tilt_and_sorts_along_normal(self):
        t = np.radians(20)
        col = [0.0, np.cos(t), -np.sin(t)]
        normal = np.cross([1.0, 0.0, 0.0], col)

        def ds(k):
            return SimpleNamespace(ImagePositionPatient=(np.array([0.0, 5.0, 0.0]) + 2.0 * k * normal).tolist(),
                                   ImageOrientationPatient=[1, 0, 0, *col], RescaleSlope=1, RescaleIntercept=0,
                                   pixel_array=np.full((2, 2), k, dtype=np.int16))
        items = [ds(k) for k in (3, 0, 2, 1)]
        vol, dz = ex.dicom_series_to_volume(items)
        self.assertEqual(vol[:, 0, 0].tolist(), [0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(dz, 2.0)

    def test_dicom_rejects_steep_tilt(self):
        t = np.radians(45)
        d = SimpleNamespace(ImagePositionPatient=[0, 0, 0], ImageOrientationPatient=[1, 0, 0, 0, np.cos(t), -np.sin(t)],
                            pixel_array=np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            ex.dicom_series_to_volume([d])

    def test_dicom_rejects_non_axial(self):
        d = SimpleNamespace(ImagePositionPatient=[0, 0, 0], ImageOrientationPatient=[0, 1, 0, 0, 0, -1],
                            pixel_array=np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            ex.dicom_series_to_volume([d])


class Cq500SeriesTest(unittest.TestCase):
    def test_negatives_need_every_reader_and_finding_at_zero(self):
        import pandas as pd
        reads = pd.DataFrame({"name": ["a", "b", "c"], "Category": ["B1", "B1", "B2"],
                              "R1:ICH": [0, 0, 1], "R2:ICH": [0, 1, 0], "R3:Fracture": [0, 0, 0]})
        self.assertEqual(ex.cq500_negatives(reads), ["a"])

    def test_prefers_thin_plain_and_skips_bone_and_contrast(self):
        series = {"CT PRE CONTRAST BONE": 300, "CT PRE CONTRAST THIN": 280, "CT PRE CONTRAST 5MM STD": 30,
                  "CT POST CONTRAST": 400, "CT 55mm Contrast": 30}
        self.assertEqual(ex.choose_cq500_series(series), "CT PRE CONTRAST THIN")
        self.assertEqual(ex.choose_cq500_series({"CT Plain": 30, "CT Plain THIN": 250, "CT BONE THIN": 260}),
                         "CT Plain THIN")
        self.assertEqual(ex.choose_cq500_series({"CT C": 30, "CT C THIN": 200}), None)


if __name__ == "__main__":
    unittest.main()
