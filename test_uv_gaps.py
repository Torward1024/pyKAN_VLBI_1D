from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from crest_slice import flank_indices, local_controls, strip_coordinate
from crest_uv_plane import full_grid, tile_fold
from data_preparation import calculate_features, visibility_split_indices
from uv_gap_validation import (SPLIT_SEED, UV, VALIDATION, canonical_frame, controls,
                               fill_disk_grid, gap_scores, noisy_slice, plane_cases,
                               saved_predictions, vis)


class GapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y = np.meshgrid(np.arange(.015, 1., .025), np.arange(-1., 1., .025))
        uv = np.column_stack([x.ravel(), y.ravel()])
        z = .7 + uv[:, 0] + .2*uv[:, 1] + 1j*(.3 - .4*uv[:, 0] + uv[:, 1])
        points, values = np.vstack([uv, -uv]), np.r_[z, z.conj()]
        frame = pd.DataFrame(points, columns=UV)
        frame["Re"], frame["Im"], frame["source_row"] = values.real, values.imag, np.arange(len(frame))
        cls.frame = calculate_features(frame, sort_baselines=False)
        tracks = uv[np.isclose((uv[:, 0] - .015) / .15, np.round((uv[:, 0] - .015) / .15))]
        cls.cases = plane_cases(cls.frame, tracks)

    def test_disk_and_mirror_are_held_out(self):
        core_rows = None
        for radius, case in zip((.05, .10, .20), self.cases):
            train = case.observed[UV].to_numpy()
            test = case.hidden[UV].to_numpy()
            self.assertGreater(np.linalg.norm(train - [.35, .20], axis=1).min(), radius)
            self.assertLessEqual(np.linalg.norm(test - [.35, .20], axis=1).max(), radius)
            self.assertFalse(set(map(tuple, train)) & set(map(tuple, test)))
            rows = set(case.hidden.source_row[case.regions["common_core"]])
            self.assertTrue(rows)
            if core_rows is not None:
                self.assertEqual(core_rows, rows)
            core_rows = rows
        sparse = self.cases[-1]
        indices, _ = visibility_split_indices(sparse.observed, VALIDATION, SPLIT_SEED)
        hull = Delaunay(sparse.observed.iloc[indices][UV].to_numpy())
        self.assertTrue((hull.find_simplex(sparse.hidden[UV]) >= 0).all())
        np.testing.assert_array_equal(np.sum(list(sparse.regions.values()), axis=0), 1)

    def test_hidden_targets_do_not_set_noise(self):
        measured = self.frame.iloc[::2]
        noisy = noisy_slice(self.frame, measured, 20, 42)
        changed = self.frame.copy()
        changed.loc[changed.index.difference(measured.index), ["Re", "Im"]] *= 1e6
        again = noisy_slice(changed, measured, 20, 42)
        np.testing.assert_allclose(vis(noisy.loc[measured.index]), vis(again.loc[measured.index]))
        withheld = self.frame.index.difference(measured.index)
        np.testing.assert_allclose(vis(noisy.loc[withheld]), vis(self.frame.loc[withheld]))

    def test_controls_and_complex_error(self):
        case = self.cases[1]
        train, valid = visibility_split_indices(case.observed, VALIDATION, SPLIT_SEED)
        pred, smoothing = controls(case, case.observed.iloc[train], case.observed.iloc[valid])
        for values in pred.values():
            np.testing.assert_allclose(values, vis(case.hidden), atol=1e-8)
        pred["zero"] = np.zeros(len(case.hidden), complex)
        scores = gap_scores(case, pred, 0, 42, 10, smoothing)
        self.assertTrue((scores[scores.method == "zero"].complex_nrmse == 1).all())
        self.assertTrue(scores[scores.method == "zero"].phase_wrms_deg.isna().all())

    def test_grid_predictions_have_conjugate_reflections(self):
        with patch("uv_gap_validation.predict_kan", side_effect=lambda m, df, x, y:
                   df.U.to_numpy() + 1j*df.V.to_numpy()):
            filled = fill_disk_grid(None, None, None, self.cases[2], [.35, .20], .2)
        half = len(filled)//2
        self.assertGreater(half, 0)
        a, b = filled.iloc[:half], filled.iloc[half:]
        np.testing.assert_allclose(a[UV], -b[UV])
        np.testing.assert_allclose(a.Re_KAN, b.Re_KAN)
        np.testing.assert_allclose(a.Im_KAN, -b.Im_KAN)

    def test_archive_restores_original_signed_coordinates(self):
        source = self.frame.iloc[[0, len(self.frame)//2, 3]]
        folded, reverse = canonical_frame(source)
        self.assertTrue(reverse[1])
        values = vis(folded)
        rows = source.source_row.to_numpy()
        # Use an in-memory .npz to avoid writing source visibilities to disk.
        archive = BytesIO()
        np.savez(archive, disk_source_row=rows, disk_KAN=values, disk_RBF=values, disk_linear=values)
        archive.seek(0)
        restored = saved_predictions(source, archive, "disk")
        np.testing.assert_allclose(restored.Re_KAN + 1j*restored.Im_KAN, vis(source))

    def test_full_plane_tiles_and_grid_keep_reflections_together(self):
        points = np.array([[0., .2], [.4, -.6], [-.2, .4], [.3, .3]])
        np.testing.assert_array_equal(tile_fold(points), tile_fold(-points))
        hull = Delaunay([[-.91, -.9], [.98, -.9], [-.91, .9], [.98, .9]])
        with patch("crest_uv_plane.predict_kan", side_effect=lambda m, df, x, y:
                   df.U.to_numpy() + 1j*df.V.to_numpy()):
            grid = full_grid(None, None, None, hull, hull, 1., size=51)
        np.testing.assert_array_equal(grid["u"], -grid["u"][::-1])
        for key in ("is_hidden_tile", "in_source_hull", "in_train_hull"):
            np.testing.assert_array_equal(grid[key], grid[key][::-1, ::-1])
        z = grid["V_KAN"]
        np.testing.assert_allclose(z, z[::-1, ::-1].conj(), equal_nan=True)
        self.assertTrue(np.isfinite(z[grid["in_source_hull"]]).all())
        self.assertTrue(np.isnan(z[~grid["in_source_hull"]]).all())

    def test_local_slice_uses_only_original_flanks_and_oriented_projection(self):
        x = np.arange(-1., 1.01, .01)
        direction = np.array([np.cos(np.deg2rad(105)), np.sin(np.deg2rad(105))])
        frame = pd.DataFrame(x[:, None]*direction, columns=UV)
        frame["Baseline"] = abs(x)
        projection, flip = strip_coordinate(frame, 105)
        np.testing.assert_allclose(projection[:, 0], abs(x), atol=1e-12)
        np.testing.assert_array_equal(flip, x < 0)
        train, valid = np.arange(0, len(x), 2), np.arange(1, len(x), 2)
        tr, va = flank_indices(frame, train, valid, .5, .6)
        self.assertTrue(set(tr) <= set(train) and set(va) <= set(valid))
        for idx in (tr, va):
            radius = frame.Baseline.iloc[idx]
            self.assertTrue(radius.between(.3-1e-12, .8+1e-12).all())
            self.assertFalse(radius.between(.5, .6).any())
        z = 1.3 + (.5+.1j)*projection[:, 0]
        values, _ = local_controls(projection, z, tr, va, np.array([[.55]]))
        for pred in values.values():
            np.testing.assert_allclose(pred, 1.3+(.5+.1j)*.55, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
