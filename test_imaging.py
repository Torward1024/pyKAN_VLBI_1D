import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_preparation import calculate_features, fold_uv, prepare_visibility_split
from data_visualization import plot_residuals_analysis
from run_sparse_imaging import analytic_visibilities, reference_image, toy_tracks
from vlbi_imaging import UVCells, gaussian_pixel_flux, sky_axis


class ImagingTests(unittest.TestCase):
    def test_pixel_transform_at_exact_frequencies(self):
        # Offset source exposes a sign flip or a transpose. The fourth uv is in
        # the same bin as the second and contributes its own Fourier kernel.
        axis = sky_axis()
        uv = np.array([[0, 0], [.32, -.41], [-.32, .41], [.34, -.43], [0, -.7]])
        cells = UVCells(uv)
        image = np.zeros((len(axis), len(axis)))
        image[17, 31] = 1.7
        u, v = uv.T
        dx = axis[1] - axis[0]
        expected = 1.7 * np.exp(-2j*np.pi*(u*axis[31] + v*axis[17]))
        expected *= np.sinc(u*dx) * np.sinc(v*dx)
        pred = cells.fourier_matrix(axis) @ image.ravel()
        np.testing.assert_allclose(pred, cells.observed(expected), atol=1e-7)
        self.assertAlmostEqual(expected[0].real, image.sum())
        self.assertEqual(len(cells.unique), 4)
        self.assertEqual(len(cells.keys), 3)
        # Repeating an explicit conjugate does not alter the equal-frequency mean.
        duplicate = UVCells(np.vstack([uv, uv[2]]))
        np.testing.assert_allclose(duplicate.observed(np.r_[expected, expected[2]]),
                                   cells.observed(expected))

    def test_blocked_split_and_reference_flux(self):
        uv = toy_tracks()
        cells = UVCells(np.vstack([uv, -uv]))
        folds = cells.spatial_folds()
        for block in np.unique(cells.keys // 5, axis=0):
            mask = ((cells.keys // 5) == block).all(axis=1)
            self.assertEqual(len(np.unique(folds[mask])), 1)
        self.assertEqual(set(folds), set(range(5)))
        for name in ["crescent", "core_jet"]:
            self.assertAlmostEqual(reference_image(name, sky_axis()).sum(), 1., delta=.002)
            self.assertAlmostEqual(analytic_visibilities(name, np.zeros((1, 2)))[0], 1.)

    def test_continuous_gaussian_atom(self):
        axis = sky_axis(fov=12.)
        sigma = .5
        uv = np.array([[0., 0.], [.25, -.15], [-.25, .15], [5., 2.]])
        cells = UVCells(uv)
        flux = np.zeros((len(axis), len(axis)))
        flux[21, 26] = 2.
        phase = -2j * np.pi * (uv[:, 0] * axis[26] + uv[:, 1] * axis[21])
        expected = 2 * np.exp(phase - 2 * (np.pi*sigma)**2 * (uv**2).sum(axis=1))
        np.testing.assert_allclose(cells.fourier_matrix(axis, sigma) @ flux.ravel(),
                                   cells.observed(expected), atol=1e-7)
        image = gaussian_pixel_flux(flux, axis, sigma)
        self.assertAlmostEqual(image.sum(), 2.)
        self.assertEqual(np.unravel_index(image.argmax(), image.shape), (21, 26))

    def test_exploratory_split_and_feature_order(self):
        uv = np.array([[.3, .1], [.19, .4], [.2, .3], [.6, -.6], [.9, .8]])
        uv = np.vstack([uv, -uv])
        data = pd.DataFrame(uv, columns=["U", "V"]).assign(Re=np.arange(len(uv)), Im=0.)
        frame = calculate_features(data, baseline_col="length")
        self.assertTrue(frame.length.is_monotonic_increasing)
        calculate_features(data, inplace=True)
        batch, xs, ys = prepare_visibility_split(data, .3, 42, "cpu")
        means = []
        groups = []
        for part in ["train", "test"]:
            x = xs.inverse_transform(batch[part+"_input"].numpy().astype(float))
            uv, _ = fold_uv(x[:, :2].round(5))
            groups.append(set(map(tuple, np.floor(uv/.05))))
            means.append(ys.inverse_transform(batch[part+"_label"].numpy()).mean(axis=0))
        self.assertFalse(groups[0] & groups[1])
        np.testing.assert_allclose(means[0], ys.mean_, atol=1e-6)
        np.testing.assert_allclose(batch["train_input"].mean(0), 0., atol=1e-6)

    @patch("matplotlib.pyplot.show")
    def test_phase_wrap(self, _):
        from matplotlib import pyplot as plt
        phase = np.array([np.pi - .01, -np.pi + .01])
        frame = pd.DataFrame({"Baseline": [1., 2.], "Amplitude": [1., 1.], "Phase": phase})
        fig, stats = plot_residuals_analysis(frame, [1., 1.], -phase, return_stats=True)
        plt.close(fig)
        self.assertAlmostEqual(stats["rmse_phase"], .02)


if __name__ == "__main__":
    unittest.main()
