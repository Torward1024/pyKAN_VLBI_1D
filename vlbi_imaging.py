"""Narrow-field Stokes-I imaging from tabulated, calibrated complex visibilities."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from kan import KAN
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.preprocessing import StandardScaler

from data_preparation import fold_uv


class UVCells:
    """Equal-weight uv cells, retaining the exact frequencies inside each cell."""

    def __init__(self, uv, pitch=0.05):
        uv = np.asarray(uv, dtype=float)
        if uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or not np.isfinite(uv).all():
            raise ValueError("Expected a nonempty finite array of (u, v) coordinates")
        if not np.isfinite(pitch) or pitch <= 0:
            raise ValueError("Cell pitch must be positive")
        canonical, self.reverse = fold_uv(uv)
        self.unique, self.exact_id, self.exact_count = np.unique(
            canonical, axis=0, return_inverse=True, return_counts=True)
        self.keys, self.cell_id, self.cell_count = np.unique(
            np.floor(self.unique / pitch).astype(int), axis=0,
            return_inverse=True, return_counts=True)
        self.centres = np.column_stack([self.mean_unique(col) for col in self.unique.T])

    def mean_unique(self, values):
        return self._mean(values, self.cell_id, self.cell_count)

    @staticmethod
    def _mean(values, ids, counts):
        values = np.asarray(values)
        mean = np.bincount(ids, weights=values.real) / counts
        if np.iscomplexobj(values):
            mean = mean + 1j * np.bincount(ids, weights=values.imag) / counts
        return mean

    def observed(self, values):
        """Conjugate reversals and average repeats at each exact uv before binning."""
        values = np.asarray(values, dtype=complex)
        if values.shape != self.reverse.shape or not np.isfinite(values).all():
            raise ValueError("Expected one finite complex visibility per input row")
        folded = np.where(self.reverse, values.conj(), values)
        return self.mean_unique(self._mean(folded, self.exact_id, self.exact_count))

    def spatial_folds(self, n_folds=5, seed=42, block_cells=5):
        """Assign whole blocks together, stratifying approximately by baseline length."""
        if n_folds < 3 or block_cells < 1:
            raise ValueError("Need at least three folds and a positive block width")
        blocks, block_id = np.unique(self.keys // block_cells, axis=0, return_inverse=True)
        if len(blocks) < n_folds:
            raise ValueError("Need at least one uv block per fold")
        radii = np.linalg.norm(self.centres, axis=1)
        block_radius = np.bincount(block_id, weights=radii) / np.bincount(block_id)
        strata = np.digitize(block_radius, [0.5, 1.0, 3.0])
        rng = np.random.default_rng(seed)
        assignment = np.empty(len(blocks), dtype=int)
        offset = 0
        for s in np.unique(strata):
            group = rng.permutation(np.flatnonzero(strata == s))
            assignment[group] = (np.arange(len(group)) + offset) % n_folds
            offset += len(group)
        return assignment[block_id]

    def fourier_matrix(self, axis, gaussian_sigma=None):
        """Exact cell-averaged transform of unit-flux square pixels or Gaussian atoms."""
        dx = axis[1] - axis[0]
        if gaussian_sigma is None and np.max(np.abs(self.unique)) > 0.5 / dx:
            raise ValueError("Pixel size undersamples the largest u or v coordinate")
        if gaussian_sigma is not None and gaussian_sigma <= 0:
            raise ValueError("Gaussian width must be positive")

        def response(frequency):
            if gaussian_sigma is None:
                return np.sinc(frequency * dx)
            return np.exp(-2 * np.pi**2 * (gaussian_sigma * frequency)**2)

        order = np.argsort(self.cell_id, kind="stable")
        groups = np.split(order, np.cumsum(self.cell_count)[:-1])
        matrix = np.empty((len(groups), len(axis) ** 2), dtype=np.complex64)
        for row, indices in enumerate(groups):
            u, v = self.unique[indices].T
            ex = np.exp(-2j * np.pi * u[:, None] * axis) * response(u)[:, None]
            ey = np.exp(-2j * np.pi * v[:, None] * axis) * response(v)[:, None]
            kernel = np.einsum("ny,nx->yx", ey, ex) / len(indices)
            matrix[row] = kernel.ravel()
        return matrix


def sky_axis(pixels=48, fov=3.6):
    """Pixel centres in units reciprocal to the native u and v units."""
    return (np.arange(pixels) - (pixels - 1) / 2) * (fov / pixels)


def gaussian_pixel_flux(weights, axis, sigma):
    """Integrate the continuous Gaussian sky over displayed pixels, including edge losses."""
    delta = axis[:, None] - axis[None, :]
    half = (axis[1] - axis[0]) / 2
    mass = ndtr((delta + half) / sigma) - ndtr((delta - half) / sigma)
    return mass @ weights @ mass.T


def nrmse(prediction, target):
    den = np.linalg.norm(target)
    return float(np.linalg.norm(prediction - target) / den) if den else float("nan")


@dataclass
class Fit:
    values: np.ndarray
    steps: int


class Validation:
    """Retain the lowest validation error, or the last iterate for a full-data refit."""

    def __init__(self, score):
        self.score = score
        self.best = np.inf
        self.fit = None

    def record(self, value, step):
        with torch.no_grad():
            error = self.score(value).item() if self.score is not None else 0.
            if np.isfinite(error) and (self.score is None or error < self.best):
                self.best = error
                self.fit = Fit(value.detach().cpu().numpy().copy(), step)


def new_kan(width, grid, seed):
    return KAN(width=width, grid=grid, k=3, seed=seed, device="cpu",
               symbolic_enabled=False, save_act=False, auto_save=False)


def fit_uv_kan(uv, target, train, valid, seed=42, steps=250):
    """Visibility-domain comparison with the four inputs of the exploratory notebooks."""
    u, v = uv.T
    features = np.column_stack([u, v, np.hypot(u, v), np.arctan2(v, u)])
    values = np.column_stack([target.real, target.imag])
    x_scaler = StandardScaler().fit(features[train])
    y_scaler = StandardScaler().fit(values[train])
    x = torch.tensor(x_scaler.transform(features), dtype=torch.float32)
    y = torch.tensor(y_scaler.transform(values), dtype=torch.float32)
    scale = torch.tensor(y_scaler.scale_, dtype=torch.float32)
    model = new_kan([4, 12, 12, 2], 5, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    tracker = Validation(lambda pred: ((pred - y[valid]) * scale).square().mean())
    best_state = None
    x_train, y_train, x_valid = x[train], y[train], x[valid]
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        (model(x_train) - y_train).square().mean().backward()
        optimizer.step()
        if step % 10 == 0 or step == steps:
            with torch.no_grad():
                tracker.record(model(x_valid), step)
                if tracker.fit.steps == step:
                    best_state = {k: p.detach().clone() for k, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        re, im = y_scaler.inverse_transform(model(x).numpy()).T
    return Fit(re + 1j * im, tracker.fit.steps)


def tv(image):
    """Smoothed isotropic total variation with free outer boundaries."""
    dx = F.pad(image[:, 1:] - image[:, :-1], (0, 1))
    dy = F.pad(image[1:] - image[:-1], (0, 0, 0, 1))
    return image.shape[0] * (torch.sqrt(dx.square() + dy.square() + 1e-12) - 1e-6).sum()


class ImageProblem:
    def __init__(self, matrix, target, uv, axis, train, valid=None, tv_weight=0.001):
        self.scale = float(np.sqrt(np.mean(abs(target[train])**2)))
        if self.scale <= 0:
            raise ValueError("Training data have zero visibility power")
        self.tv_weight = tv_weight
        self.n = len(axis)
        normalized = (target / self.scale).astype(np.complex64)

        def data(mask):
            a = np.ascontiguousarray(matrix[mask]).view(np.float32)
            # Interleave real and imaginary measurement rows, keeping pixels adjacent.
            a = a.reshape(-1, self.n**2, 2).transpose(0, 2, 1)
            return (torch.from_numpy(np.ascontiguousarray(a).reshape(-1, self.n**2)),
                    torch.from_numpy(normalized[mask].view(np.float32)))

        self.a, self.b = data(train)
        self.validation = None if valid is None else data(valid)
        coord = torch.tensor(axis / ((axis[1] - axis[0]) * self.n / 2), dtype=torch.float32)
        y, x = torch.meshgrid(coord, coord, indexing="ij")
        self.coords = torch.stack((x.ravel(), y.ravel()), dim=1)
        self.log_prior = -(x.square() + y.square()) / (2 * 0.32**2)
        radii = np.linalg.norm(uv[train], axis=1)
        shortest = radii <= np.quantile(radii, 0.1)
        self.start_flux = max(float(np.median(abs(normalized[train][shortest]))), 1e-6)

    def objective(self, image):
        residual = self.a @ image.flatten() - self.b
        return 2 * residual.square().mean() + self.tv_weight * tv(image)

    def tracker(self):
        if self.validation is None:
            return Validation(None)
        a, b = self.validation
        return Validation(lambda image: (a @ image.flatten() - b).square().mean())

    def fit_pixels(self, steps=250):
        """Nonnegative pixel TV-RML with bound-constrained L-BFGS."""
        prior = self.log_prior.flatten().softmax(0).numpy() * self.start_flux
        tracker = self.tracker()
        iteration = 0

        def tensor(x):
            return torch.tensor(x, dtype=torch.float32).reshape(self.n, self.n)

        def objective(x):
            image = tensor(x).requires_grad_()
            loss = self.objective(image)
            loss.backward()
            return loss.item(), image.grad.numpy().ravel().astype(float)

        def callback(x):
            nonlocal iteration
            iteration += 1
            if iteration % 10 == 0:
                tracker.record(tensor(x), iteration)

        tracker.record(tensor(prior), 0)
        if steps > 0:
            result = minimize(objective, prior.astype(float), jac=True, method="L-BFGS-B",
                              bounds=[(0., None)] * prior.size, callback=callback,
                              options={"maxiter": steps, "ftol": 1e-12, "gtol": 1e-7})
            tracker.record(tensor(result.x), result.nit)
        tracker.fit.values *= self.scale
        return tracker.fit

    def fit_kan(self, seed=42, steps=250):
        """Positive sky-coordinate KAN with a free total flux and the same TV objective."""
        model = new_kan([2, 12, 1], 7, seed)
        log_flux = torch.nn.Parameter(torch.tensor(np.log(self.start_flux), dtype=torch.float32))
        optimizer = torch.optim.Adam([*model.parameters(), log_flux], lr=0.025)
        tracker = self.tracker()

        def sky():
            logits = model(self.coords).flatten() + self.log_prior.flatten()
            return (log_flux.exp() * logits.softmax(dim=0)).reshape(self.n, self.n)

        with torch.no_grad():
            tracker.record(sky(), 0)
        for step in range(1, steps + 1):
            optimizer.zero_grad()
            self.objective(sky()).backward()
            optimizer.step()
            if step % 10 == 0 or step == steps:
                with torch.no_grad():
                    tracker.record(sky(), step)
        tracker.fit.values *= self.scale
        return tracker.fit
