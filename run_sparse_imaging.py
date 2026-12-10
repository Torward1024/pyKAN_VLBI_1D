"""Blocked evaluation on a portable track simulation or the local RadioAstron tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from scipy.special import chndtr, j1
from threadpoolctl import threadpool_limits

from vlbi_imaging import ImageProblem, UVCells, fit_uv_kan, gaussian_pixel_flux, nrmse, sky_axis


SEED = 42
SMOOTH_FWHM = 0.24
# Flux, centre, major/minor Gaussian sigmas and rotation (radians).
JET = [(0.55, 0.10, -0.04, 0.10, 0.060, -0.3),
       (0.28, -0.22, 0.12, 0.19, 0.085, -0.45),
       (0.17, -0.62, 0.32, 0.25, 0.12, -0.45)]
OUTER, INNER, HOLE_X, HOLE_Y, EDGE = 0.40, 0.27, 0.09, 0.065, 0.04


def toy_tracks():
    """Short projected arcs plus two long arcs, in nominal Earth-diameter units."""
    uv = []
    for i, length in enumerate([0.10, 0.24, 0.41, 0.62, 0.80, 0.96, 3.2, 5.8]):
        angle = np.linspace(-0.75, 0.65, 180) + i * 0.43
        u = length * np.cos(angle)
        v = length * (0.48 * np.sin(angle) + 0.12)
        pa = 0.63 * i
        uv.append(np.column_stack([u * np.cos(pa) - v * np.sin(pa),
                                   u * np.sin(pa) + v * np.cos(pa)]))
    return np.concatenate(uv)


def analytic_visibilities(name, uv):
    """Continuous sky transform, independent of the reconstruction pixel grid."""
    u, v = uv.T
    if name == "core_jet":
        vis = np.zeros(len(u), dtype=complex)
        for flux, x, y, sx, sy, angle in JET:
            a = u * np.cos(angle) + v * np.sin(angle)
            b = -u * np.sin(angle) + v * np.cos(angle)
            vis += flux * np.exp(-2*np.pi**2 * ((sx*a)**2 + (sy*b)**2)
                                 - 2j*np.pi * (u*x + v*y))
        return vis
    if name != "crescent":
        raise ValueError(f"Unknown sky {name}")
    radius = np.hypot(u, v)

    def disk(r):
        z = 2*np.pi*r*radius
        return r**2 * np.divide(2*j1(z), z, out=np.ones_like(z), where=z != 0)

    hole_phase = np.exp(-2j*np.pi * (u*HOLE_X + v*HOLE_Y))
    return ((disk(OUTER) - disk(INNER) * hole_phase) / (OUTER**2 - INNER**2)
            * np.exp(-2*np.pi**2 * EDGE**2 * radius**2))


def reference_image(name, axis, subpixels=12):
    """Integrate the independent continuous truth over output pixels by supersampling."""
    dx = axis[1] - axis[0]
    fine = (axis[:, None] + dx * ((np.arange(subpixels) + 0.5) / subpixels - 0.5)).ravel()
    x, y = np.meshgrid(fine, fine)
    image = np.zeros_like(x)
    if name == "core_jet":
        for flux, cx, cy, sx, sy, angle in JET:
            a = (x-cx)*np.cos(angle) + (y-cy)*np.sin(angle)
            b = -(x-cx)*np.sin(angle) + (y-cy)*np.cos(angle)
            image += flux * np.exp(-0.5*((a/sx)**2 + (b/sy)**2)) / (2*np.pi*sx*sy)
    elif name == "crescent":
        # A disk convolved with an isotropic Gaussian is the probability mass
        # of that Gaussian inside the disk (a noncentral chi-square CDF).
        disk = chndtr((OUTER/EDGE)**2, 2, (x*x + y*y)/EDGE**2)
        hole = chndtr((INNER/EDGE)**2, 2, ((x-HOLE_X)**2 + (y-HOLE_Y)**2)/EDGE**2)
        image = (disk - hole) / (np.pi * (OUTER**2 - INNER**2))
    else:
        raise ValueError(f"Unknown sky {name}")
    return image.reshape(len(axis), subpixels, len(axis), subpixels).mean((1, 3)) * dx**2


def read_table(path):
    table = pd.read_csv(path, sep=r"\s+", usecols=["U", "V", "Re", "Im"])
    return table[["U", "V"]].to_numpy(), table.Re.to_numpy() + 1j * table.Im.to_numpy()


def datasets(geometry, data_dir, axis):
    measured = None
    if geometry == "radioastron":
        uv, measured = read_table(data_dir / "M87_L_band_RA_dataset.txt")
    elif geometry == "demo":
        uv = toy_tracks()
    else:
        raise ValueError(f"Unknown geometry {geometry}")
    cells = UVCells(uv)
    cases = {}
    for i, name in enumerate(["core_jet", "crescent"]):
        clean = cells.mean_unique(analytic_visibilities(name, cells.unique))
        rng = np.random.default_rng(SEED + i)
        # Independent noise in each quadrature of the binned measurement, unit total flux.
        noise = 0.01 * (rng.standard_normal(len(clean)) + 1j * rng.standard_normal(len(clean)))
        cases[name] = (clean + noise, reference_image(name, axis))
    if measured is not None:
        cases["M87_L"] = (cells.observed(measured), None)
        other = data_dir / "RA-UV_CRES-analitic.txt"
        if other.is_file():
            uv_model, values = read_table(other)
            if not np.array_equal(uv, uv_model):
                raise ValueError(f"{other.name} has different coordinates or row order")
            cases["local_crescent"] = (cells.observed(values), None)
    return cells, cases


def smoothed(image, axis):
    sigma = SMOOTH_FWHM / (np.sqrt(8*np.log(2)) * (axis[1] - axis[0]))
    return gaussian_filter(image, sigma, mode="constant")


def score(target, pred, long_mask):
    return {"vis_nrmse": nrmse(pred, target),
            "short_nrmse": nrmse(pred[~long_mask], target[~long_mask]),
            "long_nrmse": nrmse(pred[long_mask], target[long_mask])}


METHODS = ("uv_KAN", "pixel_TV", "sky_KAN")


def fit_fold(target, cells, matrix, axis, folds, fold, steps, methods=METHODS):
    test = folds == fold
    valid = folds == (fold + 1) % (folds.max() + 1)
    train = ~(test | valid)
    problem = ImageProblem(matrix, target, cells.centres, axis, train, valid)
    fits = {}
    if "uv_KAN" in methods:
        fits["uv_KAN"] = fit_uv_kan(cells.centres, target, train, valid, steps=steps)
    if "pixel_TV" in methods:
        fits["pixel_TV"] = problem.fit_pixels(steps)
    if "sky_KAN" in methods:
        fits["sky_KAN"] = problem.fit_kan(steps=steps)
    return fits, train, valid, test


def evaluate(name, target, truth, cells, matrix, axis, folds, steps, methods=METHODS):
    out_of_fold = {m: np.zeros_like(target) for m in methods}
    records = []
    long = np.linalg.norm(cells.centres, axis=1) > 1
    for fold in range(folds.max() + 1):
        fits, train, valid, test = fit_fold(target, cells, matrix, axis, folds, fold, steps, methods)
        for method, fit in fits.items():
            image = None if method == "uv_KAN" else fit.values
            pred = fit.values[test] if image is None else matrix[test] @ image.ravel()
            out_of_fold[method][test] = pred
            row = {"case": name, "method": method, "fold": fold, "steps": fit.steps,
                   "train_cells": int(train.sum()), "valid_cells": int(valid.sum()),
                   "test_cells": int(test.sum()), "long_test_cells": int(long[test].sum()),
                   **score(target[test], pred, long[test])}
            if truth is not None and image is not None:
                row["image_nrmse"] = nrmse(image, truth)
                row["smooth_image_nrmse"] = nrmse(smoothed(image, axis), smoothed(truth, axis))
            records.append(row)
        print(f"{name} | fold {fold+1}/{folds.max()+1} complete", flush=True)
    details = pd.DataFrame(records)
    summary = []
    images = {}
    if truth is not None:
        images["truth"] = truth
    # All-data display products use the median validation-selected iteration count.
    full = ImageProblem(matrix, target, cells.centres, axis, np.ones(len(target), dtype=bool))
    for method in methods:
        subset = details[details.method == method]
        row = {"case": name, "method": method, **score(target, out_of_fold[method], long)}
        if method != "uv_KAN":
            budget = int(subset.steps.median())
            refit = full.fit_pixels(budget) if method == "pixel_TV" else full.fit_kan(steps=budget)
            images[method] = refit.values
            row["refit_steps"] = refit.steps
            if truth is not None:
                for metric in ["image_nrmse", "smooth_image_nrmse"]:
                    row[metric] = subset[metric].mean()
        summary.append(row)
    return details, pd.DataFrame(summary), images


def plot_maps(axis, uv, folds, maps, gaussian_sigma=None):
    fig, axes = plt.subplots(len(maps), 3, figsize=(10.2, 2.95*len(maps)), squeeze=False,
                             layout="constrained")
    title = f"Full-data reconstructions with common Gaussian smoothing (FWHM {SMOOTH_FWHM} λ/D⊕)"
    if gaussian_sigma is not None:
        title += f"\nExtended sky model with Gaussian component width σ = {gaussian_sigma} λ/D⊕"
    fig.suptitle(title)
    dx = axis[1] - axis[0]
    extent = (axis[0]-dx/2, axis[-1]+dx/2) * 2
    names = {"core_jet": "Core + jet", "crescent": "Crescent",
             "M87_L": "M87 L band", "local_crescent": "Local crescent model"}
    for row, (name, images) in zip(axes, maps.items()):
        vmax = max(smoothed(im, axis).max() for im in images.values())
        for ax, key, title in zip(row, ["truth", "pixel_TV", "sky_KAN"],
                                  ["Input sky", "Pixel TV", "Sky KAN"]):
            if key not in images:
                for i in np.unique(folds):
                    coords = uv[folds == i]
                    ax.scatter(*coords.T, s=1.8, color=f"C{i}")
                    ax.scatter(*(-coords).T, s=1.8, color=f"C{i}")
                ax.set(xlabel="u (ED)", ylabel="v (ED)", title=f"{names[name]} · five test folds",
                       aspect="equal")
            else:
                im = ax.imshow(smoothed(images[key], axis), origin="lower", extent=extent,
                               vmin=0, vmax=vmax, cmap="inferno", interpolation="nearest")
                ax.set(xlabel="l (λ/D⊕)", ylabel="m (λ/D⊕)", title=f"{names[name]} · {title}")
        fig.colorbar(im, ax=row[-2:], shrink=0.78, label="Flux / pixel")
    return fig


def run(geometry="demo", data_dir=Path("data"), output=None, steps=250, pixel_only=False,
        wide_field=False):
    if steps < 1:
        raise ValueError("steps must be positive")
    if output is None:
        output = Path("results") / geometry
        if wide_field:
            output = output / "wide_field"
        if pixel_only:
            output = output / f"pixel_{steps}"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if wide_field and geometry != "radioastron":
        raise ValueError("The extended-source check uses the supplied RadioAstron tables")
    axis = sky_axis(fov=12.0) if wide_field else sky_axis()
    cells, cases = datasets(geometry, data_dir, axis)
    folds = cells.spatial_folds()
    sigma = 0.5 if wide_field else None
    matrix = cells.fourier_matrix(axis, gaussian_sigma=sigma)
    methods = METHODS
    if wide_field:
        cases = {name: pair for name, pair in cases.items() if pair[1] is None}
        methods = ("pixel_TV", "sky_KAN")
    if pixel_only:
        methods = ("pixel_TV",)
    print(f"{len(cells.reverse)} rows, {len(cells.unique)} unique canonical uv, "
          f"{len(cells.keys)} cells, {len(np.unique(cells.keys//5, axis=0))} blocks", flush=True)
    details, summaries, maps = [], [], {}
    with threadpool_limits(limits=1):
        for name, (target, truth) in cases.items():
            detail, overall, maps[name] = evaluate(name, target, truth, cells, matrix, axis,
                                                    folds, steps, methods)
            if wide_field:
                maps[name] = {m: gaussian_pixel_flux(im, axis, sigma) for m, im in maps[name].items()}
            details.append(detail)
            summaries.append(overall)
    output.mkdir(parents=True, exist_ok=True)
    details = pd.concat(details, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    details.to_csv(output / "folds.csv", index=False, float_format="%.8g")
    summary.to_csv(output / "summary.csv", index=False, float_format="%.8g")
    np.savez_compressed(output / "maps.npz", axis=axis, **{
        f"{case}_{method}": img for case, images in maps.items() for method, img in images.items()})
    if not pixel_only:
        fig = plot_maps(axis, cells.centres, folds, maps, gaussian_sigma=sigma)
        fig.savefig(output / "comparison.png", dpi=150)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=["demo", "radioastron"], default="demo")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--pixel-only", action="store_true",
                        help="Run the nonnegative pixel solver alone for a convergence check")
    parser.add_argument("--wide-field", action="store_true",
                        help="Test a diffuse sky of Gaussian components on the two supplied tables")
    args = parser.parse_args()
    summary = run(args.geometry, args.data_dir, args.output, args.steps, args.pixel_only,
                  args.wide_field)
    print(summary.round(4).to_string(index=False))
