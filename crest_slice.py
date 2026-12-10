"""Blind interpolation within a selected CREST strip using only the flanks of each hole."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits

from data_preparation import (cross_section, scale_visibility_arrays, select_by_baseline_ranges,
                              visibility_split_indices)
from uv_gap_validation import (GapCase, RANGES, SEEDS, SPLIT_SEED, UV, VALIDATION, fit_gap_kan,
                               gap_scores, make_kan, noisy_observations, run_case, slice_case, vis)


def strip_coordinate(frame, angle):
    """Project onto the slice and identify values to conjugate onto its positive ray."""
    radians = np.deg2rad(angle)
    signed = frame[UV].to_numpy() @ np.array([np.cos(radians), np.sin(radians)])
    return abs(signed)[:, None], signed < 0


def flank_indices(observed, train, valid, lo, hi):
    width = hi - lo
    near = observed.Baseline.between(lo - 2*width, hi + 2*width).to_numpy()
    outside = ~observed.Baseline.between(lo, hi).to_numpy()
    return train[(near & outside)[train]], valid[(near & outside)[valid]]


def local_controls(x, z, train, valid, target):
    # Exact repeats of a projected coordinate contribute their mean to both interpolants.
    knots, groups, counts = np.unique(x[train, 0], return_inverse=True, return_counts=True)
    means = (np.bincount(groups, weights=z[train].real) +
             1j*np.bincount(groups, weights=z[train].imag)) / counts
    linear = np.interp(target[:, 0], knots, means, left=np.nan, right=np.nan)
    if not np.isfinite(linear).all():
        raise ValueError("The chosen flanks do not bracket every test projection")
    best, smoothing, rbf = np.inf, None, None
    for trial in (1e-8, .01, .1, 1.):
        model = RBFInterpolator(knots[:, None]/.1, means, kernel="thin_plate_spline",
                                neighbors=min(32, len(knots)), smoothing=trial)
        error = np.linalg.norm(model(x[valid]/.1) - z[valid])
        if error < best:
            best, smoothing, rbf = error, trial, model
    return {"linear_local": linear, "RBF_local": rbf(target/.1)}, smoothing


def run_local_slices(source, output, device="cpu"):
    """Use a fixed recipe at 45, 75 and 105 degrees, with three paired noise realisations."""
    output = Path(output)
    reference = pd.read_csv(output / "symmetry_by_seed.csv")
    reference = reference[(reference.noise_pct == 10) & (reference.region != "all") &
                          reference.method.isin(["KAN", "linear", "RBF"])]
    tables, archive = [reference], {}
    with threadpool_limits(limits=1):
        for angle in (45, 75, 105):
            cut = cross_section(source, .01, angle)[0]
            hidden, observed, ranges = select_by_baseline_ranges(cut, ranges=RANGES, verbose=False)
            case = slice_case(observed, hidden, ranges, angle)
            train, valid = visibility_split_indices(observed, VALIDATION, SPLIT_SEED)
            x, flip = strip_coordinate(observed, angle)
            xt, flip_test = strip_coordinate(hidden, angle)
            archive[f"a{angle}_source_row"] = hidden.source_row.to_numpy()
            for seed in SEEDS:
                if angle == 105:
                    scores, _ = run_case(case, 10, seed, device=device)
                    tables.append(scores[scores.region != "all"].assign(angle_deg=angle))
                observed_noisy = noisy_observations(observed, 10, seed)
                z = np.where(flip, vis(observed_noisy).conj(), vis(observed_noisy))
                targets = np.column_stack([z.real, z.imag])
                for (lo, hi), (region, mask) in zip(ranges, case.regions.items()):
                    training, validating = flank_indices(observed, train, valid, lo, hi)
                    data, sx, sy = scale_visibility_arrays(x, targets, training, validating, device)
                    model = make_kan(seed, device, width=(1, 8, 2), grid=4)
                    history = fit_gap_kan(model, data, sy)
                    points = xt[mask]
                    with torch.no_grad():
                        tensor = torch.as_tensor(sx.transform(points), dtype=torch.float32, device=device)
                        re, im = sy.inverse_transform(model(tensor).cpu().numpy()).T
                    estimates, smooth = local_controls(x, z, training, validating, points)
                    estimates["KAN_local"] = re + 1j*im
                    estimates = {m: np.where(flip_test[mask], a.conj(), a) for m, a in estimates.items()}
                    part = GapCase("slice", observed_noisy, hidden.loc[mask], {}, angle=angle)
                    scores = gap_scores(part, estimates, 10, seed, history["best_step"], smooth)
                    tables.append(scores.assign(region=region, angle_deg=angle, n_train=len(training),
                                                n_validation=len(validating), outside_hull=0))
                    if seed == 42:
                        for method, a in estimates.items():
                            key = f"a{angle}_{method}"
                            if key not in archive:
                                archive[key] = np.full(len(hidden), np.nan + 1j*np.nan)
                            archive[key][mask] = a
            print(f"Local flanks at {angle} degrees complete", flush=True)
    for key, values in archive.items():
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Incomplete example: {key}")
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output / "local_by_seed.csv", index=False, float_format="%.9g")
    np.savez_compressed(output / "local_predictions_10pct_seed42.npz", **archive)
    return result
