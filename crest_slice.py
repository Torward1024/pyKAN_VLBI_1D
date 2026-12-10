"""Blind interpolation within a selected CREST strip using only the flanks of each hole."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits

from data_preparation import (add_noise, cross_section, scale_visibility_arrays, select_by_baseline_ranges,
                              visibility_split_indices)
from uv_gap_validation import (GapCase, RANGES, SEEDS, SPLIT_SEED, UV, VALIDATION, fit_gap_kan,
                               gap_scores, make_kan, noisy_observations, predict_kan, run_case, slice_case, vis)


def strip_coordinate(frame, angle):
    """Project onto the slice and identify values to conjugate onto its positive ray."""
    radians = np.deg2rad(angle)
    signed = frame[UV].to_numpy() @ np.array([np.cos(radians), np.sin(radians)])
    return abs(signed)[:, None], signed < 0


def predict_slice_line(model, scaler_x, scaler_y, angle, ranges=RANGES, points_per_gap=201):
    """Predict complex visibilities on the centre line of every gap, on both signed rays."""
    radius = np.concatenate([np.linspace(lo, hi, points_per_gap) for lo, hi in ranges])
    signed = np.r_[-radius[::-1], radius]
    theta = np.deg2rad(angle)
    line = pd.DataFrame({"U": signed*np.cos(theta), "V": signed*np.sin(theta),
                         "Baseline": abs(signed), "Projected_ED": signed})
    line["Alpha"] = np.arctan2(line.V, line.U)
    z = predict_kan(model, line, scaler_x, scaler_y)
    line["Re_KAN"], line["Im_KAN"] = z.real, z.imag
    line["Amplitude_KAN"], line["Phase_deg_KAN"] = abs(z), np.angle(z, deg=True)
    return line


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


def flank_predictions(x, z, training, validating, points, seed, device):
    targets = np.column_stack([z.real, z.imag])
    data, sx, sy = scale_visibility_arrays(x, targets, training, validating, device)
    model = make_kan(seed, device, width=(1, 8, 2), grid=4)
    history = fit_gap_kan(model, data, sy)
    with torch.no_grad():
        tensor = torch.as_tensor(sx.transform(points), dtype=torch.float32, device=device)
        re, im = sy.inverse_transform(model(tensor).cpu().numpy()).T
    estimates, smoothing = local_controls(x, z, training, validating, points)
    estimates["KAN_local"] = re + 1j*im
    return estimates, history["best_step"], smoothing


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
                for (lo, hi), (region, mask) in zip(ranges, case.regions.items()):
                    training, validating = flank_indices(observed, train, valid, lo, hi)
                    estimates, step, smooth = flank_predictions(x, z, training, validating, xt[mask], seed, device)
                    estimates = {m: np.where(flip_test[mask], a.conj(), a) for m, a in estimates.items()}
                    part = GapCase("slice", observed_noisy, hidden.loc[mask], {}, angle=angle)
                    scores = gap_scores(part, estimates, 10, seed, step, smooth)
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


def check_gap_width(source, output, device="cpu"):
    """Move both edges around 0.55 ED; keep the central targets and measurement noise paired."""
    centre, widths = .55, (.05, .10, .20)
    core = (centre-widths[0]/2, centre+widths[0]/2)
    strip = cross_section(source, .01, 45)[0]
    held, available, _ = select_by_baseline_ranges(strip, ranges=[RANGES[0], core, RANGES[2]],
                                                    verbose=False)
    hidden = held.loc[held.Baseline.between(*core)]
    train, valid = visibility_split_indices(available, VALIDATION, SPLIT_SEED)
    radius = available.Baseline.to_numpy()
    beyond_widest = (radius < centre-widths[-1]/2) | (radius > centre+widths[-1]/2)
    # One noise draw for each available coordinate. No target in the widest gap sets its scale.
    reference = available.iloc[train[beyond_widest[train]]]
    x, flip = strip_coordinate(available, 45)
    target, reverse = strip_coordinate(hidden, 45)
    case = GapCase("slice_width", available, hidden, {}, angle=45)
    tables = []
    example = {"source_row": hidden.source_row.to_numpy()}
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            noisy = add_noise(available, 10, 10, seed, reference=reference)
            z = np.where(flip, vis(noisy).conj(), vis(noisy))
            for width in widths:
                low, high = centre-width/2, centre+width/2
                allowed = (radius >= .30) & (radius <= .80) & ((radius < low) | (radius > high))
                tr, va = train[allowed[train]], valid[allowed[valid]]
                estimates, step, smoothing = flank_predictions(x, z, tr, va, target, seed, device)
                estimates = {m: np.where(reverse, a.conj(), a) for m, a in estimates.items()}
                scores = gap_scores(case, estimates, 10, seed, step, smoothing)
                tables.append(scores.assign(width_ED=width, n_train=len(tr), n_validation=len(va),
                                            left_edge_ED=radius[tr][radius[tr]<low].max(),
                                            right_edge_ED=radius[tr][radius[tr]>high].min()))
                if seed == 42:
                    example.update({f"w{width:.2f}_{m}": a for m, a in estimates.items()})
            print(f"Three widths at seed {seed} complete", flush=True)
    result = pd.concat(tables, ignore_index=True)
    output = Path(output)
    result.to_csv(output / "width_by_seed.csv", index=False, float_format="%.9g")
    np.savez_compressed(output / "width_predictions_10pct_seed42.npz", **example)
    return result
