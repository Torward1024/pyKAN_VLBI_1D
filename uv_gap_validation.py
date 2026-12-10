"""Blind tests of CREST visibility interpolation for the two original notebooks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from kan import KAN
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
from scipy.spatial import Delaunay, cKDTree

from data_preparation import (add_noise, calculate_features, cross_section, fold_uv,
                              generate_uniform_uv_grid, prepare_visibility_split,
                              select_by_baseline_ranges, visibility_split_indices)


FEATURES = ["U", "V", "Baseline", "Alpha"]
UV = ["U", "V"]
RANGES = [(0.1, 0.2), (0.5, 0.6), (0.7, 0.8)]
LEVELS = (0, 10, 20, 30)
SEEDS = (17, 42, 83)
SPLIT_SEED = 42
VALIDATION = .30
STEPS = 60


def vis(frame):
    return frame.Re.to_numpy() + 1j * frame.Im.to_numpy()


@dataclass
class GapCase:
    name: str
    observed: pd.DataFrame
    hidden: pd.DataFrame
    regions: dict
    angle: float | None = None
    outside_hull: int = 0


def slice_case(observed, hidden, ranges=RANGES, angle=45):
    regions = {f"{lo:.2f}-{hi:.2f}": hidden.Baseline.between(lo, hi).to_numpy()
               for lo, hi in ranges}
    return GapCase("slice", observed, hidden, regions, angle=angle)


def noisy_observations(frame, level, seed):
    train, _ = visibility_split_indices(frame, VALIDATION, SPLIT_SEED)
    noisy = add_noise(frame, level, level, seed, reference=frame.iloc[train])
    return calculate_features(noisy, sort_baselines=False)


def noisy_slice(full_slice, observed, level, seed):
    """Keep the clean hidden values for the original notebook's comparison plots."""
    result = full_slice.copy()
    result.loc[observed.index, ["Re", "Im"]] = noisy_observations(observed, level, seed)[["Re", "Im"]]
    return calculate_features(result, sort_baselines=False)


def geometry_sample(frame, pitch):
    """Pick the actual sample closest to each uv cell centre, using coordinates only."""
    uv = frame[UV].to_numpy()
    keys = np.floor(uv / pitch).astype(int)
    dist = np.sum((uv - (keys + .5) * pitch)**2, axis=1)
    order = np.lexsort((frame.source_row, dist, keys[:, 1], keys[:, 0]))
    first = np.r_[True, np.any(np.diff(keys[order], axis=0) != 0, axis=1)]
    return frame.iloc[order[first]].copy()


def in_training_hull(observed, uv):
    train, _ = visibility_split_indices(observed, VALIDATION, SPLIT_SEED)
    return Delaunay(observed.iloc[train][UV].to_numpy()).find_simplex(uv) >= 0


def canonical_frame(source):
    """Use the real-sky symmetry V(-u,-v) = conj(V(u,v)) for both inputs and labels."""
    frame = source.copy()
    uv, reverse = fold_uv(source[UV].to_numpy())
    frame[UV] = uv
    frame.loc[reverse, "Im"] *= -1
    return calculate_features(frame, sort_baselines=False), reverse


def plane_cases(dense, track_uv, centre=(.35, .20), radii=(.05, .10, .20), pitch=.035):
    """Remove disks and their reflections, then simulate sparse tracks from one CREST sky."""
    frame, _ = canonical_frame(dense.loc[dense.Baseline <= 1.0])
    uv = frame[UV].to_numpy()
    distance = np.linalg.norm(uv - centre, axis=1)

    def make(name, measured, held, groups):
        observed = geometry_sample(frame.loc[measured], pitch)
        inside = in_training_hull(observed, uv[held])
        hidden = frame.loc[held].iloc[inside].copy()
        regions = {label: mask[held][inside] for label, mask in groups.items()}
        return GapCase(name, observed, hidden, regions, outside_hull=int((~inside).sum()))

    cases = []
    for radius in radii:
        held = distance <= radius
        cases.append(make(f"disk_{radius:.2f}", ~held, held, {"common_core": distance <= min(radii)}))
    canonical, _ = fold_uv(track_uv)
    # Use both signs when measuring Euclidean distance across the half-plane seam.
    track_distance = cKDTree(np.vstack([canonical, -canonical])).query(uv)[0]
    groups = {"0.03-0.08": (track_distance >= .03) & (track_distance < .08),
              "0.08-0.16": (track_distance >= .08) & (track_distance < .16),
              "0.16+": track_distance >= .16}
    cases.append(make("RA_tracks", track_distance <= .006, track_distance >= .03, groups))
    return cases


def native_annuli_case(source, ranges=RANGES, pitch=.035):
    """Hide the three original baseline intervals on all native RadioAstron model tracks."""
    frame, _ = canonical_frame(source.loc[source.Baseline <= 1.0])
    # Count each distinct canonical frequency once, including in the test score.
    frame = frame.drop_duplicates(UV, keep="first")
    held, available, _ = select_by_baseline_ranges(frame, ranges=ranges, verbose=False)
    observed = geometry_sample(available, pitch)
    inside = in_training_hull(observed, held[UV].to_numpy())
    hidden = held.iloc[inside].copy()
    regions = {f"{lo:.2f}-{hi:.2f}": hidden.Baseline.between(lo, hi).to_numpy()
               for lo, hi in ranges}
    return GapCase("RA_annuli", observed, hidden, regions, outside_hull=int((~inside).sum()))


def make_kan(seed, device="cpu", width=(4, 12, 12, 2), grid=5):
    return KAN(width=list(width), grid=grid, k=3, seed=seed, device=device,
               symbolic_enabled=False, auto_save=False, save_act=False)


def fit_gap_kan(model, dataset, scaler_y, steps=STEPS):
    """Select a checkpoint using noisy validation data outside the hole."""
    x, y = dataset["train_input"], dataset["train_label"]
    vx, vy = dataset["test_input"], dataset["test_label"]
    scale = torch.as_tensor(scaler_y.scale_, device=y.device, dtype=y.dtype)
    history = {"train_loss": [], "test_loss": []}
    best = np.inf
    for step in range(1, steps + 1):
        if step in (1, 11, 21):
            with torch.no_grad():
                model.update_grid_from_samples(x)
            # Grid changes invalidate the curvature history of L-BFGS.
            optimizer = torch.optim.LBFGS(model.parameters(), max_iter=5, history_size=10,
                                          line_search_fn="strong_wolfe", tolerance_change=1e-10)

        def closure():
            optimizer.zero_grad()
            loss = (model(x) - y).square().mean()
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            train_loss = (model(x) - y).square().mean().sqrt().item()
            residual = model(vx) - vy
            history["train_loss"].append(train_loss)
            history["test_loss"].append(residual.square().mean().sqrt().item())
            error = (residual * scale).square().mean().item()
            if error < best:
                best = error
                history["best_step"] = step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if not np.isfinite(best):
        raise FloatingPointError("No finite KAN validation score")
    model.load_state_dict(best_state)
    return history


def predict_kan(model, frame, scaler_x, scaler_y):
    x = scaler_x.transform(frame[FEATURES].to_numpy())
    device = next(model.parameters()).device
    with torch.no_grad():
        tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        outputs = torch.cat([model(batch).cpu() for batch in tensor.split(1024)])
    re, im = scaler_y.inverse_transform(outputs.numpy()).T
    return re + 1j * im


def fill_disk_grid(model, sx, sy, case, centre, radius, size=65):
    """Predict a regular grid strictly inside a masked disk and its Hermitian reflection."""
    centre = np.asarray(centre)
    bounds = pd.DataFrame([centre-radius, centre+radius], columns=UV)
    grid = generate_uniform_uv_grid(bounds, num_u=size, num_v=size)
    uv = grid[UV].to_numpy()
    grid = grid.loc[(np.linalg.norm(uv-centre, axis=1) < radius) & in_training_hull(case.observed, uv)]
    z = predict_kan(model, grid, sx, sy)
    uv = grid[UV].to_numpy()
    both = pd.DataFrame(np.vstack([uv, -uv]), columns=UV)
    both["Re_KAN"] = np.r_[z.real, z.real]
    both["Im_KAN"] = np.r_[z.imag, -z.imag]
    return both


def saved_predictions(source, archive_path, case_name):
    """Look up withheld rows in the original table and restore its signed uv convention."""
    with np.load(archive_path) as archive:
        rows = archive[f"{case_name}_source_row"]
        frame = source.set_index("source_row").loc[rows, ["U", "V", "Re", "Im"]].copy()
        _, reverse = fold_uv(frame[UV].to_numpy())
        for method in ("KAN", "linear", "RBF"):
            pred = archive[f"{case_name}_{method}"]
            if case_name != "slice":
                pred = np.where(reverse, pred.conj(), pred)
            frame[f"Re_{method}"], frame[f"Im_{method}"] = pred.real, pred.imag
    return frame


def controls(case, train, validation):
    train_uv, test_uv = train[UV].to_numpy(), case.hidden[UV].to_numpy()
    z = vis(train)
    if case.angle is None:
        linear = LinearNDInterpolator(train_uv, z)(test_uv)
    else:
        direction = np.array([np.cos(np.deg2rad(case.angle)), np.sin(np.deg2rad(case.angle))])
        proj = train_uv @ direction
        knots, ids, counts = np.unique(proj, return_inverse=True, return_counts=True)
        means = (np.bincount(ids, weights=z.real) + 1j*np.bincount(ids, weights=z.imag)) / counts
        linear = np.interp(test_uv @ direction, knots, means, left=np.nan, right=np.nan)
    if not np.isfinite(linear).all():
        raise ValueError("A scored point lies outside the linear interpolator's support")
    val_uv, val_z = validation[UV].to_numpy(), vis(validation)
    trials = {}
    for smoothing in (1e-8, .01, .1, 1.):
        rbf = RBFInterpolator(train_uv/.1, z, kernel="thin_plate_spline",
                              neighbors=min(32, len(train)), smoothing=smoothing)
        trials[smoothing] = np.linalg.norm(rbf(val_uv/.1) - val_z)
    smoothing = min(trials, key=trials.get)
    rbf = RBFInterpolator(train_uv/.1, z, kernel="thin_plate_spline",
                          neighbors=min(32, len(train)), smoothing=smoothing)
    return {"linear": linear, "RBF": rbf(test_uv/.1)}, smoothing


def gap_scores(case, predictions, noise, seed, step, smoothing):
    target = vis(case.hidden)
    regions = {"all": np.ones(len(target), dtype=bool), **case.regions}
    rows = []
    for label, mask in regions.items():
        true = target[mask]
        for method, pred in predictions.items():
            estimate = pred[mask]
            error = estimate - true
            phase = np.angle(estimate * true.conj())
            usable = (abs(estimate) > 0) & (abs(true) > 0)
            phase_rms = (np.sqrt(np.average(phase[usable]**2, weights=abs(true[usable])**2))
                         if usable.any() else np.nan)
            denom = np.linalg.norm(true)
            rows.append({"case": case.name, "region": label, "noise_pct": noise,
                         "seed": seed, "method": method, "n": int(mask.sum()),
                         "complex_nrmse": np.linalg.norm(error) / denom if denom else np.nan,
                         "complex_rmse": np.sqrt(np.mean(abs(error)**2)),
                         "amp_nrmse": np.linalg.norm(abs(estimate)-abs(true))/denom if denom else np.nan,
                         "phase_wrms_deg": np.rad2deg(phase_rms),
                         "best_step": step if method.startswith("KAN") else np.nan,
                         "smoothing": smoothing if method.startswith("RBF") else np.nan})
    return pd.DataFrame(rows)


def compare_gap(case, observed, prediction, noise, seed, step):
    train, valid = visibility_split_indices(observed, VALIDATION, SPLIT_SEED)
    predictions, smoothing = controls(case, observed.iloc[train], observed.iloc[valid])
    predictions["KAN"] = prediction
    scores = gap_scores(case, predictions, noise, seed, step, smoothing)
    scores["n_train"], scores["n_validation"] = len(train), len(valid)
    scores["outside_hull"] = case.outside_hull
    return scores, predictions


def run_case(case, level, seed, steps=STEPS, device="cpu"):
    observed = noisy_observations(case.observed, level, seed)
    dataset, sx, sy = prepare_visibility_split(observed, VALIDATION, SPLIT_SEED, device)
    model = make_kan(seed, device)
    history = fit_gap_kan(model, dataset, sy, steps)
    prediction = predict_kan(model, case.hidden, sx, sy)
    return compare_gap(case, observed, prediction, level, seed, history["best_step"])


def check_slice_symmetry(source, output, device="cpu"):
    """Paired ablation on the same visible rows, with a second slice at 75 degrees."""
    from threadpoolctl import threadpool_limits

    output = Path(output)
    primary = pd.read_csv(output / "metrics_by_seed.csv").assign(angle_deg=45)
    records = [primary]
    examples = {}
    with threadpool_limits(limits=1):
        for angle, levels in [(45, LEVELS), (75, (10,))]:
            cut = cross_section(source, .01, angle)[0]
            hidden, observed, ranges = select_by_baseline_ranges(cut, ranges=RANGES, verbose=False)
            case = slice_case(observed, hidden, ranges, angle)
            # No hidden visibility enters the model or its scalers.
            test_uv, reverse = fold_uv(case.hidden[UV].to_numpy())
            test_features = case.hidden[FEATURES].copy()
            test_features[UV] = test_uv
            test_features["Alpha"] = np.arctan2(test_uv[:, 1], test_uv[:, 0])
            for level in levels:
                for seed in SEEDS:
                    if angle != 45:
                        raw_scores, _ = run_case(case, level, seed, device=device)
                        records.append(raw_scores.assign(angle_deg=angle))
                    paired, _ = canonical_frame(noisy_observations(observed, level, seed))
                    data, sx, sy = prepare_visibility_split(paired, VALIDATION, SPLIT_SEED, device)
                    model = make_kan(seed, device)
                    history = fit_gap_kan(model, data, sy)
                    train, valid = visibility_split_indices(paired, VALIDATION, SPLIT_SEED)
                    folded_case = GapCase("slice", paired, test_features, case.regions, angle=angle)
                    models, smoothing = controls(folded_case, paired.iloc[train], paired.iloc[valid])
                    models["KAN"] = predict_kan(model, test_features, sx, sy)
                    estimates = {m + "_folded": np.where(reverse, z.conj(), z) for m, z in models.items()}
                    scores = gap_scores(case, estimates, level, seed, history["best_step"], smoothing)
                    scores["n_train"], scores["n_validation"] = len(data["train_input"]), len(data["test_input"])
                    scores["outside_hull"] = 0
                    records.append(scores.assign(angle_deg=angle))
                    if (level, seed) == (10, 42):
                        examples[f"slice_{angle}"] = estimates["KAN_folded"]
                        examples[f"slice_{angle}_source_row"] = hidden.source_row.to_numpy()
                print(f"Folded KAN, {angle} degrees, noise {level}% complete", flush=True)
    scores = pd.concat(records, ignore_index=True)
    scores.to_csv(output / "symmetry_by_seed.csv", index=False, float_format="%.9g")
    np.savez_compressed(output / "symmetry_predictions_10pct_seed42.npz", **examples)
    return scores


def original_budget(case, level, output, seed=42, steps=1000, device="cpu", prediction_path=None):
    """Repeat the notebook's native pyKAN fit and score the last and best-validation states."""
    import contextlib
    import os
    from threadpoolctl import threadpool_limits

    observed = noisy_observations(case.observed, level, seed)
    data, sx, sy = prepare_visibility_split(observed, VALIDATION, SPLIT_SEED, device)
    model = make_kan(seed, device)
    scale = torch.as_tensor(sy.scale_, dtype=data["test_label"].dtype, device=device)
    best = np.inf
    step, best_step, best_state = 0, 0, None

    def validation_power():
        nonlocal step, best, best_step, best_state
        step += 1
        if step == 1 or step % 10 == 0 or step == steps:
            with torch.no_grad():
                residual = (model(data["test_input"]) - data["test_label"]) * scale
                value = residual.square().mean().item()
                if value < best:
                    best, best_step = value, step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if step % 250 == 0:
            print(f"{case.name}, noise {level}%: {step}/{steps}", flush=True)
        return torch.tensor(best)

    with threadpool_limits(limits=1), open(os.devnull, "w") as log, contextlib.redirect_stderr(log):
        model.fit(data, opt="LBFGS", steps=steps, update_grid=True, log=steps,
                  metrics=[validation_power])
    tables, predictions = [], {}
    for name, iteration in [("KAN_final", steps), ("KAN_validation", best_step)]:
        if name == "KAN_validation":
            model.load_state_dict(best_state)
        pred = predict_kan(model, case.hidden, sx, sy)
        predictions[name] = pred
        rows = gap_scores(case, {name: pred}, level, seed, iteration, np.nan)
        rows["best_step"] = iteration
        tables.append(rows)
    scores = pd.concat(tables, ignore_index=True)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path, index=False, float_format="%.9g")
    if prediction_path is not None:
        np.savez_compressed(prediction_path, source_row=case.hidden.source_row.to_numpy(), **predictions)
    return scores


def sweep(cases, output, existing=None, device="cpu"):
    """Reuse the fits made in the notebook and repeat the protocol at three seeds."""
    from threadpoolctl import threadpool_limits

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    existing = {} if existing is None else existing
    tables, examples, archive = [], {}, {}
    with threadpool_limits(limits=1):
        for case in cases:
            for level in LEVELS:
                for seed in SEEDS:
                    key = (case.name, level, seed)
                    scores, predictions = (existing[key] if key in existing else
                                           run_case(case, level, seed, device=device))
                    tables.append(scores)
                    if (level, seed) == (10, 42):
                        examples[case.name] = predictions
                        archive[case.name + "_source_row"] = case.hidden.source_row.to_numpy()
                        for method, pred in predictions.items():
                            archive[f"{case.name}_{method}"] = pred
                print(f"{case.name}, noise {level}%: three runs complete", flush=True)
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(output / "metrics_by_seed.csv", index=False, float_format="%.9g")
    medians = (metrics.groupby(["case", "region", "noise_pct", "method"], sort=False)
               .agg(n=("n", "first"), median=("complex_nrmse", "median"),
                    minimum=("complex_nrmse", "min"), maximum=("complex_nrmse", "max"),
                    amp_nrmse=("amp_nrmse", "median"), phase_wrms_deg=("phase_wrms_deg", "median"))
               .reset_index())
    medians.to_csv(output / "summary.csv", index=False, float_format="%.9g")
    np.savez_compressed(output / "predictions_10pct_seed42.npz", **archive)
    return medians, examples
