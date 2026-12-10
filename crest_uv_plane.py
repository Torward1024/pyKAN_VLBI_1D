"""Out-of-fold predictions at every original CREST coordinate and a signed full-field grid."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from threadpoolctl import threadpool_limits

from data_preparation import fold_uv, prepare_visibility_split, visibility_split_indices
from uv_gap_validation import (GapCase, SPLIT_SEED, UV, VALIDATION, canonical_frame, controls,
                               fit_gap_kan, geometry_sample, make_kan, noisy_observations,
                               predict_kan, vis)


def tile_fold(uv, width=.20):
    """Assign an entire square and its reflection to one fold, independent of labels."""
    half, _ = fold_uv(uv)
    ix, iy = np.floor(half / width).astype(int).T
    return (ix + 2*iy) % 5


def full_grid(model, sx, sy, measured_hull, source_hull, bound, size=181):
    # Integer indices keep opposite grid nodes exact negatives, even on tile boundaries.
    axis = (2*np.arange(size) - (size - 1)) * (bound / (size - 1))
    u, v = np.meshgrid(axis, axis)
    points = np.column_stack([u.ravel(), v.ravel()])
    half, reverse = fold_uv(points)
    features = pd.DataFrame(half, columns=UV)
    features["Baseline"] = np.hypot(half[:, 0], half[:, 1])
    features["Alpha"] = np.arctan2(half[:, 1], half[:, 0])
    pred = predict_kan(model, features, sx, sy)
    pred = np.where(reverse, pred.conj(), pred)
    pred[(points == 0).all(axis=1)] = pred[(points == 0).all(axis=1)].real
    # Keep conjugate pairs only when both positions are inside the signed sample hull.
    footprint = ((source_hull.find_simplex(points) >= 0) &
                 (source_hull.find_simplex(-points) >= 0))
    inside = measured_hull.find_simplex(half) >= 0
    pred[~footprint] = np.nan
    return {"u": axis, "v": axis, "V_KAN": pred.reshape(u.shape),
            "in_source_hull": footprint.reshape(u.shape), "in_train_hull": inside.reshape(u.shape),
            "is_hidden_tile": (tile_fold(points) == 0).reshape(u.shape)}


def _scores(truth, predictions, radius, inside, fold):
    rows = []
    bands = {"all": np.ones(len(truth), bool), "0-1": radius <= 1,
             "1-2": (radius > 1) & (radius <= 2), "2+": radius > 2}
    for domain, support in [("inside", inside), ("outside", ~inside)]:
        for band, mask in bands.items():
            select = support & mask
            if not select.any():
                continue
            reference = truth[select]
            power = np.sqrt(np.mean(abs(reference)**2))
            for method, values in predictions.items():
                estimate = values[select]
                if not np.isfinite(estimate).all():  # linear/RBF comparisons use the inner hull
                    continue
                rms = np.sqrt(np.mean(abs(estimate-reference)**2))
                rows.append({"fold": fold, "support": domain, "baseline_ED": band, "method": method,
                             "n": len(reference), "target_rms": power, "complex_rmse": rms,
                             "complex_nrmse": rms / power if power else np.nan})
    return rows


def evaluate_full_plane(source, output, level=10, seed=42, device="cpu"):
    """Hold out every measured point once, covering all radii and position angles."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame, flip = canonical_frame(source)
    uv = frame[UV].to_numpy()
    folds = tile_fold(uv)
    pred = {m: np.full(len(frame), np.nan + 1j*np.nan) for m in ("KAN", "linear", "RBF")}
    supported = np.zeros(len(frame), bool)
    counts, scores = [], []
    with threadpool_limits(limits=1):
        for fold in range(5):
            test = folds == fold
            available = frame.loc[~test]
            # Fine uv sampling in the signal-bearing centre, coarser sampling on long baselines.
            observed = pd.concat([geometry_sample(available[available.Baseline <= 1], .035),
                                  geometry_sample(available[available.Baseline > 1], .10)])
            noisy = noisy_observations(observed, level, seed)
            train, valid = visibility_split_indices(noisy, VALIDATION, SPLIT_SEED)
            training_hull = Delaunay(noisy.iloc[train][UV].to_numpy())
            keep = training_hull.find_simplex(uv[test]) >= 0
            supported[test] = keep
            data, sx, sy = prepare_visibility_split(noisy, VALIDATION, SPLIT_SEED, device)
            model = make_kan(seed, device)
            history = fit_gap_kan(model, data, sy)
            pred["KAN"][test] = predict_kan(model, frame.loc[test], sx, sy)
            inside = test & supported
            baseline_case = GapCase("all_uv", observed, frame.loc[inside], {})
            baselines, smoothing = controls(baseline_case, noisy.iloc[train], noisy.iloc[valid])
            for name, values in baselines.items():
                pred[name][inside] = values
            counts.append(dict(fold=fold, train=len(train), validation=len(valid),
                               held=int(test.sum()), outside_hull=int((~keep).sum()),
                               best_step=history["best_step"], rbf_smoothing=smoothing))
            scores.extend(_scores(vis(frame.loc[test]), {m: z[test] for m, z in pred.items()},
                                  frame.Baseline.to_numpy()[test], keep, fold))
            if fold == 0:
                source_hull = Delaunay(source[UV].to_numpy())
                bound = np.ceil(np.abs(uv).max()*20) / 20
                grid = full_grid(model, sx, sy, training_hull, source_hull, bound)
                np.savez_compressed(output / "uniform_uv_grid.npz", **grid)
            print(f"Full uv plane: fold {fold+1}/5, {test.sum()} withheld", flush=True)
    if not np.isfinite(pred["KAN"]).all():
        raise FloatingPointError("Incomplete out-of-fold KAN predictions")
    scores.extend(_scores(vis(frame), pred, frame.Baseline.to_numpy(), supported, "pooled"))
    scores = pd.DataFrame(scores)
    scores.to_csv(output / "scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(counts).to_csv(output / "counts.csv", index=False)
    np.savez_compressed(output / "heldout_predictions.npz", source_row=frame.source_row.to_numpy(),
                        fold=folds.astype("uint8"), in_train_hull=supported,
                        **{m: np.where(flip, z.conj(), z).astype("complex64") for m, z in pred.items()})
    return scores
