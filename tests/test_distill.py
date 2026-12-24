import math

import numpy as np
import pytest

from xmark.distill import _solve, _standardize, build_plan, load_plan, save_plan


def test_patient_balanced_ridge(tmp_path):
    rng = np.random.default_rng(42)
    counts = [10, 100, 15, 85]
    case_ids = [f"P{i}" for i, count in enumerate(counts) for _ in range(count)]
    n, d, m = len(case_ids), 10, 3
    x = rng.normal(loc=40.0, scale=2.5, size=(n, d))
    for i, count in enumerate(counts):
        sl = slice(sum(counts[:i]), sum(counts[: i + 1]))
        x[sl] += (i - 1.5) * 12.0  # shift per patient so weighted mean != unweighted mean
    x[3, 0] = np.nan
    x[55, 2] = np.nan
    x[:, 4] = 5.0  # constant feature
    x[:, 5] = np.nan  # all-missing feature

    true_w = rng.normal(size=(d, m))
    true_b = np.array([4.5, -11.2, 0.8])
    y = np.nan_to_num(x, nan=40.0) @ true_w + true_b + rng.normal(scale=0.4, size=(n, m))

    alpha = 2.5
    plan = build_plan(x, case_ids, n_folds=2, alpha=alpha, block_size=17)
    save_plan(tmp_path / "ridge_plan", plan)
    reloaded = load_plan(tmp_path / "ridge_plan")

    for part in (reloaded.full, *reloaded.folds):
        w_hat, b_hat = _solve(x, y, part, reloaded.weights, reloaded.block_size)
        train = np.asarray(part.train, dtype=np.int64)
        weights = np.asarray(reloaded.weights[train], dtype=np.float64)
        per_patient = [weights[np.asarray(case_ids)[train] == case].sum() for case in sorted(set(np.asarray(case_ids)[train]))]
        assert np.allclose(per_patient, per_patient[0])  # every patient has the same total weight

        observed = np.nan_to_num(x[train][:, :4], nan=0.0).sum(axis=0) / np.isfinite(x[train][:, :4]).sum(axis=0)
        assert np.allclose(part.mean[:4], observed)
        assert part.scale[4] == 1.0 and part.scale[5] == 1.0  # constant and all-missing features

        y_mean = np.average(y[train], axis=0, weights=weights)
        assert np.allclose(b_hat, y_mean, atol=1e-11, rtol=1e-11)

        # coefficients: ridge of the centred targets on the standardised features
        z = _standardize(x[train], part.mean, part.scale)
        sw = np.sqrt(weights)[:, None]
        w_ref, *_ = np.linalg.lstsq(np.vstack([sw * z, math.sqrt(alpha) * np.eye(d)]),
                                    np.vstack([sw * (y[train] - y_mean), np.zeros((d, m))]), rcond=None)
        assert np.allclose(w_hat, w_ref, atol=1e-10, rtol=1e-10)
