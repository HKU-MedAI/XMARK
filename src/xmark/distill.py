"""H&E readouts of reference biomarkers: grouped ridge regression and the fidelity gate.

Every biomarker of a round is regressed on the H&E patch features of the reference
patches (multi-target ridge, ``alpha`` = 1, features standardised, each patient weighted
equally). Out-of-fold predictions over patient-grouped folds measure how well the H&E
readout recovers the biomarker; the final readout is refitted on all reference patches.

The design-side work (standardisation and the Cholesky factor of the normal equations)
does not depend on the biomarkers, so it is computed once per run (``RidgePlan``) and
each round only solves for its targets.

Fidelity gate (out-of-fold, patch level): Spearman rho >= 0.30, R^2 >= 0, partial
Spearman given the nuisance controls >= 0.10, and |Spearman| with every control < 0.95.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from scipy import stats
from scipy.linalg import solve_triangular

from xmark.util import ConfigurationError, read_json, save_array, write_json

GATES = {"patch_spearman": 0.30, "patch_r2": 0.0, "partial_patch_spearman": 0.10, "max_abs_control_spearman": 0.95}


@dataclass(frozen=True)
class Partition:
    train: np.ndarray
    test: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    cholesky: np.ndarray


@dataclass(frozen=True)
class RidgePlan:
    weights: np.ndarray
    folds: tuple[Partition, ...]
    full: Partition
    alpha: float
    block_size: int


def grouped_folds(case_ids: Sequence[str], n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Patient-grouped folds: sorted patients dealt round-robin."""

    groups = [str(value) for value in case_ids]
    unique = sorted(set(groups))
    resolved = max(2, min(int(n_folds), len(unique)))
    fold_of = {group: index % resolved for index, group in enumerate(unique)}
    assignment = np.asarray([fold_of[g] for g in groups], dtype=np.int16)
    indices = np.arange(len(groups), dtype=np.int64)
    return [(indices[assignment != f], indices[assignment == f]) for f in range(resolved)
            if np.any(assignment == f) and np.any(assignment != f)]


def _batches(indices: np.ndarray, block_size: int) -> Iterator[np.ndarray]:
    for start in range(0, len(indices), int(block_size)):
        yield indices[start : start + int(block_size)]


def _standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    standardized = (np.asarray(values, dtype=np.float64) - mean) / scale
    return np.where(np.isfinite(standardized), standardized, 0.0)


def _partition(x: np.ndarray, train: np.ndarray, test: np.ndarray, weights: np.ndarray, alpha: float, block_size: int) -> Partition:
    total = np.zeros(x.shape[1])
    total_square = np.zeros(x.shape[1])
    count = np.zeros(x.shape[1])
    for batch in _batches(train, block_size):
        values = np.asarray(x[batch], dtype=np.float64)
        finite = np.isfinite(values)
        total += np.where(finite, values, 0.0).sum(axis=0)
        total_square += np.where(finite, values * values, 0.0).sum(axis=0)
        count += finite.sum(axis=0)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = np.divide(total_square, count, out=np.zeros_like(total), where=count > 0) - mean**2
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale[~np.isfinite(scale) | (scale <= 1.0e-12)] = 1.0
    normal = float(alpha) * np.eye(x.shape[1])
    for batch in _batches(train, block_size):
        z = _standardize(x[batch], mean, scale)
        normal += z.T @ (z * weights[batch, None])
    return Partition(train, test, mean, scale, np.linalg.cholesky(normal))


def build_plan(x: np.ndarray, case_ids: Sequence[str], *, n_folds: int, alpha: float, block_size: int) -> RidgePlan:
    counts: dict[str, int] = {}
    for case in map(str, case_ids):
        counts[case] = counts.get(case, 0) + 1
    weights = np.asarray([1.0 / counts[str(case)] for case in case_ids], dtype=np.float64)  # equal weight per patient
    folds = tuple(_partition(x, train, test, weights, alpha, block_size) for train, test in grouped_folds(case_ids, n_folds))
    every = np.arange(x.shape[0], dtype=np.int64)
    full = _partition(x, every, np.asarray([], dtype=np.int64), weights, alpha, block_size)
    return RidgePlan(weights, folds, full, float(alpha), int(block_size))


def save_plan(root: Path, plan: RidgePlan) -> None:
    save_array(root / "weights.npy", plan.weights)
    for name, part in [*((f"fold_{i:03d}", p) for i, p in enumerate(plan.folds)), ("full", plan.full)]:
        for key, value in (("train_indices", part.train), ("test_indices", part.test), ("mean", part.mean),
                           ("scale", part.scale), ("cholesky", part.cholesky)):
            save_array(root / name / f"{key}.npy", value)
    write_json(root / "MANIFEST.json", {"status": "pass", "n_rows": len(plan.weights), "n_features": len(plan.full.mean),
                                        "n_folds": len(plan.folds), "alpha": plan.alpha, "block_size": plan.block_size})


def load_plan(root: Path) -> RidgePlan:
    manifest = read_json(root / "MANIFEST.json", label="ridge plan manifest")
    if manifest.get("status") != "pass":
        raise ConfigurationError("Ridge plan is incomplete; rerun the prepare stage.")

    def part(name: str) -> Partition:
        def load(key: str) -> np.ndarray:
            path = root / name / f"{key}.npy"
            return np.load(path, mmap_mode="r") if path.is_file() else np.asarray([], dtype=np.int64)
        return Partition(load("train_indices"), load("test_indices"), load("mean"), load("scale"), load("cholesky"))

    folds = tuple(part(f"fold_{i:03d}") for i in range(int(manifest["n_folds"])))
    return RidgePlan(np.load(root / "weights.npy", mmap_mode="r"), folds, part("full"),
                     float(manifest["alpha"]), int(manifest["block_size"]))


def prepare_plan(root: Path, design: dict[str, Any], *, n_folds: int, alpha: float, block_size: int) -> RidgePlan:
    if not (root / "MANIFEST.json").is_file():
        save_plan(root, build_plan(design["features"], design["case_ids"], n_folds=n_folds, alpha=alpha, block_size=block_size))
    plan = load_plan(root)
    if len(plan.folds) != n_folds or plan.alpha != float(alpha) or plan.block_size != int(block_size) \
            or len(plan.weights) != int(design["n_patches"]):
        raise ConfigurationError("Stored ridge plan does not match the configuration; delete it to rebuild.")
    return plan


def _solve(x: np.ndarray, y: np.ndarray, part: Partition, weights: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    train = np.asarray(part.train, dtype=np.int64)
    weighted = np.zeros(y.shape[1])
    for batch in _batches(train, block_size):
        weighted += np.sum(weights[batch, None] * np.asarray(y[batch], dtype=np.float64), axis=0)
    intercept = weighted / float(np.sum(weights[train]))
    rhs = np.zeros((x.shape[1], y.shape[1]))
    for batch in _batches(train, block_size):
        z = _standardize(x[batch], part.mean, part.scale)
        rhs += z.T @ ((np.asarray(y[batch], dtype=np.float64) - intercept[None, :]) * weights[batch, None])
    cholesky = np.asarray(part.cholesky)
    coefficients = solve_triangular(cholesky.T, solve_triangular(cholesky, rhs, lower=True, check_finite=False),
                                    lower=False, check_finite=False)
    return np.asarray(coefficients, dtype=np.float64), intercept


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1)
    if len(a) < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b)[0])


def partial_spearman(a: np.ndarray, b: np.ndarray, controls: np.ndarray) -> float:
    """Spearman correlation of a and b after removing a linear fit on the ranked controls."""

    ranked = np.column_stack([np.ones(len(a))] + [stats.rankdata(controls[:, i]) for i in range(controls.shape[1])])

    def residual(values: np.ndarray) -> np.ndarray:
        ranks = stats.rankdata(np.asarray(values, dtype=float).reshape(-1))
        return ranks - ranked @ np.linalg.lstsq(ranked, ranks, rcond=None)[0]

    ra, rb = residual(a), residual(b)
    if np.allclose(ra, ra[0]) or np.allclose(rb, rb[0]):
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def fidelity(target: np.ndarray, predicted: np.ndarray, controls: np.ndarray, control_names: Sequence[str]) -> dict[str, Any]:
    y, yhat = np.asarray(target, dtype=float), np.asarray(predicted, dtype=float)
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float("nan") if total <= 1.0e-12 else 1.0 - float(np.sum((y - yhat) ** 2)) / total
    rho = spearman(target, predicted)
    partial = partial_spearman(target, predicted, np.asarray(controls, dtype=float))
    control_rho = {name: spearman(predicted, controls[:, i]) for i, name in enumerate(control_names)}
    max_control = max((abs(v) for v in control_rho.values() if np.isfinite(v)), default=float("nan"))
    gates = {
        "patch_spearman_ge_0_30": bool(np.isfinite(rho) and rho >= GATES["patch_spearman"]),
        "patch_r2_ge_0": bool(np.isfinite(r2) and r2 >= GATES["patch_r2"]),
        "partial_patch_spearman_ge_0_10": bool(np.isfinite(partial) and partial >= GATES["partial_patch_spearman"]),
        "max_abs_control_spearman_lt_0_95": bool(np.isfinite(max_control) and max_control < GATES["max_abs_control_spearman"]),
    }
    return {
        "patch_spearman": _finite(rho),
        "patch_r2": _finite(r2),
        "partial_patch_spearman": _finite(partial),
        "control_spearman": {name: _finite(v) for name, v in control_rho.items()},
        "max_abs_control_spearman": _finite(max_control),
        "gates": gates,
        "eligible": all(gates.values()),
    }


def fit_readouts(
    x: np.ndarray, targets: np.ndarray, controls: np.ndarray, plan: RidgePlan,
    target_names: Sequence[str], control_names: Sequence[str],
) -> dict[str, Any]:
    """Out-of-fold fidelity of every target and the readouts refitted on all patches."""

    oof = np.full(targets.shape, np.nan, dtype=np.float32)
    for part in plan.folds:
        coefficients, intercept = _solve(x, targets, part, plan.weights, plan.block_size)
        test = np.asarray(part.test, dtype=np.int64)
        for batch in _batches(test, plan.block_size):
            oof[batch] = (_standardize(x[batch], part.mean, part.scale) @ coefficients + intercept[None, :]).astype(np.float32)
    if not np.isfinite(oof).all():
        raise ConfigurationError("Out-of-fold readout predictions are incomplete.")
    coefficients, intercept = _solve(x, targets, plan.full, plan.weights, plan.block_size)
    records = {str(name): fidelity(targets[:, i], oof[:, i], controls, control_names) for i, name in enumerate(target_names)}
    return {
        "coefficients": coefficients,  # (n_features, n_targets), on the reference-standardised features
        "intercept": intercept,
        "fidelity": records,
        "eligible_targets": [str(name) for name in target_names if records[str(name)]["eligible"]],
    }
