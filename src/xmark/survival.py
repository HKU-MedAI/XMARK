"""Survival models: Cox screening during discovery and the elastic-net Cox panel model.

Every fitted quantity uses outer-training patients only. Missing readouts are imputed
with training medians and readouts are z-scored with training statistics.

Screening (discovery): a ridge-penalised Cox model (lifelines, penalizer 0.1) is fitted on
each candidate panel within the fold's fixed inner folds, and the pooled out-of-fold
Harrell C-index is the development evidence of the panel.

Panel model (panel stage): elastic-net Cox (scikit-survival) with (l1_ratio, lambda)
selected by the pooled inner out-of-fold C-index, then refitted on all training patients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import warnings

from lifelines import CoxPHFitter
import numpy as np
import pandas as pd

L1_RATIOS: tuple[float, ...] = (0.01, 0.1, 0.5, 0.9, 1.0)
LAMBDAS: np.ndarray = np.logspace(1.0, -4.0, 60)  # descending, as glmnet expects


def harrell_c(time: Sequence[float], event: Sequence[int], risk: Sequence[float]) -> float:
    """Harrell's C: a pair is comparable when the earlier of two distinct times is an event;
    tied risks count one half."""

    t, e, r = np.asarray(time, dtype=float), np.asarray(event, dtype=int), np.asarray(risk, dtype=float)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(r)
    t, e, r = t[valid], e[valid], r[valid]
    earlier = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    comparable = float(earlier.sum())
    if not comparable:
        return float("nan")
    concordant = float((earlier & (r[:, None] > r[None, :])).sum()) + 0.5 * float((earlier & (r[:, None] == r[None, :])).sum())
    return concordant / comparable


# ------------------------------------------------------------------ screening


def _standardize_train_apply(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.nanmedian(train, axis=0)
    median[~np.isfinite(median)] = 0.0
    train = np.where(np.isfinite(train), train, median)
    test = np.where(np.isfinite(test), test, median)
    mean, scale = np.mean(train, axis=0), np.std(train, axis=0)
    scale[~np.isfinite(scale) | (scale <= 1.0e-12)] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def cox_fit_predict(x_train: np.ndarray, t_train: np.ndarray, e_train: np.ndarray, x_test: np.ndarray, *, penalizer: float) -> np.ndarray:
    """Log partial hazard of ``x_test`` under a ridge Cox model fitted on the training rows."""

    train, test = _standardize_train_apply(x_train, x_test)
    columns = [f"x{i:04d}" for i in range(train.shape[1])]
    frame = pd.DataFrame(train, columns=columns)
    frame["__time"] = np.asarray(t_train, dtype=float)
    frame["__event"] = np.asarray(e_train, dtype=int)
    model = CoxPHFitter(penalizer=float(penalizer), l1_ratio=0.0)
    model.fit(frame, duration_col="__time", event_col="__event", show_progress=False)
    return model.predict_log_partial_hazard(pd.DataFrame(test, columns=columns)).to_numpy(dtype=float).reshape(-1)


def development_c(x: np.ndarray, time: np.ndarray, event: np.ndarray, inner: np.ndarray, *, penalizer: float) -> float:
    """Pooled out-of-fold C-index of a Cox panel over the given inner folds."""

    risk = np.full(len(time), np.nan)
    for label in sorted(set(inner.tolist())):
        held = np.flatnonzero(inner == label)
        train = np.setdiff1d(np.arange(len(time)), held, assume_unique=True)
        if int(event[train].sum()) < 2:
            raise ValueError(f"Inner fold {label} leaves fewer than two training events.")
        risk[held] = cox_fit_predict(x[train], time[train], event[train], x[held], penalizer=penalizer)
    return harrell_c(time, event, risk)


@dataclass(frozen=True)
class Cohort:
    """Outer-training patients of one fold: readouts, outcomes and inner-fold labels."""

    frame: pd.DataFrame
    time: np.ndarray
    event: np.ndarray
    inner: np.ndarray
    penalizer: float

    def c_index(self, columns: Sequence[str]) -> float | None:
        if not columns:
            return None
        x = self.frame[list(dict.fromkeys(columns))].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        return development_c(x, self.time, self.event, self.inner, penalizer=self.penalizer)


def screen_candidates(cohort: Cohort, active: Sequence[str], candidates: Mapping[str, Sequence[str]]) -> dict:
    """Development C of the active bank, of each candidate alone and of bank + candidate."""

    bank = cohort.c_index(active)
    results = {}
    for name, columns in candidates.items():
        single = cohort.c_index(columns)
        plus = cohort.c_index([*active, *columns])
        results[name] = {"single": single, "bank_plus_candidate": plus,
                         "delta_vs_bank": None if bank is None else plus - bank}
    return {"active_bank": bank, "candidates": results}


# ----------------------------------------------------------- panel model


@dataclass(frozen=True)
class Standardizer:
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, matrix: np.ndarray) -> "Standardizer":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing column -> 0 below
            median = np.nanmedian(matrix, axis=0)
        median[~np.isfinite(median)] = 0.0
        filled = np.where(np.isfinite(matrix), matrix, median)
        mean, sd = filled.mean(axis=0), filled.std(axis=0)
        return cls(median, mean, np.where(sd > 1e-12, sd, np.inf))  # constant column contributes nothing

    def apply(self, matrix: np.ndarray) -> np.ndarray:
        return (np.where(np.isfinite(matrix), matrix, self.median) - self.mean) / self.scale


def coxnet_path(z: np.ndarray, time: np.ndarray, event: np.ndarray, l1_ratio: float) -> np.ndarray | None:
    """Coefficients (n_features, len(LAMBDAS)); a path that stops early is padded with its last column."""

    from sksurv.linear_model import CoxnetSurvivalAnalysis

    y = np.empty(len(z), dtype=[("event", bool), ("time", float)])
    y["event"], y["time"] = np.asarray(event).astype(bool), np.asarray(time, dtype=float)
    model = CoxnetSurvivalAnalysis(l1_ratio=float(l1_ratio), alphas=LAMBDAS, fit_baseline_model=False,
                                   normalize=False, max_iter=100000, tol=1e-7)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # all coefficients zero at large lambda
            model.fit(z, y)
    except ArithmeticError:
        return None
    coef = model.coef_
    if coef.shape[1] < len(LAMBDAS):
        coef = np.hstack([coef, np.repeat(coef[:, -1:], len(LAMBDAS) - coef.shape[1], axis=1)])
    return coef


@dataclass(frozen=True)
class CoxnetFit:
    standardizer: Standardizer
    beta: np.ndarray
    inner_c: float
    l1_ratio: float
    lambda_index: int

    @property
    def lam(self) -> float:
        return float(LAMBDAS[self.lambda_index])

    def risk(self, matrix: np.ndarray) -> np.ndarray:
        return self.standardizer.apply(np.asarray(matrix, dtype=float)) @ self.beta


def fit_coxnet(matrix: np.ndarray, time: np.ndarray, event: np.ndarray, inner: np.ndarray) -> CoxnetFit | None:
    """Select (l1_ratio, lambda) by pooled inner OOF C (ties: first in grid order) and refit."""

    x, t, e = np.asarray(matrix, dtype=float), np.asarray(time, dtype=float), np.asarray(event, dtype=int)
    best = (-1.0, None, None)
    for l1 in L1_RATIOS:
        oof = np.full((len(t), len(LAMBDAS)), np.nan)
        failed = False
        for label in sorted(set(inner.tolist())):
            train, held = inner != label, inner == label
            scaler = Standardizer.fit(x[train])
            path = coxnet_path(scaler.apply(x[train]), t[train], e[train], l1)
            if path is None:
                failed = True
                break
            oof[held] = scaler.apply(x[held]) @ path
        if failed:
            continue
        for j in range(len(LAMBDAS)):
            if np.ptp(oof[:, j]) > 0:
                c = harrell_c(t, e, oof[:, j])
                if c > best[0]:
                    best = (c, l1, j)
    if best[1] is None:
        return None
    scaler = Standardizer.fit(x)
    path = coxnet_path(scaler.apply(x), t, e, best[1])
    return None if path is None else CoxnetFit(scaler, path[:, best[2]], float(best[0]), float(best[1]), int(best[2]))


def held_out_c(fit: CoxnetFit | None, matrix: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Outer-test C of a fitted panel model; 0.5 for no model or a constant risk."""

    if fit is None:
        return 0.5
    risk = fit.risk(matrix)
    return harrell_c(time, event, risk) if np.ptp(risk) > 0 else 0.5
