"""Panel stage: slide-level PC projection of the readouts, then the elastic-net Cox model.

Because each readout is linear in the standardised patch features prior to regional
aggregation, global slide- and site-level variation can be attenuated directly in weight
space. Within each outer fold, using outer-training patients only:

1. the top ``MAX_COMPONENTS`` principal directions Q of the training slides' mean patch
   features (centred on their mean) are estimated;
2. for k = 0..MAX_COMPONENTS the readout coefficients of the frozen panel are projected,
   ``W_k = W - Q_k Q_k^T W`` (intercepts unchanged), and the declared regional readouts
   are redeployed; k = 0 must reproduce the readouts stored by discovery;
3. an elastic-net Cox model is fitted for every k, and (k, l1_ratio, lambda) is the joint
   choice with the highest pooled inner-fold C-index (ties: smaller k);
4. the outer-test patients are scored once with the chosen model.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from xmark.config import RunConfig, analysed_cases, load_clinical, load_target_mapping, split_for
from xmark.grammar.spec import spec_set_from_dict
from xmark.readouts import declared_statistics, deploy
from xmark.regions import load_target_cache
from xmark.survival import fit_coxnet, held_out_c
from xmark.util import ConfigurationError, read_json, write_json

MAX_COMPONENTS = 8
GATE_RTOL, GATE_ATOL = 1e-7, 1e-9
# Tolerance for quantile-threshold boundary crossings of high_fraction_q75 under floating-point rounding.
GATE_FRACTION_STAT, GATE_FRACTION_SLACK = "high_fraction_q75", 0.01


def slide_means(cache: Mapping[str, Any], mapping: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean patch feature and case of every target slide that has patches (cache order)."""

    features, offsets = cache["patch_features"], np.asarray(cache["patch_slide_offsets"], dtype=np.int64)
    keep = [s for s in range(len(offsets) - 1) if offsets[s + 1] > offsets[s]]
    means = np.stack([np.asarray(features[offsets[s]:offsets[s + 1]], dtype=np.float64).mean(axis=0) for s in keep])
    return means, np.asarray([str(mapping.iloc[s].case_id) for s in keep])


def training_slide_pcs(means: np.ndarray, case_ids: np.ndarray, train_cases: Sequence[str], n: int = MAX_COMPONENTS) -> np.ndarray:
    if n == 0:
        return np.zeros((means.shape[1], 0), dtype=np.float64)
    rows = means[np.isin(case_ids, list(set(map(str, train_cases))))]
    if len(rows) <= n:
        raise ConfigurationError("Too few training slides for the slide-PC projection.")
    _, _, vt = np.linalg.svd(rows - rows.mean(axis=0), full_matrices=False)
    return vt[:n].T


def project(coefficients: np.ndarray, components: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return np.array(coefficients, dtype=np.float64, copy=True)
    q = components[:, :k]
    return coefficients - q @ (q.T @ coefficients)


def round_blocks(fold_root: Path, columns: Sequence[str]) -> list[dict[str, Any]]:
    """Per discovery round: the coefficient block of the panel's biomarkers and their columns."""

    needed = {column.split("__", 1)[0] for column in columns}
    blocks = []
    for round_root in sorted((fold_root / "rounds").glob("round_*")):
        specs = spec_set_from_dict(read_json(round_root / "artifacts" / "VALIDATED_PROPOSAL.json"))
        eligible = set(read_json(round_root / "ridge" / "FIDELITY.json")["eligible_targets"])
        by_name = {spec.name: spec for spec in specs.specs if spec.name in eligible}
        here = sorted(needed & set(by_name))
        if not here:
            continue
        stored = np.load(round_root / "ridge" / "COEFFICIENTS.npz", allow_pickle=False)
        order = [str(name) for name in stored["target_names"]]
        positions = [order.index(name) for name in here]
        block_columns = [
            (f"{name}__{region}__{stat}", region, stat, local)
            for local, name in enumerate(here)
            for region in by_name[name].readout["regions"]
            for stat in declared_statistics(by_name[name])
            if f"{name}__{region}__{stat}" in columns
        ]
        blocks.append({"coefficients": np.asarray(stored["coefficients"], dtype=np.float64)[:, positions],
                       "intercept": np.asarray(stored["intercept"], dtype=np.float64)[positions], "columns": block_columns})
    if set(columns) - {c for block in blocks for c, *_ in block["columns"]}:
        raise ConfigurationError(f"{fold_root}: panel columns without a stored readout.")
    return blocks


def projected_readouts(
    cache, mapping, blocks, components, columns: Sequence[str], max_components: int = MAX_COMPONENTS
) -> dict[int, pd.DataFrame]:
    """Panel readouts for every k, deployed in one pass over the patches."""

    weights, intercepts, plan, offset = [], [], [], 0
    for k in range(max_components + 1):
        for block in blocks:
            weights.append(project(block["coefficients"], components, k))
            intercepts.append(block["intercept"])
            plan += [(f"k{k}:{column}", region, stat, offset + local) for column, region, stat, local in block["columns"]]
            offset += block["coefficients"].shape[1]
    frame = deploy(cache, mapping, np.hstack(weights), np.concatenate(intercepts), plan)
    return {k: frame[[f"k{k}:{c}" for c in columns]].set_axis(list(columns), axis=1) for k in range(max_components + 1)}


def reproduction_gate(stored: np.ndarray, deployed: np.ndarray, columns: Sequence[str]) -> dict[str, Any]:
    same_missing = bool(np.array_equal(np.isnan(stored), np.isnan(deployed)))
    close = np.isclose(stored, deployed, rtol=GATE_RTOL, atol=GATE_ATOL, equal_nan=True)
    fraction = np.asarray([c.endswith("__" + GATE_FRACTION_STAT) for c in columns])
    diff = np.abs(np.nan_to_num(stored) - np.nan_to_num(deployed))
    exact_ok = bool(close[:, ~fraction].all())
    fraction_ok = bool((diff[:, fraction] <= GATE_FRACTION_SLACK).all()) if fraction.any() else True
    return {"pass": same_missing and exact_ok and fraction_ok, "n_values": int(close.size), "n_mismatched": int((~close).sum())}


def run_panel_fold(config: RunConfig, repetition: int, fold: int) -> dict[str, Any]:
    fold_root = config.fold_root(repetition, fold)
    cases = analysed_cases(config)
    evaluation = config.section("evaluation")
    clinical = load_clinical(config, cases).set_index("case_id")
    mapping, cache = load_target_mapping(config, cases), load_target_cache(config)
    train, test, inner_by_case = split_for(config, repetition, fold)
    inner = np.asarray([inner_by_case[c] for c in train], dtype=int)
    t_train = clinical.loc[train, evaluation["time_column"]].to_numpy(float)
    e_train = clinical.loc[train, evaluation["event_column"]].to_numpy(int)
    t_test = clinical.loc[test, evaluation["time_column"]].to_numpy(float)
    e_test = clinical.loc[test, evaluation["event_column"]].to_numpy(int)

    columns = [str(c) for c in read_json(fold_root / "FINAL_PANEL.json")["columns"]]
    max_components = int(config.section("panel").get("max_components", MAX_COMPONENTS))
    if max_components < 0:
        raise ConfigurationError("panel.max_components must be >= 0.")
    if max_components > 0:
        means, mean_cases = slide_means(cache, mapping)
        components = training_slide_pcs(means, mean_cases, train, n=max_components)
    else:
        components = np.zeros((0, 0), dtype=np.float64)
    readouts = projected_readouts(
        cache, mapping, round_blocks(fold_root, columns), components, columns, max_components=max_components
    )

    stored = pd.concat([pd.read_csv(p, dtype={"case_id": str}).set_index("case_id")
                        for p in sorted((fold_root / "rounds").glob("round_*/deployment/REGIONAL_READOUTS.csv"))], axis=1)
    stored = stored.loc[:, ~stored.columns.duplicated()][columns]
    gate = reproduction_gate(stored.to_numpy(float), readouts[0].reindex(index=stored.index).to_numpy(float), columns)
    if not gate["pass"]:
        raise ConfigurationError(f"{fold_root}: k = 0 does not reproduce the stored readouts ({gate}).")

    variants = []
    for k, frame in readouts.items():
        fit = fit_coxnet(frame.loc[train].to_numpy(float), t_train, e_train, inner)
        variants.append({"k": k, "inner_c": None if fit is None else fit.inner_c,
                         "l1_ratio": None if fit is None else fit.l1_ratio, "lambda": None if fit is None else fit.lam,
                         "n_nonzero": None if fit is None else int((fit.beta != 0).sum()), "_fit": fit})
    scored = [v for v in variants if v["inner_c"] is not None]
    if not scored:
        raise ConfigurationError(f"{fold_root}: no elastic-net Cox fit succeeded.")
    chosen = max(scored, key=lambda v: (v["inner_c"], -v["k"]))
    test_x = readouts[chosen["k"]].loc[test].to_numpy(float)
    risk = chosen["_fit"].risk(test_x)
    outer_test_c = held_out_c(chosen["_fit"], test_x, t_test, e_test)
    (fold_root / "panel").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"case_id": test, "time": t_test, "event": e_test, "risk": risk, "repetition": repetition,
                  "fold": fold}).to_csv(fold_root / "panel" / "PREDICTIONS.csv", index=False)
    result = {
        "repetition": repetition, "fold": fold, "n_train": len(train), "n_test": len(test),
        "n_panel_columns": len(columns), "k0_reproduction_gate": gate, "selected_k": chosen["k"],
        "outer_test_c": outer_test_c,
        "variants": [{key: value for key, value in v.items() if key != "_fit"} for v in variants],
    }
    write_json(fold_root / "panel" / "PANEL_MODEL.json", result)
    return result


def _panel_job(args: tuple[str, int, int]) -> dict[str, Any]:
    path, repetition, fold = args
    return run_panel_fold(RunConfig.load(path), repetition, fold)


def run_panel(config: RunConfig, jobs: Sequence[tuple[int, int]], workers: int) -> dict[str, Any]:
    args = [(str(config.path), r, f) for r, f in jobs if (config.fold_root(r, f) / "FINAL_RESULT.json").is_file()]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(args) or 1)), mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(_panel_job, args))
    return write_summary(config)


def write_summary(config: RunConfig) -> dict[str, Any]:
    rows = []
    for repetition in range(config.repetitions):
        for fold in range(config.folds):
            root = config.fold_root(repetition, fold)
            if (root / "panel" / "PANEL_MODEL.json").is_file():
                model = read_json(root / "panel" / "PANEL_MODEL.json")
                rows.append({"repetition": repetition, "fold": fold, "selected_k": model["selected_k"],
                             "c_index": model["outer_test_c"], "n_panel_columns": model["n_panel_columns"]})
    frame = pd.DataFrame(rows)
    aggregate = config.output / "aggregate"
    aggregate.mkdir(parents=True, exist_ok=True)
    frame.to_csv(aggregate / "PANEL_FOLDS.csv", index=False)
    summary: dict[str, Any] = {"n_folds": len(frame), "expected_folds": config.repetitions * config.folds,
                               "metric": "mean over outer folds of the outer-test Harrell C-index"}
    if len(frame):
        summary["c_index"] = {"mean": float(frame["c_index"].mean())}
        if len(frame) > 1:
            summary["c_index"]["sd"] = float(frame["c_index"].std(ddof=1))
    (aggregate / "PANEL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
