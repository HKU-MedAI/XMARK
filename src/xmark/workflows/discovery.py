"""Shared preparation and per-fold biomarker discovery.

``prepare``: reference cell contexts and H&E design, the ridge plan, and the target patch
cache with tissue regions. No outcome is read.

``run_fold``: for one outer fold, ``rounds`` rounds of

1. agent proposal from the fold's feedback (``DESIGN_INPUT.json``);
2. biomarker values on the reference patches (grammar interpreter);
3. H&E readouts by grouped ridge regression, and the fidelity gate;
4. declared regional readouts on every target case;
5. Cox screening on the fold's outer-training patients (fixed inner folds) and the bank
   decision of every candidate.

After the last round the retained (active) biomarkers form the fold's frozen panel,
written to ``FINAL_PANEL.json`` (with fold metadata in ``FINAL_RESULT.json``). Outer-test
patients are evaluated once in the panel stage.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import traceback
from typing import Any, Sequence

import numpy as np
import pandas as pd

from xmark.config import RunConfig, analysed_cases, load_clinical, load_target_mapping, split_for
from xmark.distill import fit_readouts, load_plan, prepare_plan
from xmark.readouts import deploy_specs, readout_columns
from xmark.reference import load_design, materialize_targets, prepare_reference
from xmark.regions import load_target_cache, prepare_target_cache
from xmark.survival import Cohort, screen_candidates
from xmark.util import ConfigurationError, read_json, write_json
from xmark.workflows.agent import propose
from xmark.workflows.bank import Bank, BankPolicy, Candidate, design_input, top_by_single_development


def _plan_settings(config: RunConfig) -> dict[str, Any]:
    ridge = config.section("ridge")
    return {"n_folds": int(ridge["folds"]), "alpha": float(ridge["alpha"]), "block_size": int(ridge["block_size"])}


def prepare(config: RunConfig) -> dict[str, Any]:
    design = prepare_reference(config)
    plan = prepare_plan(config.shared / "ridge_plan", design, **_plan_settings(config))
    mapping = load_target_mapping(config, analysed_cases(config))
    cache = prepare_target_cache(config, mapping, plan.full.mean, plan.full.scale)
    summary = {"reference_patches": int(design["n_patches"]), "target_slides": len(mapping),
               "target_patches": int(cache["patch_slide_offsets"][-1])}
    write_json(config.shared / "PREPARATION.json", {"status": "pass", **summary})
    return summary


def _coverage(frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, Any]:
    if not len(frame) or not columns:
        return {"non_missing_rate": 0.0, "value_std": 0.0}
    values = frame[list(columns)].to_numpy(dtype=float)
    finite = np.isfinite(values)
    non_missing_rate = float(finite.mean(axis=0).min())
    stds = [float(np.std(col[mask])) if mask.any() else 0.0 for col, mask in zip(values.T, finite.T)]
    return {"non_missing_rate": non_missing_rate, "value_std": min(stds) if stds else 0.0}


def run_fold(config: RunConfig, repetition: int, fold: int) -> dict[str, Any]:
    fold_root = config.fold_root(repetition, fold)
    if (fold_root / "FINAL_RESULT.json").is_file():
        return read_json(fold_root / "FINAL_RESULT.json")
    design, plan, cache = load_design(config), load_plan(config.shared / "ridge_plan"), load_target_cache(config)
    cases = analysed_cases(config)
    clinical, mapping = load_clinical(config, cases), load_target_mapping(config, cases)
    train_cases, test_cases, inner = split_for(config, repetition, fold)
    evaluation = config.section("evaluation")
    time_column, event_column = evaluation["time_column"], evaluation["event_column"]
    penalizer = float(evaluation["cox_penalizer"])
    policy = BankPolicy.from_config(config)

    bank = Bank()
    readouts: pd.DataFrame | None = None
    specs_by_name: dict[str, Any] = {}
    columns_by_name: dict[str, list[str]] = {}  # deployed (fidelity-eligible) biomarkers only
    for round_index in range(int(config.section("discovery")["rounds"])):
        round_root = fold_root / "rounds" / f"round_{round_index:03d}"
        specs, notes = propose(config, round_root, repetition, fold, round_index, design_input(config, round_index, bank))
        names = [spec.name for spec in specs.specs]

        targets = materialize_targets(config, design, specs)
        ridge = fit_readouts(design["features"], targets, design["controls"], plan, names, design["control_columns"])
        write_json(round_root / "ridge" / "FIDELITY.json", {"eligible_targets": ridge["eligible_targets"], "fidelity": ridge["fidelity"]})
        np.savez(round_root / "ridge" / "COEFFICIENTS.npz", coefficients=ridge["coefficients"],
                 intercept=ridge["intercept"], target_names=np.asarray(names))

        eligible = ridge["eligible_targets"]
        positions = [names.index(name) for name in eligible]
        eligible_specs = [specs.specs[p] for p in positions]
        deployed = deploy_specs(cache, mapping, eligible_specs,
                                np.asarray(ridge["coefficients"], dtype=float)[:, positions],
                                np.asarray(ridge["intercept"], dtype=float)[positions])
        (round_root / "deployment").mkdir(parents=True, exist_ok=True)
        deployed.reset_index().to_csv(round_root / "deployment" / "REGIONAL_READOUTS.csv", index=False)
        deployed_train = deployed.reindex(pd.Index(sorted(train_cases), name="case_id"))
        new_columns = {spec.name: readout_columns(spec) for spec in eligible_specs}
        coverage = {name: _coverage(deployed_train, columns) for name, columns in new_columns.items()}
        readouts = deployed_train if readouts is None else readouts.join(deployed_train)

        train = clinical.loc[clinical["case_id"].isin(train_cases)].merge(readouts.reset_index(), on="case_id", validate="one_to_one")
        train = train.sort_values("case_id").reset_index(drop=True)
        cohort = Cohort(train, train[time_column].to_numpy(dtype=float), train[event_column].to_numpy(dtype=int),
                        np.asarray([inner[case] for case in train["case_id"]], dtype=int), penalizer)
        active_columns = [c for item in bank.active() for c in columns_by_name[item.spec_name]]
        screening = screen_candidates(cohort, active_columns, new_columns)

        for index, spec in enumerate(specs.specs, start=1):
            note = notes.get(spec.name, {})
            result = screening["candidates"].get(spec.name)
            development = {} if result is None else {k: result[k] for k in ("single", "bank_plus_candidate", "delta_vs_bank")}
            decision, reason = policy.decide(eligible=spec.name in eligible, coverage=coverage.get(spec.name, {}),
                                             single_c=development.get("single"))
            bank.candidates.append(Candidate(
                candidate_uid=str(note.get("candidate_uid") or f"r{round_index:03d}_c{index:03d}"),
                spec_name=spec.name,
                spec_hash=spec.content_hash(),
                semantic_biomarker_id=str(spec.semantic_biomarker_id),
                introduced_round=round_index,
                regions=list(spec.readout["regions"]),
                hypothesis=str(note.get("hypothesis") or spec.definition.get("hypothesis") or ""),
                axis_tags=[str(tag) for tag in note.get("axis_tags", [])],
                decision=decision,
                reason=reason,
                fidelity=ridge["fidelity"][spec.name],
                coverage=coverage.get(spec.name, {}),
                development=development,
            ))
            specs_by_name[spec.name] = spec
        columns_by_name.update(new_columns)
        retained = [c for item in bank.active() for c in columns_by_name[item.spec_name]]
        bank.history.append({
            "round_index": round_index,
            "n_candidates": len(names),
            "n_eligible": len(eligible),
            "retained_bank_size": len(bank.active()),
            "retained_bank_development_c_index": cohort.c_index(retained),
        })
        write_json(round_root / "ROUND_EVALUATION.json", {**screening, "retained": bank.history[-1]})
        write_json(fold_root / "BANK.json", bank.to_dict())

    active = bank.active()
    if not active or readouts is None:
        raise ConfigurationError(f"No biomarker was retained in repetition {repetition}, fold {fold}.")
    selected = top_by_single_development(active, config.section("discovery").get("max_panel_size"))
    columns = [c for item in selected for c in columns_by_name[item.spec_name]]
    panel = {
        "biomarkers": [item.spec_name for item in selected],
        "semantic_biomarker_ids": [item.semantic_biomarker_id for item in selected],
        "columns": columns,
    }
    write_json(fold_root / "FINAL_PANEL.json", panel)

    result = {
        "repetition": repetition,
        "fold": fold,
        "n_train": len(train_cases),
        "n_test": len(test_cases),
        "n_proposed": len(bank.candidates),
        "n_retained": len(active),
        "panel": panel,
        "proposed_biomarkers": [
            {"name": item.spec_name, "semantic_biomarker_id": item.semantic_biomarker_id, "round": item.introduced_round,
             "expression": specs_by_name[item.spec_name].target["expr"], "regions": item.regions,
             "statistics": list(specs_by_name[item.spec_name].readout["stats"]), "decision": item.decision}
            for item in bank.candidates
        ],
    }
    write_json(fold_root / "FINAL_RESULT.json", result)
    return result


def _fold_job(args: tuple[str, int, int]) -> tuple[int, int, str | None]:
    path, repetition, fold = args
    config = RunConfig.load(path)
    try:
        run_fold(config, repetition, fold)
        return repetition, fold, None
    except Exception:
        message = traceback.format_exc()
        log = config.fold_root(repetition, fold) / "FAILED.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(message, encoding="utf-8")
        return repetition, fold, message.strip().splitlines()[-1]


def run_folds(config: RunConfig, jobs: Sequence[tuple[int, int]], workers: int) -> dict[str, Any]:
    """Run outer folds in parallel worker processes; a failed fold is logged and reported."""

    args = [(str(config.path), r, f) for r, f in jobs]
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(args))), mp_context=multiprocessing.get_context("spawn")) as pool:
        outcomes = [future.result() for future in as_completed([pool.submit(_fold_job, a) for a in args])]
    failed = {f"{r}:{f}": error for r, f, error in outcomes if error}
    return {"completed": len(outcomes) - len(failed), "failed": failed}
