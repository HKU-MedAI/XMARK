"""End to end on a synthetic cohort pair."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

import synthetic
from xmark.__main__ import main
from xmark.config import RunConfig, split_for
from xmark.workflows import discovery


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    config = synthetic.build(root)
    assert main([str(config), "--workers", "2"]) == 0
    return config


def test_pipeline_writes_every_fold(run):
    summary = json.loads((run.parent / "output" / "aggregate" / "PANEL_SUMMARY.json").read_text())
    assert summary["n_folds"] == summary["expected_folds"] == 2
    fold = run.parent / "output" / "repetitions" / "repetition_0" / "fold_0"
    model = json.loads((fold / "panel" / "PANEL_MODEL.json").read_text())
    assert model["k0_reproduction_gate"]["pass"]
    design = json.loads((fold / "rounds" / "round_001" / "DESIGN_INPUT.json").read_text())
    assert design["feedback"]["candidate_results"] and "DSS_months" not in json.dumps(design["feedback"])


def test_coverage_requires_per_column_completeness_and_variance():
    missing_col = pd.DataFrame({"c1": [1.0, 2.0, 3.0], "c2": [np.nan, np.nan, np.nan]})
    cov_missing = discovery._coverage(missing_col, ["c1", "c2"])
    assert cov_missing["non_missing_rate"] == pytest.approx(0.0)
    assert cov_missing["value_std"] == pytest.approx(0.0)

    partial = pd.DataFrame({"c1": [1.0, 2.0, 3.0, 4.0], "c2": [1.0, 2.0, np.nan, np.nan]})
    assert discovery._coverage(partial, ["c1", "c2"])["non_missing_rate"] == pytest.approx(0.5)

    distinct_constants = pd.DataFrame({"c1": [1.0, 1.0, 1.0], "c2": [5.0, 5.0, 5.0]})
    cov_const = discovery._coverage(distinct_constants, ["c1", "c2"])
    assert cov_const["non_missing_rate"] == pytest.approx(1.0)
    assert cov_const["value_std"] == pytest.approx(0.0)

    varying = pd.DataFrame({"c1": [0.0, 2.0, 4.0], "c2": [10.0, 11.0, 12.0]})
    cov_var = discovery._coverage(varying, ["c1", "c2"])
    assert cov_var["non_missing_rate"] == pytest.approx(1.0)
    assert cov_var["value_std"] == pytest.approx(float(np.std([10.0, 11.0, 12.0])))


def test_outer_test_readout_corruption_does_not_affect_discovery(tmp_path, monkeypatch):
    config_path = synthetic.build(tmp_path, n_cases=36)
    config = RunConfig.load(config_path)
    discovery.prepare(config)
    discovery.run_fold(config, 0, 0)

    fold_root = config.fold_root(0, 0)
    clean_bank = json.loads((fold_root / "BANK.json").read_text())
    clean_design = json.loads((fold_root / "rounds" / "round_001" / "DESIGN_INPUT.json").read_text())
    clean_panel = json.loads((fold_root / "FINAL_PANEL.json").read_text())

    _, test_cases, _ = split_for(config, 0, 0)
    shutil.rmtree(fold_root)

    real_deploy_specs = discovery.deploy_specs

    def corrupt_test_deploy(*args, **kwargs):
        frame = real_deploy_specs(*args, **kwargs).copy()
        frame.loc[frame.index.isin(test_cases), :] = np.nan
        return frame

    monkeypatch.setattr(discovery, "deploy_specs", corrupt_test_deploy)
    discovery.run_fold(config, 0, 0)

    stored = pd.read_csv(fold_root / "rounds" / "round_000" / "deployment" / "REGIONAL_READOUTS.csv")
    test_rows = stored.loc[stored["case_id"].isin(test_cases)].drop(columns=["case_id"])
    assert test_rows.shape[1] > 0 and test_rows.isna().all().all()

    assert json.loads((fold_root / "BANK.json").read_text()) == clean_bank
    assert json.loads((fold_root / "rounds" / "round_001" / "DESIGN_INPUT.json").read_text()) == clean_design
    assert json.loads((fold_root / "FINAL_PANEL.json").read_text()) == clean_panel
