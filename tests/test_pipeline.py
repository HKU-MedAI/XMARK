"""End to end on a synthetic cohort pair."""

import json

import pytest

import synthetic
from xmark.__main__ import main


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
