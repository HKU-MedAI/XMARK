import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from xmark.workflows.agent import same_input, validate_biomarker_specs, validate_reasoning

ROOT = Path(__file__).resolve().parents[1]
SPEC = {"name": "patch_r000_a", "target": {"expr": {"op": "count", "args": [{"op": "select", "phenotype": "CD8_T"}]}},
        "readout": {"regions": ["whole_slide"], "stats": ["mean"]}}


def _tool(operation, params, tmp_path, mode=True, design=None):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "XMARK_AGENT_PRIMITIVE_PARAMETERS": json.dumps({"phenotypes": ["CD8_T", "Tumor"], "markers": ["CD8"]})}
    if mode:
        env["XMARK_AGENT_TOOL_MODE"] = "biomarker-round-propose"
    if design is not None:
        env["XMARK_AGENT_DESIGN_INPUT"] = str(design)
    return subprocess.run([sys.executable, "-m", "xmark.workflows.agent", operation, "--params", json.dumps(params)],
                          env=env, cwd=tmp_path, capture_output=True, text=True)


def test_skill_tools_validate_against_the_run_panel(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"name": "r", "specs": [SPEC]}))
    result = _tool("validate_biomarker_specs", {"spec_set": str(good)}, tmp_path)
    assert result.returncode == 0 and json.loads(result.stdout)["status"] == "pass"
    off_panel = json.loads(json.dumps(SPEC))
    off_panel["target"]["expr"]["args"][0]["phenotype"] = "Neutrophil"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "r", "specs": [off_panel]}))
    assert _tool("validate_biomarker_specs", {"spec_set": str(bad)}, tmp_path).returncode == 1
    assert _tool("list_biomarker_primitives", {}, tmp_path, mode=False).returncode == 2
    design = tmp_path / "DESIGN_INPUT.json"  # inside a session the round's own rules apply as well
    design.write_text(json.dumps({"round": {"candidate_name_prefix": "patch_r000_", "n_candidates_required": 2}}))
    assert _tool("validate_biomarker_specs", {"spec_set": str(good)}, tmp_path, design=design).returncode == 1
    gated = json.loads(json.dumps(SPEC))
    gated["target"]["expr"]["args"][0]["marker_pos"] = {"CD8": "positive"}
    assert validate_biomarker_specs({"name": "r", "specs": [gated]}, allowed_ops=["count", "select"])["status"] == "pass"
    with pytest.raises(ValueError):
        validate_biomarker_specs({"name": "r", "specs": [gated]}, allowed_ops=["select"])


def test_same_input_tolerates_only_last_bit_float_noise():
    assert same_input({"c": 0.7, "n": [1, "a"]}, {"c": 0.7 * (1 + 1e-12), "n": [1, "a"]})
    assert not same_input({"c": 0.7}, {"c": 0.7001})
    assert not same_input({"flag": True}, {"flag": 1})


def test_reasoning_must_respond_to_feedback():
    context = {"task": {"panel": {}}, "round": {"round_index": 1},
               "feedback": {"candidate_results": [{"name": "patch_r000_a", "status": "active"}]}}
    fields = ["hypothesis", "task_link", "panel_link", "feedback_response", "nearest_bank_concept", "differentiation",
              "expected_bank_increment", "falsification", "region_rationale"]
    payload = {"schema_version": 1, "round_index": 1, "feedback_used": ["patch_r000_a was active"],
               "strategy_update": "moved to interface readouts",
               "candidate_decisions": [{"spec_name": "patch_r001_b", **{f: "x" for f in fields}}]}
    assert validate_reasoning(payload, context, ["patch_r001_b"])["panel_binding"]["active_bank_candidates"] == ["patch_r000_a"]
    with pytest.raises(ValueError):
        validate_reasoning({**payload, "strategy_update": "unchanged"}, context, ["patch_r001_b"])
    with pytest.raises(ValueError):
        validate_reasoning({**payload, "feedback_used": ["nothing specific"]}, context, ["patch_r001_b"])
