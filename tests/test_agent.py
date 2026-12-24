import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from xmark.config import RunConfig
from xmark.workflows.agent import (
    PROJECT_ROOT,
    _audit_session_output,
    _run_session,
    same_input,
    validate_biomarker_specs,
    validate_reasoning,
)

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


def _session_config(tmp_path: Path, script: Path) -> RunConfig:
    skill = tmp_path / "skills" / "biomarker-round-propose" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text("test skill\n", encoding="utf-8")
    return RunConfig(
        path=tmp_path / "config.json",
        raw={
            "discovery": {"candidates_per_round": 1},
            "agent": {
                "skill_path": str(skill),
                "command": [sys.executable, str(script)],
                "timeout_seconds": 30,
                "primitive_tool_parameters": {"phenotypes": ["CD8_T", "Tumor"], "markers": ["CD8"]},
            },
        },
    )


def _session_context() -> dict:
    return {
        "task": {"disease": "test", "panel": {"phenotypes": ["CD8_T", "Tumor"], "markers": ["CD8"]}},
        "round": {"round_index": 0, "n_candidates_required": 1, "candidate_name_prefix": "patch_r000_"},
        "feedback": {"current_bank": {"size": 0}, "candidate_results": []},
    }


def test_run_session_isolates_pythonpath_and_runs_helper(tmp_path):
    script = tmp_path / "clean_agent.py"
    script.write_text(
        "import json, os, pathlib, subprocess, sys\n"
        "artifacts = pathlib.Path(os.environ['XMARK_ARTIFACT_ROOT'])\n"
        "pypath = os.environ['PYTHONPATH']\n"
        "(artifacts / 'observed_pythonpath.txt').write_text(pypath, encoding='utf-8')\n"
        "listed = subprocess.run([sys.executable, '-m', 'xmark.workflows.agent', 'list_biomarker_primitives', '--params', '{}'],\n"
        "                        capture_output=True, text=True, check=True)\n"
        "assert 'ops' in json.loads(listed.stdout)\n"
        "spec = {'name': 'patch_r000_a', 'target': {'expr': {'op': 'count', 'args': [{'op': 'select', 'phenotype': 'CD8_T'}]}},\n"
        "        'readout': {'regions': ['whole_slide'], 'stats': ['mean']}}\n"
        "spec_path = artifacts / 'BIOMARKER_SPECS' / 'round_000_candidates.json'\n"
        "spec_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "spec_path.write_text(json.dumps({'name': 'round_000', 'specs': [spec]}), encoding='utf-8')\n"
        "fields = ['hypothesis', 'task_link', 'panel_link', 'feedback_response', 'nearest_bank_concept',\n"
        "          'differentiation', 'expected_bank_increment', 'falsification', 'region_rationale']\n"
        "reasoning = {'schema_version': 1, 'round_index': 0, 'feedback_used': ['no prior feedback'],\n"
        "             'strategy_update': 'initial round',\n"
        "             'candidate_decisions': [{'spec_name': 'patch_r000_a', **{f: 'x' for f in fields}}]}\n"
        "reasoning_path = artifacts / 'ROUND_REASONING.json'\n"
        "reasoning_path.write_text(json.dumps(reasoning), encoding='utf-8')\n"
        "checked = subprocess.run([sys.executable, '-m', 'xmark.workflows.agent', 'validate_biomarker_specs',\n"
        "                          '--params', json.dumps({'spec_set': str(spec_path), 'reasoning': str(reasoning_path)})],\n"
        "                         capture_output=True, text=True, check=True)\n"
        "assert json.loads(checked.stdout)['status'] == 'pass'\n",
        encoding="utf-8",
    )
    attempt_root = tmp_path / "attempt_000"
    attempt_root.mkdir()
    record = _run_session(_session_config(tmp_path, script), _session_context(), attempt_root, round_index=0)
    assert record["VALIDATED_PROPOSAL.json"]["specs"][0]["name"] == "patch_r000_a"

    observed = (attempt_root / "artifacts" / "observed_pythonpath.txt").read_text(encoding="utf-8").strip()
    assert str(PROJECT_ROOT) not in observed
    assert Path(observed).name == "_lib"

    process = json.loads((attempt_root / "AGENT_PROCESS.json").read_text(encoding="utf-8"))
    assert process["returncode"] == 0 and "error" not in process


def test_run_session_audit_rejects_restricted_paths(tmp_path):
    _audit_session_output("clean stdout", "clean stderr")
    # Repo-local venv or site-packages warning paths must NOT false-positive
    _audit_session_output("", f"{PROJECT_ROOT}/.venv/lib/python3.10/site-packages/numpy/core.py:1: UserWarning")
    for bad_out, bad_err in (
        (f"inspected {PROJECT_ROOT}/data", ""),
        (f"inspected {PROJECT_ROOT}/experiments", ""),
        ("", "opened clinical_dss.csv"),
        ("", "opened clinical.csv"),
        ("read splits.json", ""),
        ("", "saw PREDICTIONS.csv"),
    ):
        with pytest.raises(RuntimeError, match="restricted repository paths"):
            _audit_session_output(bad_out, bad_err)

    cfg = _session_config(tmp_path, tmp_path / "dummy.py")
    cfg_with_custom = RunConfig(path=cfg.path, raw={**cfg.raw, "evaluation": {"clinical": "my_outcomes.csv"}})
    with pytest.raises(RuntimeError, match="restricted repository paths"):
        _audit_session_output("read my_outcomes.csv", "", cfg_with_custom)

    script = tmp_path / "leaky_agent.py"
    script.write_text("print('tried reading clinical_dss.csv')\n", encoding="utf-8")
    attempt_root = tmp_path / "attempt_leaky"
    attempt_root.mkdir()
    with pytest.raises(RuntimeError, match="restricted repository paths"):
        _run_session(_session_config(tmp_path, script), _session_context(), attempt_root, round_index=0)
    process = json.loads((attempt_root / "AGENT_PROCESS.json").read_text(encoding="utf-8"))
    assert "restricted repository paths" in process["error"]
