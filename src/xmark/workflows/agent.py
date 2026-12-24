"""The proposal agent: its two in-session tools, round validation and invocation.

Inside a proposal session the agent (Codex CLI, driven by
``skills/biomarker-round-propose/SKILL.md``) reads ``DESIGN_INPUT.json`` and writes its
round into an artifact directory. Two helpers are available to it::

    python -m xmark.workflows.agent list_biomarker_primitives --params '<JSON>'
    python -m xmark.workflows.agent validate_biomarker_specs --params '{"spec_set": "<PATH>"}'

Each session launches in a dedicated temporary workspace provisioned with only the round's
design input and skill files. Proposals must pass ``validate_round`` and are evaluated
solely through the declarative grammar interpreter.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from xmark.config import RunConfig
from xmark.grammar.identity import with_identities
from xmark.grammar.primitives import primitive_catalog
from xmark.grammar.spec import (
    READOUT_REGIONS,
    READOUT_STATS,
    BiomarkerSpecSet,
    spec_set_from_dict,
    validate_expression_vocabulary,
)
from xmark.readouts import readout_columns
from xmark.util import ConfigurationError, assert_outcome_free, json_safe, read_json, write_json

TOOL_MODE_ENV, TOOL_MODE = "XMARK_AGENT_TOOL_MODE", "biomarker-round-propose"
VOCABULARY_ENV = "XMARK_AGENT_PRIMITIVE_PARAMETERS"
DESIGN_INPUT_ENV = "XMARK_AGENT_DESIGN_INPUT"
TOOLS = ("list_biomarker_primitives", "validate_biomarker_specs")
MAX_REGIONS, MAX_STATISTICS = 2, 4
USAGE_LIMIT_MARKERS = ("you've hit your usage limit", "429 too many requests", "status: 429")
REASONING_FIELDS = (
    "hypothesis", "task_link", "panel_link", "feedback_response", "nearest_bank_concept",
    "differentiation", "expected_bank_increment", "falsification", "region_rationale",
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RESTRICTED_SESSION_FILENAMES = ("clinical_dss.csv", "clinical.csv", "splits.json", "PREDICTIONS.csv")


# ------------------------------------------------------------------ in-session tools


def _load_spec_set(value: Any) -> BiomarkerSpecSet:
    if isinstance(value, BiomarkerSpecSet):
        return value
    payload = value if isinstance(value, Mapping) else json.loads(Path(str(value)).expanduser().read_text(encoding="utf-8"))
    return spec_set_from_dict(payload)


def list_biomarker_primitives(*, phenotypes=None, phenotype_groups=None, markers=None, allowed_ops=None) -> dict[str, Any]:
    return primitive_catalog(phenotypes=phenotypes, phenotype_groups=phenotype_groups, markers=markers, allowed_ops=allowed_ops)


def validate_biomarker_specs(spec_set: Any, *, phenotypes=None, phenotype_groups=None, markers=None, allowed_ops=None) -> dict[str, Any]:
    """Grammar, types, readouts and panel vocabulary of a specification set."""

    loaded = _load_spec_set(spec_set)
    for spec in loaded.specs:
        validate_expression_vocabulary(spec.target["expr"], phenotypes=phenotypes, phenotype_groups=phenotype_groups, markers=markers)
        if allowed_ops is not None:
            used = {str(node["op"]) for node in _nodes(spec.target["expr"]) if "op" in node}
            if used - set(allowed_ops):
                raise ValueError(f"Spec {spec.name!r} uses operations outside allowed_ops: {sorted(used - set(allowed_ops))}.")
    return {"status": "pass", "spec_set_name": loaded.name, "spec_set_hash": loaded.content_hash(),
            "n_specs": len(loaded.specs), "valid_specs": [spec.name for spec in loaded.specs], "outcome_isolated": True}


def _nodes(expression: Any):
    if isinstance(expression, Mapping):
        yield expression
        for value in expression.values():
            yield from _nodes(value)
    elif isinstance(expression, list):
        for value in expression:
            yield from _nodes(value)


def call_tool(name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    if name not in TOOLS:
        raise KeyError(f"Tool {name!r} is unavailable to the proposal agent; allowed={list(TOOLS)}")
    params = dict(parameters)
    if name == "list_biomarker_primitives":
        return list_biomarker_primitives(**params)
    reasoning = params.pop("reasoning", None)
    vocabulary = json.loads(os.environ.get(VOCABULARY_ENV) or "{}")
    for key in ("phenotypes", "phenotype_groups", "markers", "allowed_ops"):  # enforce configured panel vocabulary
        if key in vocabulary:
            params[key] = vocabulary[key]
    result = validate_biomarker_specs(**params)
    if os.environ.get(DESIGN_INPUT_ENV):  # the round's own rules, as validate_round applies them
        round_info = read_json(Path(os.environ[DESIGN_INPUT_ENV]), label="design input")["round"]
        check_round_rules(_load_spec_set(params["spec_set"]), str(round_info["candidate_name_prefix"]),
                          int(round_info["n_candidates_required"]))
    if reasoning is not None:
        context = read_json(Path(os.environ[DESIGN_INPUT_ENV]), label="design input")
        checked = validate_reasoning(read_json(Path(str(reasoning)).expanduser(), label="round reasoning"), context,
                                     [spec.name for spec in _load_spec_set(params["spec_set"]).specs])
        result["reasoning_evidence"] = {"status": "pass", "round_index": checked["round_index"],
                                        "candidate_count": len(checked["candidate_decisions"])}
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m xmark.workflows.agent")
    parser.add_argument("operation", choices=TOOLS)
    parser.add_argument("--params", default="{}", help="JSON object of keyword arguments")
    arguments = parser.parse_args(argv)
    if os.environ.get(TOOL_MODE_ENV) != TOOL_MODE:
        print("These helpers are available only inside a proposal-agent session.", file=sys.stderr)
        return 2
    try:
        parameters = json.loads(arguments.params)
        if not isinstance(parameters, Mapping):
            raise ValueError("--params must decode to a JSON object.")
        result = call_tool(arguments.operation, parameters)
    except Exception as exc:  # concise repair feedback for the agent
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


# ------------------------------------------------------------------ round validation


def validate_reasoning(payload: Mapping[str, Any], context: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    """Check ``ROUND_REASONING.json``: one complete decision per spec; from round 1 on it must
    quote a prior candidate and state a change of strategy. The task and panel binding is
    attached from the design input."""

    def text(value: Any, label: str) -> str:
        if not str(value or "").strip():
            raise ValueError(f"ROUND_REASONING field {label!r} must be non-empty text.")
        return str(value).strip()

    assert_outcome_free(payload, agent_context=True)
    round_index = int(context["round"]["round_index"])
    if int(payload.get("schema_version", -1)) != 1 or int(payload.get("round_index", -1)) != round_index:
        raise ValueError(f"ROUND_REASONING needs schema_version 1 and round_index {round_index}.")
    decisions: dict[str, dict[str, Any]] = {}
    for row in payload.get("candidate_decisions") or []:
        name = text(row.get("spec_name"), "candidate_decisions[].spec_name")
        if name in decisions:
            raise ValueError(f"candidate_decisions lists {name!r} more than once.")
        decisions[name] = {**row, "spec_name": name, **{f: text(row.get(f), f"{name}.{f}") for f in REASONING_FIELDS}}
    if set(decisions) != set(names):
        raise ValueError(f"candidate_decisions must cover exactly the proposed specs: {sorted(set(names) ^ set(decisions))}.")
    used = payload.get("feedback_used")
    if not isinstance(used, list) or not used:
        raise ValueError("ROUND_REASONING feedback_used must be a non-empty list.")
    used = [text(item, "feedback_used[]") for item in used]
    strategy = text(payload.get("strategy_update"), "strategy_update")
    rows = list(context["feedback"].get("candidate_results") or [])
    prior = [str(row.get("name")) for row in rows]
    if round_index > 0 and prior:
        if not any(name in item for item in used for name in prior):
            raise ValueError("From round 1 on, feedback_used must quote a candidate name from feedback.candidate_results.")
        if re.sub(r"[^a-z]+", " ", strategy.lower()).strip() in {"same", "none", "unchanged", "no change", "n a", "na"}:
            raise ValueError("From round 1 on, strategy_update must state what changed in response to feedback.")
    task = dict(context["task"])
    panel = dict(task.pop("panel", {}))
    panel["active_bank_candidates"] = sorted(str(r["name"]) for r in rows if r.get("status") == "active")
    return {"schema_version": 1, "round_index": round_index, "task_binding": task, "panel_binding": panel,
            "feedback_used": used, "strategy_update": strategy, "candidate_decisions": [decisions[n] for n in names]}


def check_round_rules(specs: Any, prefix: str, expected: int) -> None:
    """Exactly ``expected`` specs named ``prefix*``; 1-4 distinct stats with mean; 1-2 distinct regions."""

    if len(specs.specs) != expected or any(not s.name.startswith(prefix) for s in specs.specs):
        raise ConfigurationError(f"A round needs exactly {expected} specifications named {prefix}*.")
    for spec in specs.specs:
        stats, regions = list(spec.readout["stats"]), list(spec.readout["regions"])
        if not 1 <= len(stats) <= MAX_STATISTICS or len(set(stats)) != len(stats) or "mean" not in stats:
            raise ConfigurationError("Each specification declares one to four distinct statistics including mean.")
        if not 1 <= len(regions) <= MAX_REGIONS or len(set(regions)) != len(regions):
            raise ConfigurationError("Each specification declares one or two distinct regions.")


def validate_round(config: RunConfig, artifacts: Path, round_index: int, context: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an agent's round and return the files that become the round's record."""

    raw = read_json(artifacts / "BIOMARKER_SPECS" / f"round_{round_index:03d}_candidates.json", label="round specifications")
    specs = spec_set_from_dict(raw)
    expected = int(config.section("discovery")["candidates_per_round"])
    check_round_rules(specs, f"patch_r{round_index:03d}_", expected)
    vocabulary = config.vocabulary
    validate_biomarker_specs(
        specs,
        phenotypes=vocabulary.get("phenotypes"),
        phenotype_groups=vocabulary.get("phenotype_groups"),
        markers=vocabulary.get("markers"),
        allowed_ops=vocabulary.get("allowed_ops"),
    )
    specs = with_identities(specs)
    notes = read_json(artifacts / "ROUND_CANDIDATES.json") if (artifacts / "ROUND_CANDIDATES.json").is_file() else {}
    by_name = {str(r.get("spec_name") or r.get("name")): dict(r) for r in notes.get("candidates") or [] if isinstance(r, Mapping)}
    rows = []
    for index, spec in enumerate(specs.specs, start=1):
        row = by_name.get(spec.name, {})
        row.update({
            "candidate_uid": str(row.get("candidate_uid") or f"r{round_index:03d}_c{index:03d}"),
            "name": spec.name,
            "spec_name": spec.name,
            "biologically_valid_regions": list(spec.readout["regions"]),
            "region_rationale": str(row.get("region_rationale") or spec.definition.get("region_rationale") or ""),
            "readout_columns": readout_columns(spec),
            "validation_status": "pass",
        })
        rows.append(row)
    record = {
        "VALIDATED_PROPOSAL.json": specs.to_dict(),
        "ROUND_CANDIDATES.json": {**notes, "round_index": round_index, "status": "pass", "n_candidates": expected, "candidates": rows},
    }
    if not (artifacts / "ROUND_REASONING.json").is_file():
        raise ConfigurationError("The round wrote no ROUND_REASONING.json.")
    record["ROUND_REASONING.json"] = validate_reasoning(read_json(artifacts / "ROUND_REASONING.json"), context,
                                                        [s.name for s in specs.specs])
    return record


# ------------------------------------------------------------------ invocation


def _prompt(skill: Path, design: Path, artifacts: Path) -> str:
    return (
        "You are an outcome-isolated biomarker proposal executor. "
        f"Read {skill} and {design}; write outputs only under {artifacts}. Do not read clinical rows, outcomes, "
        "predictions, outer-test evidence, final-validation evidence, or unrelated run outputs."
    )


def _restricted_session_tokens(config: RunConfig | None = None) -> tuple[str, ...]:
    """Concrete restricted directories and filenames; never matches bare site-packages or repo-local venv paths."""

    tokens: list[str] = list(RESTRICTED_SESSION_FILENAMES)
    if PACKAGE_ROOT.parent.name == "src" and (PROJECT_ROOT / "pyproject.toml").is_file():
        for subdir in ("data", "experiments"):
            tokens.append(str(PROJECT_ROOT / subdir))
    if config is not None:
        if config.raw.get("evaluation") or config.raw.get("cv"):
            tokens.append(str(config.output))
        for section, key in (("evaluation", "clinical"), ("cv", "splits"), ("target", "splits")):
            if (config.raw.get(section) or {}).get(key):
                path = config.file(section, key)
                tokens.extend((str(path), path.name))
    return tuple(dict.fromkeys(t for t in tokens if t))


def _audit_session_output(stdout: str, stderr: str, config: RunConfig | None = None) -> None:
    """Reject sessions whose captured log references clinical/split files or restricted run directories."""

    log = f"{stdout}\n{stderr}"
    matched = [token for token in _restricted_session_tokens(config) if token in log]
    if matched:
        raise RuntimeError(f"Agent session log referenced restricted repository paths: {matched}")


def _run_session(config: RunConfig, context: Mapping[str, Any], attempt_root: Path, round_index: int) -> dict[str, Any]:
    """One proposal-agent session in a temporary workspace; returns the validated round record or raises."""

    agent = config.agent
    with tempfile.TemporaryDirectory(prefix="xmark-agent-") as raw:
        workspace = Path(raw).resolve()
        artifacts = workspace / "round" / "artifacts"
        artifacts.mkdir(parents=True)
        design = workspace / "round" / "DESIGN_INPUT.json"
        write_json(design, context)
        skill_dir = config.file("agent", "skill_path").parent
        shutil.copytree(skill_dir, workspace / "skills" / skill_dir.name)
        if (skill_dir.parent / "shared-references").is_dir():
            shutil.copytree(skill_dir.parent / "shared-references", workspace / "skills" / "shared-references")
        lib_dir = workspace / "_lib"
        shutil.copytree(PACKAGE_ROOT, lib_dir / "xmark", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        prompt = _prompt(workspace / "skills" / skill_dir.name / "SKILL.md", design, artifacts)
        command = [str(c).replace("{workspace}", str(workspace)).replace("{prompt}", prompt) for c in agent["command"]]
        if command[0].startswith(("./", "../")):  # launcher shipped with the repository, relative to the config
            command[0] = str((config.path.parent / command[0]).resolve())
        environment = {
            **os.environ,
            TOOL_MODE_ENV: TOOL_MODE,
            DESIGN_INPUT_ENV: str(design),
            VOCABULARY_ENV: json.dumps(config.vocabulary, sort_keys=True),
            "XMARK_ARTIFACT_ROOT": str(artifacts),
            "PYTHONPATH": str(lib_dir),
        }
        process: dict[str, Any] = {"command": command}
        try:
            completed = subprocess.run(command, cwd=workspace, env=environment, capture_output=True, text=True,
                                       timeout=float(agent["timeout_seconds"]), check=False)
            process.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
            if completed.returncode != 0:
                raise RuntimeError(f"agent exited with status {completed.returncode}")
            _audit_session_output(completed.stdout, completed.stderr, config)
            return validate_round(config, artifacts, round_index, context)
        except Exception as exc:
            process["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            shutil.copytree(artifacts, attempt_root / "artifacts", dirs_exist_ok=True)
            write_json(attempt_root / "AGENT_PROCESS.json", {**process, "finished_at": datetime.now(timezone.utc).isoformat()})


def _is_usage_limit(attempt_root: Path) -> bool:
    process = read_json(attempt_root / "AGENT_PROCESS.json")
    text = " ".join(str(process.get(k) or "") for k in ("stdout", "stderr", "error")).lower()
    return any(marker in text for marker in USAGE_LIMIT_MARKERS)


def _invoke(config: RunConfig, context: Mapping[str, Any], round_root: Path, round_index: int) -> dict[str, Any]:
    """Run sessions until one round validates (``max_attempts``).

    Usage-limit stops are retried after a delay and not counted, up to ``usage_limit_max_waits``.
    """

    failures, counted, attempt, waits = [], 0, 0, 0
    while counted < int(config.agent["max_attempts"]):
        attempt_root = round_root / "agent" / f"attempt_{attempt:03d}"
        attempt += 1
        if attempt_root.exists():
            continue
        attempt_root.mkdir(parents=True)
        try:
            return _run_session(config, context, attempt_root, round_index)
        except Exception as exc:
            if _is_usage_limit(attempt_root) and waits < int(config.agent.get("usage_limit_max_waits", 60)):
                waits += 1
                time.sleep(float(config.agent.get("usage_limit_retry_delay_seconds", 120)))
                continue
            counted += 1
            failures.append(f"{attempt_root.name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No valid proposal after the allowed attempts: " + "; ".join(failures))


def same_input(left: Any, right: Any, rel_tol: float = 1e-9) -> bool:
    """Structural equality with floating-point tolerance (rel_tol, abs_tol=1e-12)."""

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(same_input(left[k], right[k], rel_tol) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_input(a, b, rel_tol) for a, b in zip(left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=rel_tol, abs_tol=1e-12)
    return left == right


def propose(config: RunConfig, round_root: Path, repetition: int, fold: int, round_index: int,
            context: Mapping[str, Any]) -> tuple[BiomarkerSpecSet, dict[str, dict[str, Any]]]:
    """The round's validated specifications and the agent's per-candidate notes.

    A round that already has a validated proposal for the same agent input (an interrupted
    fold being rerun) reuses it instead of calling the agent again.
    """

    artifacts = round_root / "artifacts"
    context = json_safe(context)
    design_path = round_root / "DESIGN_INPUT.json"
    if (artifacts / "VALIDATED_PROPOSAL.json").is_file() and design_path.is_file() \
            and not same_input(read_json(design_path), context):
        raise ConfigurationError(f"{round_root}: stored proposal was made from a different agent input.")
    write_json(design_path, context)
    if not (artifacts / "VALIDATED_PROPOSAL.json").is_file():
        for name, payload in _invoke(config, context, round_root, round_index).items():
            write_json(artifacts / name, payload)
    specs = spec_set_from_dict(read_json(artifacts / "VALIDATED_PROPOSAL.json"))
    notes_path = artifacts / "ROUND_CANDIDATES.json"
    notes = read_json(notes_path).get("candidates", []) if notes_path.is_file() else []
    return specs, {str(row.get("spec_name")): dict(row) for row in notes}


if __name__ == "__main__":
    raise SystemExit(main())
