"""Small shared helpers: errors, JSON files, hashing and the outcome-isolation guard."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class ConfigurationError(ValueError):
    """A run input or artifact is missing or inconsistent."""


class OutcomeIsolationError(ValueError):
    """An outcome-bearing field reached code that must never see outcomes."""


# Keys that may not appear in anything an agent reads or a biomarker is computed from.
_OUTCOME_KEYS = frozenset(
    {
        "case_labels", "clinical", "clinical_data", "clinical_rows", "event", "events",
        "final_validation", "final_validation_metrics", "label", "labels", "outcome",
        "outcomes", "outer_test", "outer_test_metrics", "prediction", "predictions",
        "response", "responses", "survival_time", "test_predictions",
    }
)
_AGENT_KEYS = _OUTCOME_KEYS | frozenset(
    {
        "case_id", "case_ids", "patient_id", "patient_ids", "missing_cases",
        "missing_slides", "row_values", "slide_id", "slide_ids", "test_c_index",
    }
)


def assert_outcome_free(value: Any, *, agent_context: bool = False, path: str = "root") -> None:
    """Reject payloads that carry outcomes (or, for agent inputs, row-level identifiers).

    ``label`` is allowed as a grammar parameter inside a biomarker expression.
    """

    forbidden = _AGENT_KEYS if agent_context else _OUTCOME_KEYS
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key).strip().lower()
            pattern = agent_context and (name.startswith("test_") or name.endswith("_predictions"))
            grammar_label = name == "label" and ".target.expr" in path
            if (name in forbidden or pattern) and not grammar_label:
                raise OutcomeIsolationError(f"Forbidden key {key!r} at {path}.")
            assert_outcome_free(item, agent_context=agent_context, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_outcome_free(item, agent_context=agent_context, path=f"{path}[{index}]")


def content_hash(payload: Mapping[str, Any]) -> str:
    """Short deterministic ID of a JSON-like payload."""

    encoded = json.dumps(dict(payload), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def read_json(path: Path, *, label: str = "JSON file") -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigurationError(f"Missing {label}: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ConfigurationError(f"{label} must be a JSON object: {path}")
    return dict(payload)


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def design_input_text(payload: Mapping[str, Any]) -> str:
    """Agent input with one candidate per line, so a long history stays readable."""

    feedback = dict(payload["feedback"])
    candidates = list(feedback.pop("candidate_results", []) or [])
    lines = ["{", f'  "task": {_compact(payload["task"])},', f'  "round": {_compact(payload["round"])},',
             '  "feedback": {']
    lines += [f"    {json.dumps(key)}: {_compact(value)}," for key, value in feedback.items()]
    lines.append('    "candidate_results": [')
    lines += [f"      {_compact(row)}{',' if i + 1 < len(candidates) else ''}" for i, row in enumerate(candidates)]
    lines += ["    ]", "  }", "}"]
    return "\n".join(lines) + "\n"


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write atomically; agent inputs use the line-per-candidate layout."""

    safe = json_safe(dict(payload))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name == "DESIGN_INPUT.json":
        text = design_input_text(safe)
    else:
        text = json.dumps(safe, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def save_array(path: Path, values: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npy")
    np.save(temporary, np.asarray(values), allow_pickle=False)
    os.replace(temporary, path)
