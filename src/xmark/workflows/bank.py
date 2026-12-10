"""The fold-local biomarker bank and the feedback the agent receives each round.

Every proposed biomarker enters the bank's history with a decision:

- ``dropped_fidelity``     the H&E readout failed the fidelity gate (not deployed);
- ``dropped_coverage``     too many cases without a value, or no variance on the target;
- ``dropped_development``  single-biomarker development C-index below the floor;
- ``active``               retained; part of the fold's panel at the end of discovery.

The agent's input (``DESIGN_INPUT.json``) carries the task, the round request and the full
history of the fold's candidates with their decision, readout fidelity and development
C-index (alone, and as the gain over the retained bank). It holds no patient-level
values and no outer-test outcomes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Mapping, Sequence

from xmark.config import RunConfig
from xmark.util import assert_outcome_free


@dataclass(frozen=True)
class BankPolicy:
    min_non_missing_rate: float = 0.8
    min_value_std: float = 1.0e-8
    min_single_c_index: float = 0.52

    @classmethod
    def from_config(cls, config: RunConfig) -> "BankPolicy":
        bank = config.section("bank")
        return cls(float(bank["min_non_missing_rate"]), float(bank["min_value_std"]), float(bank["min_single_c_index"]))

    def decide(self, *, eligible: bool, coverage: Mapping[str, Any], single_c: float | None) -> tuple[str, str]:
        """(decision, reason) for one candidate, gates in order."""

        if not eligible:
            return "dropped_fidelity", "The H&E readout failed the fidelity gate."
        non_missing, value_std = _finite(coverage.get("non_missing_rate")), _finite(coverage.get("value_std"))
        if non_missing is not None and non_missing < self.min_non_missing_rate:
            return "dropped_coverage", "Too many target cases without a readout value."
        if value_std is not None and value_std <= self.min_value_std:
            return "dropped_coverage", "The deployed readout has no variance."
        if single_c is None or not math.isfinite(single_c):
            return "dropped_development", "No development C-index."
        if single_c < self.min_single_c_index:
            return "dropped_development", "Development C-index below the floor."
        return "active", "Passed the fidelity, coverage and development gates."


@dataclass
class Candidate:
    candidate_uid: str
    spec_name: str
    spec_hash: str
    semantic_biomarker_id: str
    introduced_round: int
    regions: list[str]
    hypothesis: str
    axis_tags: list[str]
    decision: str
    reason: str
    fidelity: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    development: dict[str, Any] = field(default_factory=dict)  # single, bank_plus_candidate, delta_vs_bank

    @property
    def active(self) -> bool:
        return self.decision == "active"


@dataclass
class Bank:
    candidates: list[Candidate] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

    def active(self) -> list[Candidate]:
        return [item for item in self.candidates if item.active]

    def to_dict(self) -> dict[str, Any]:
        return {"candidates": [asdict(item) for item in self.candidates], "history": list(self.history)}


def top_by_single_development(candidates: Sequence[Candidate], cap: int | None) -> list[Candidate]:
    """The ``cap`` candidates with the highest single development C (ties: admission order),
    returned in admission order; ``cap=None`` keeps all."""

    if cap is None or len(candidates) <= cap:
        return list(candidates)
    ranked = sorted(range(len(candidates)), key=lambda i: float(candidates[i].development["single"]), reverse=True)
    kept = set(ranked[:cap])
    return [item for i, item in enumerate(candidates) if i in kept]


def _finite(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _rounded(value: Any) -> float | None:
    number = _finite(value)
    return None if number is None else round(number, 4)


def _drop_empty(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if value not in (None, "", [], {})}


def candidate_feedback(candidate: Candidate) -> dict[str, Any]:
    development = {}
    if _rounded(candidate.development.get("single")) is not None:
        development["singleton"] = {"c_index": _rounded(candidate.development["single"])}
    if _rounded(candidate.development.get("delta_vs_bank")) is not None:
        development["delta"] = {"c_index": _rounded(candidate.development["delta_vs_bank"])}
    fidelity: dict[str, Any] = {"eligible": bool(candidate.fidelity.get("eligible"))}
    if _rounded(candidate.fidelity.get("patch_spearman")) is not None:
        fidelity["patch_spearman"] = _rounded(candidate.fidelity["patch_spearman"])
    match = re.fullmatch(r"bm_v1_(.+)_[0-9a-f]{12}", candidate.semantic_biomarker_id)
    row = {
        "name": candidate.spec_name,
        "semantic_definition": match.group(1) if match else candidate.semantic_biomarker_id,
        "mechanism": candidate.hypothesis.strip() or None,
        "regions": sorted(set(candidate.regions)),
        "axis_tags": list(candidate.axis_tags),
        "status": candidate.decision,
        "development": development,
        "fidelity": fidelity,
    }
    non_missing = _rounded(candidate.coverage.get("non_missing_rate"))
    if non_missing is not None and non_missing < 0.98:
        row["coverage_warning"] = {"non_missing_rate": non_missing}
    return _drop_empty(row)


def design_input(config: RunConfig, round_index: int, bank: Bank) -> dict[str, Any]:
    """The agent's complete input for one round."""

    agent, task = config.agent, config.section("task")
    vocabulary = config.vocabulary
    rows = [candidate_feedback(item) for item in sorted(bank.candidates, key=lambda c: (c.introduced_round, c.spec_name))]
    current_bank: dict[str, Any] = {"size": sum(row["status"] == "active" for row in rows)}
    retained = _rounded((bank.history[-1] if bank.history else {}).get("retained_bank_development_c_index"))
    if retained is not None:
        current_bank["development_oof"] = {"c_index": retained}
    round_request: dict[str, Any] = {
        "round_index": round_index,
        "n_candidates_required": int(config.section("discovery")["candidates_per_round"]),
        "candidate_name_prefix": f"patch_r{round_index:03d}_",
    }
    if vocabulary:
        round_request["primitive_tool_parameters"] = vocabulary
    payload = {
        "task": _drop_empty({
            "disease": agent.get("disease"),
            "task_type": task.get("task_type"),
            "endpoint": task.get("endpoint"),
            "source_modality": agent.get("source_modality"),
            "target_modality": agent.get("target_modality"),
            "region_source": config.section("discovery").get("region_source"),
            "panel": {
                "phenotypes": list(vocabulary.get("phenotypes") or []),
                "phenotype_groups": dict(vocabulary.get("phenotype_groups") or {}),
                "markers": list(vocabulary.get("markers") or []),
            },
        }),
        "round": round_request,
        "feedback": {"current_bank": current_bank, "candidate_results": rows},
    }
    assert_outcome_free(payload, agent_context=True)
    return payload
