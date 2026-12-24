"""Deterministic identities of biomarkers (from their expression) and of their readouts.

``bm_v1_<slug>_<digest12>``: the slug is a readable rendering of the expression tree and
the digest is the SHA-256 of the key-sorted expression, so two specifications with the
same expression share one identity whatever their names.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import re
from typing import Any, Iterable, Mapping

from xmark.grammar.spec import BiomarkerSpecSet, SpecValidationError

SEMANTIC_ID_RULE_VERSION = 1
SEMANTIC_ID_PATTERN = re.compile(r"^bm_v1_[a-z0-9_]+_[0-9a-f]{12}$")
_IDENTITY_KEYS = ("phenotype", "group", "marker_pos", "name", "label", "a", "b", "index")


def canonical_expression(expression: Any) -> Any:
    if isinstance(expression, Mapping):
        return {str(k): canonical_expression(v) for k, v in sorted(expression.items(), key=lambda kv: str(kv[0]))}
    if isinstance(expression, list):
        return [canonical_expression(item) for item in expression]
    return expression


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_") or "value"


def _tokens(expression: Any) -> list[str]:
    if not isinstance(expression, Mapping):
        return [_slug(expression)]
    tokens = [_slug(expression.get("op") or "expr")]
    for key in _IDENTITY_KEYS:
        if key in expression:
            raw = expression[key]
            tokens.extend(_slug(value) for value in (raw if isinstance(raw, list) else [raw]))
    for argument in expression.get("args", []):
        tokens.extend(_tokens(argument))
    if isinstance(expression.get("denom"), Mapping):
        tokens.append("per")
        tokens.extend(_tokens(expression["denom"]))
    return [token for i, token in enumerate(tokens) if i == 0 or tokens[i - 1] != token]


def semantic_identity(expression: Any) -> dict[str, Any]:
    canonical = canonical_expression(expression)
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    slug = "_".join(_tokens(canonical))
    if len(slug) > 64:
        slug = slug[:64].rstrip("_")
    return {
        "semantic_biomarker_id": f"bm_v1_{slug}_{digest[:12]}",
        "identity_rule_version": SEMANTIC_ID_RULE_VERSION,
        "canonical_expression_sha256": digest,
    }


def validate_semantic_identity(identity: Mapping[str, Any], expression: Any) -> None:
    observed = {
        "semantic_biomarker_id": str(identity.get("semantic_biomarker_id") or ""),
        "identity_rule_version": int(identity.get("identity_rule_version") or 0),
        "canonical_expression_sha256": str(identity.get("canonical_expression_sha256") or ""),
    }
    if observed != semantic_identity(expression):
        raise SpecValidationError("Biomarker semantic identity does not match its canonical target expression.")


def validate_identity_collection(identities: Iterable[Mapping[str, Any]]) -> None:
    """Fail if one readable ID resolves to two different expressions."""

    digest_by_id: dict[str, str] = {}
    for identity in identities:
        semantic_id = str(identity.get("semantic_biomarker_id") or "")
        digest = str(identity.get("canonical_expression_sha256") or "")
        if digest_by_id.setdefault(semantic_id, digest) != digest:
            raise SpecValidationError(f"Ambiguous semantic biomarker ID collision: {semantic_id!r}.")


def with_identities(spec_set: BiomarkerSpecSet) -> BiomarkerSpecSet:
    """Attach the semantic identity to every spec of an agent-written set."""

    specs = [
        replace(spec, version=max(2, int(spec.version)), semantic_identity=semantic_identity(spec.target["expr"]))
        for spec in spec_set.specs
    ]
    return BiomarkerSpecSet(
        name=spec_set.name,
        specs=specs,
        provenance={**spec_set.provenance, "outcome_isolated": True},
        version=max(2, int(spec_set.version)),
    )

