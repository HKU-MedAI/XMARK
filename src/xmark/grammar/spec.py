"""Biomarker specifications: schema, type contract and validation.

A specification names one patch-level quantity computed from the reference cell table
of a patch (``target.expr``, an expression over the operations below) and how it is read
out on target slides (``readout``: tissue regions x per-region statistics).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Iterator, Mapping, Sequence

from xmark.util import assert_outcome_free, content_hash


class SpecValidationError(ValueError):
    pass


NAME_RE = re.compile(r"^patch_[a-zA-Z0-9_]+$")
READOUT_REGIONS = ("whole_slide", "tumor_core", "tumor_stroma_interface", "infiltrating_edge")
READOUT_STATS = (
    "mean", "top10_mean", "q75", "q90", "high_fraction_q75", "std", "iqr", "entropy",
    "q10", "bottom10_mean",
)
DEFAULT_READOUT = {"regions": ["whole_slide"], "stats": ["mean"]}
MARKER_THRESHOLD_OPERATORS = {">thr": "gt", ">": "gt", "positive": "gt", ">=thr": "ge", ">=": "ge"}
MARKER_THRESHOLD_RULES = tuple(MARKER_THRESHOLD_OPERATORS)


def _signature(argument_type: str | None, min_args: int, max_args: int, returns: str) -> dict[str, Any]:
    return {"argument_type": argument_type, "min_args": min_args, "max_args": max_args, "returns": returns}


# operation -> (argument type, arity, result type); the three types are
# ``selection`` (a set of cells), ``labels`` (a phenotype label per cell) and ``scalar``.
PRIMITIVE_TYPE_SIGNATURES: dict[str, dict[str, Any]] = {
    "select": _signature(None, 0, 0, "selection"),
    "phenotype_label": _signature(None, 0, 0, "labels"),
    **{op: _signature(None, 0, 0, "scalar") for op in ("field", "scalar")},
    **{op: _signature("scalar", 1, 1, "scalar") for op in ("clip", "log1p", "neg", "zscore")},
    **{op: _signature("scalar", 2, 20, "scalar") for op in ("add", "div", "mul", "sub")},
    **{
        op: _signature("selection", 1, 1, "scalar")
        for op in ("component_count", "component_size", "count", "density", "fraction", "ripley_k")
    },
    **{
        op: _signature("selection", 2, 2, "scalar")
        for op in ("co_neighborhood", "contact_ratio", "mixing", "proximity")
    },
    **{op: _signature("selection", 3, 3, "scalar") for op in ("barrier_score", "motif_enrich")},
    **{
        op: _signature("labels", 1, 1, "scalar")
        for op in ("dispersion", "diversity", "interaction", "label_distance", "transition")
    },
    "entropy": _signature("labels", 0, 1, "scalar"),
}
KNOWN_OPS = frozenset(PRIMITIVE_TYPE_SIGNATURES)
VALID_FIELDS: frozenset[str] = frozenset()
ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "select": frozenset({"op", "args", "phenotype", "group", "marker_pos"}),
    "phenotype_label": frozenset({"op", "args", "phenotype_order"}),
    "field": frozenset({"op", "args", "name"}),
    "scalar": frozenset({"op", "args", "value"}),
    "clip": frozenset({"op", "args", "min", "max"}),
    "fraction": frozenset({"op", "args", "denom"}),
    "ripley_k": frozenset({"op", "args", "radii"}),
    "component_count": frozenset({"op", "args", "radius_um", "min_size"}),
    "component_size": frozenset({"op", "args", "radius_um", "min_size"}),
    "dispersion": frozenset({"op", "args", "label", "min_count"}),
    "diversity": frozenset({"op", "args", "index"}),
    "entropy": frozenset({"op", "args", "index"}),
    "interaction": frozenset({"op", "args", "a", "b", "radius_um"}),
    "label_distance": frozenset({"op", "args", "a", "b", "summary"}),
    **{
        op: frozenset({"op", "args", "radius_um"})
        for op in ("barrier_score", "co_neighborhood", "contact_ratio", "mixing", "motif_enrich", "proximity")
    },
    **{
        op: frozenset({"op", "args"})
        for op in ("add", "count", "density", "div", "log1p", "mul", "neg", "sub", "transition", "zscore")
    },
}
_RADIUS_OPS = frozenset(
    {"barrier_score", "co_neighborhood", "component_count", "component_size", "contact_ratio",
     "interaction", "mixing", "motif_enrich", "proximity"}
)
_LABEL_INDEX_PARAMETERS = {"dispersion": ("label",), "interaction": ("a", "b"), "label_distance": ("a", "b")}
_COUNT_PARAMETERS = {
    "component_count": (("min_size", 0),),
    "component_size": (("min_size", 0),),
    "dispersion": (("min_count", 2),),
}
_CHOICE_PARAMETERS = {
    "diversity": {"index": ("shannon", "simpson", "richness")},
    "entropy": {"index": ("shannon", "simpson", "richness")},
    "label_distance": {"summary": ("mean", "median")},
}


@dataclass(frozen=True)
class BiomarkerSpec:
    name: str
    target: dict[str, Any]
    readout: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_READOUT))
    provenance: dict[str, Any] = field(default_factory=dict)
    definition: dict[str, Any] = field(default_factory=dict)
    version: int = 1
    semantic_identity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "version": self.version,
            "target": dict(self.target),
            "readout": dict(self.readout),
            "provenance": dict(self.provenance),
            "definition": dict(self.definition),
        }
        if self.semantic_identity:
            payload["identity"] = dict(self.semantic_identity)
        return payload

    def content_hash(self) -> str:
        return content_hash(self.to_dict())

    @property
    def semantic_biomarker_id(self) -> str | None:
        value = self.semantic_identity.get("semantic_biomarker_id")
        return None if value is None else str(value)


@dataclass(frozen=True)
class BiomarkerSpecSet:
    name: str
    specs: list[BiomarkerSpec]
    provenance: dict[str, Any] = field(default_factory=dict)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "provenance": dict(self.provenance),
            "specs": [spec.to_dict() for spec in self.specs],
        }

    def content_hash(self) -> str:
        return content_hash(self.to_dict())


def _args(node: Mapping[str, Any]) -> list[Any]:
    args = node.get("args", [])
    if not isinstance(args, list):
        raise SpecValidationError("Expression args must be a list.")
    return args


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_parameters(op: str, expr: Mapping[str, Any]) -> None:
    """Check the parameters the interpreter reads beside ``args``."""

    for key in _LABEL_INDEX_PARAMETERS.get(op, ()):
        if key in expr and (not _is_integer(expr[key]) or expr[key] < 0):
            raise SpecValidationError(
                f"{op} {key} must be a non-negative integer label index, not {expr[key]!r}. Indices follow "
                "phenotype_label's phenotype_order."
            )
    if op in _LABEL_INDEX_PARAMETERS:
        substrate = _args(expr)[0]
        if isinstance(substrate, Mapping) and substrate.get("op") == "phenotype_label":
            order = substrate.get("phenotype_order")
            if not isinstance(order, list) or not order:
                raise SpecValidationError(
                    f"{op} requires phenotype_label with an explicit non-empty phenotype_order "
                    "so label indices stay consistent across patches."
                )
    for key, minimum in _COUNT_PARAMETERS.get(op, ()):
        if key in expr and (not _is_integer(expr[key]) or expr[key] < minimum):
            qualifier = f"an integer >= {minimum}" if minimum > 0 else "a non-negative integer"
            raise SpecValidationError(f"{op} {key} must be {qualifier}, not {expr[key]!r}.")
    for key, allowed in _CHOICE_PARAMETERS.get(op, {}).items():
        if key in expr and expr[key] not in allowed:
            raise SpecValidationError(f"{op} {key} must be one of {', '.join(allowed)}, not {expr[key]!r}.")
    if op == "ripley_k" and "radii" in expr:
        radii = expr["radii"]
        if not isinstance(radii, list) or not radii or any(not _is_number(r) or r <= 0 for r in radii):
            raise SpecValidationError("ripley_k radii must be a non-empty list of finite positive numbers in micrometres.")
    if op == "phenotype_label" and "phenotype_order" in expr:
        order = expr["phenotype_order"]
        if not isinstance(order, list) or not all(isinstance(n, str) and n.strip() for n in order):
            raise SpecValidationError("phenotype_label phenotype_order must be a list of phenotype names.")
    if op == "clip":
        for key in ("min", "max"):
            if key in expr and not _is_number(expr[key]):
                raise SpecValidationError(f"clip {key} must be a finite number, not {expr[key]!r}.")
        if "min" in expr and "max" in expr and float(expr["min"]) > float(expr["max"]):
            raise SpecValidationError("clip min must be <= max.")
    if op == "fraction" and "denom" in expr and not isinstance(expr["denom"], Mapping):
        raise SpecValidationError("fraction.denom must be a selection expression.")
    if op in _RADIUS_OPS:
        radius = expr.get("radius_um", 50.0)
        if not _is_number(radius):
            raise SpecValidationError(f"{op} radius_um must be a finite number in micrometres, not {radius!r}.")
        if radius <= 0:
            raise SpecValidationError(f"{op} radius_um must be positive.")


def validate_expression(
    expr: Any,
    *,
    _is_root: bool = True,
    allowed_fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> None:
    """Grammar and arity of one expression tree."""

    if _is_number(expr):
        return
    if not isinstance(expr, Mapping):
        raise SpecValidationError("Expressions must be finite numeric literals or mappings.")
    op = str(expr.get("op", ""))
    if op not in KNOWN_OPS:
        raise SpecValidationError(f"Unsupported biomarker primitive: {op!r}")
    extra = sorted(set(expr) - ALLOWED_KEYS[op])
    if extra:
        raise SpecValidationError(
            f"{op} has unsupported parameter key(s): {extra}; allowed={sorted(ALLOWED_KEYS[op])}."
        )
    if op == "zscore" and not _is_root:
        raise SpecValidationError("zscore is only allowed at the root of target.expr.")
    args = _args(expr)
    signature = PRIMITIVE_TYPE_SIGNATURES[op]
    if not signature["min_args"] <= len(args) <= signature["max_args"]:
        raise SpecValidationError(
            f"{op} expects {signature['min_args']}..{signature['max_args']} args, got {len(args)}."
        )
    if op == "select" and not any(key in expr for key in ("phenotype", "group", "marker_pos")):
        raise SpecValidationError(
            "select requires at least one of phenotype, group or marker_pos. Keys given "
            "together combine: phenotype with marker_pos selects the marker-positive cells "
            "of that phenotype."
        )
    if op == "field":
        name = expr.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SpecValidationError("field requires a non-empty name.")
        field_catalog = VALID_FIELDS if allowed_fields is None else frozenset(map(str, allowed_fields))
        if name not in field_catalog:
            if not field_catalog:
                raise SpecValidationError(
                    f"field {name!r} is unavailable because no patch fields are registered in the catalog."
                )
            raise SpecValidationError(f"field declares unknown field {name!r}; allowed={sorted(field_catalog)}.")
    if op == "scalar":
        if "value" not in expr or not _is_number(expr["value"]):
            raise SpecValidationError("scalar requires a finite numeric value.")
    _validate_parameters(op, expr)
    for arg in args:
        validate_expression(arg, _is_root=False, allowed_fields=allowed_fields)
    if isinstance(expr.get("denom"), Mapping):
        validate_expression(expr["denom"], _is_root=False, allowed_fields=allowed_fields)


def infer_expression_type(expr: Any) -> str:
    """Result type of an expression; fails if an argument has the wrong type."""

    if _is_number(expr):
        return "scalar"
    op = str(expr.get("op", ""))
    signature = PRIMITIVE_TYPE_SIGNATURES.get(op)
    if signature is None:
        raise SpecValidationError(f"Unsupported biomarker primitive: {op!r}")
    child_types = [infer_expression_type(arg) for arg in _args(expr)]
    expected = signature["argument_type"]
    if expected is not None and any(kind != expected for kind in child_types):
        raise SpecValidationError(f"{op} requires {expected} argument(s); got {child_types}.")
    denominator = expr.get("denom")
    if isinstance(denominator, Mapping) and infer_expression_type(denominator) != "selection":
        raise SpecValidationError("fraction.denom must be a selection expression.")
    return str(signature["returns"])


def validate_scalar_expression(
    expr: Any,
    *,
    allowed_fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> None:
    validate_expression(expr, allowed_fields=allowed_fields)
    if infer_expression_type(expr) != "scalar":
        raise SpecValidationError("Biomarker target expression root must produce a scalar.")


def primitive_type_contract() -> dict[str, Any]:
    return {
        "root_type": "scalar",
        "types": ["labels", "scalar", "selection"],
        "operations": {op: dict(PRIMITIVE_TYPE_SIGNATURES[op]) for op in sorted(PRIMITIVE_TYPE_SIGNATURES)},
        "special_fields": {
            "fraction.denom": {"type": "selection", "required": False},
            "select.marker_pos": {
                "type": "mapping",
                "required": False,
                "key_type": "non_empty_string",
                "value_type": "string",
                "allowed_values": list(MARKER_THRESHOLD_RULES),
            },
        },
    }


def _validate_readout(readout: Mapping[str, Any]) -> None:
    regions = readout.get("regions", DEFAULT_READOUT["regions"])
    stats = readout.get("stats", DEFAULT_READOUT["stats"])
    if not isinstance(regions, list) or not regions:
        raise SpecValidationError("readout.regions must be a non-empty list.")
    if not isinstance(stats, list) or not stats:
        raise SpecValidationError("readout.stats must be a non-empty list.")
    unknown_regions = sorted(set(map(str, regions)) - set(READOUT_REGIONS))
    unknown_stats = sorted(set(map(str, stats)) - set(READOUT_STATS))
    if unknown_regions:
        raise SpecValidationError(f"Unsupported readout regions: {unknown_regions}")
    if unknown_stats:
        raise SpecValidationError(f"Unsupported readout stats: {unknown_stats}")
    # high_fraction_q75 compares a region with the case's own upper quartile over all
    # patches; over the whole slide it is about 0.25 by construction.
    if "whole_slide" in map(str, regions) and "high_fraction_q75" in map(str, stats):
        raise SpecValidationError("high_fraction_q75 is undefined for the whole_slide region.")


def validate_spec(
    spec: BiomarkerSpec,
    *,
    allowed_fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> None:
    from xmark.grammar.identity import validate_semantic_identity

    if not NAME_RE.fullmatch(spec.name):
        raise SpecValidationError(f"Invalid BiomarkerSpec name: {spec.name!r}")
    validate_scalar_expression(spec.target["expr"], allowed_fields=allowed_fields)
    _validate_readout(spec.readout)
    if spec.semantic_identity:
        if spec.version < 2:
            raise SpecValidationError("Biomarker semantic identity requires BiomarkerSpec version >= 2.")
        validate_semantic_identity(spec.semantic_identity, spec.target["expr"])
    elif spec.version >= 2:
        raise SpecValidationError("BiomarkerSpec version >= 2 requires an explicit semantic identity.")


def spec_from_dict(
    payload: Mapping[str, Any],
    *,
    allowed_fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> BiomarkerSpec:
    target = payload.get("target")
    if not isinstance(target, Mapping) or not isinstance(target.get("expr"), Mapping):
        raise SpecValidationError("BiomarkerSpec target.expr is required.")
    validate_scalar_expression(target["expr"], allowed_fields=allowed_fields)  # grammar errors first: clearer repair feedback
    assert_outcome_free(payload)
    readout = payload.get("readout", DEFAULT_READOUT)
    if not isinstance(readout, Mapping):
        raise SpecValidationError("BiomarkerSpec readout must be a mapping.")
    spec = BiomarkerSpec(
        name=str(payload.get("name", "")),
        version=int(payload.get("version", 1)),
        target=dict(target),
        readout={
            "regions": [str(item) for item in readout.get("regions", DEFAULT_READOUT["regions"])],
            "stats": [str(item) for item in readout.get("stats", DEFAULT_READOUT["stats"])],
        },
        provenance=dict(payload.get("provenance", {})),
        definition=dict(payload.get("definition", {})),
        semantic_identity=dict(payload.get("identity", {})),
    )
    validate_spec(spec, allowed_fields=allowed_fields)
    return spec


def validate_spec_set(
    spec_set: BiomarkerSpecSet,
    *,
    allowed_fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> None:
    from xmark.grammar.identity import validate_identity_collection

    if not spec_set.name.strip():
        raise SpecValidationError("BiomarkerSpecSet name must be non-empty.")
    names = [spec.name for spec in spec_set.specs]
    if len(names) != len(set(names)):
        raise SpecValidationError("BiomarkerSpec names must be unique within a set.")
    for spec in spec_set.specs:
        validate_spec(spec, allowed_fields=allowed_fields)
    identities = [spec.semantic_identity for spec in spec_set.specs if spec.semantic_identity]
    if identities and spec_set.version < 2:
        raise SpecValidationError("Semantic biomarker identities require BiomarkerSpecSet version >= 2.")
    if spec_set.version >= 2 and len(identities) != len(spec_set.specs):
        raise SpecValidationError("BiomarkerSpecSet version >= 2 requires identities on every spec.")
    validate_identity_collection(identities)


def spec_set_from_dict(
    payload: Mapping[str, Any],
    *,
    allowed_fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> BiomarkerSpecSet:
    raw_specs = payload.get("specs")
    if not isinstance(raw_specs, list) or not raw_specs:
        raise SpecValidationError("BiomarkerSpecSet specs must be a non-empty list.")
    specs = [spec_from_dict(item, allowed_fields=allowed_fields) for item in raw_specs]
    assert_outcome_free(payload)
    spec_set = BiomarkerSpecSet(
        name=str(payload.get("name", "unnamed")),
        version=int(payload.get("version", 1)),
        provenance=dict(payload.get("provenance", {})),
        specs=specs,
    )
    validate_spec_set(spec_set, allowed_fields=allowed_fields)
    return spec_set


def walk_expression(expr: Any) -> Iterator[Mapping[str, Any]]:
    if not isinstance(expr, Mapping):
        return
    yield expr
    for arg in _args(expr):
        yield from walk_expression(arg)
    if isinstance(expr.get("denom"), Mapping):
        yield from walk_expression(expr["denom"])


def validate_expression_vocabulary(
    expr: Any,
    *,
    phenotypes: Sequence[str] | None = None,
    phenotype_groups: Mapping[str, Sequence[str]] | None = None,
    markers: Sequence[str] | None = None,
    fields: Sequence[str] | Mapping[str, Any] | None = None,
) -> None:
    """Check every phenotype, group, marker and field name against the reference panel."""

    allowed_phenotypes = None if phenotypes is None else {str(item) for item in phenotypes}
    allowed_groups = None if phenotype_groups is None else {str(name) for name in phenotype_groups}
    allowed_markers = None if markers is None else {str(item) for item in markers}
    allowed_fields = VALID_FIELDS if fields is None else {str(item) for item in fields}
    for node in walk_expression(expr):
        op = str(node.get("op") or "")
        if op == "field":
            name = node.get("name")
            if not isinstance(name, str) or name not in allowed_fields:
                if not allowed_fields:
                    raise SpecValidationError(
                        f"field {name!r} is unavailable because no patch fields are registered in the catalog."
                    )
                raise SpecValidationError(f"field declares unknown field {name!r}; allowed={sorted(allowed_fields)}.")
            continue
        if op == "phenotype_label" and allowed_phenotypes is not None:
            order = node.get("phenotype_order")
            unknown = sorted({str(item) for item in order} - allowed_phenotypes) if isinstance(order, list) else []
            if unknown:
                raise SpecValidationError(
                    f"phenotype_label declares unknown phenotype(s): {unknown}; allowed={sorted(allowed_phenotypes)}."
                )
        if op != "select":
            continue
        raw = node.get("phenotype")
        if raw is not None and allowed_phenotypes is not None:
            unknown = sorted({str(item) for item in (raw if isinstance(raw, list) else [raw])} - allowed_phenotypes)
            if unknown:
                raise SpecValidationError(
                    f"select declares unknown phenotype(s): {unknown}; allowed={sorted(allowed_phenotypes)}."
                )
        if "group" in node:
            group = node["group"]
            if not isinstance(group, str) or not group.strip():
                raise SpecValidationError("select.group must be a non-empty phenotype-group name.")
            group = group.strip()
            if allowed_groups is not None and group not in allowed_groups:
                hint = (
                    " Use select.phenotype for an individual phenotype."
                    if allowed_phenotypes is not None and group in allowed_phenotypes
                    else ""
                )
                raise SpecValidationError(
                    f"select declares unknown phenotype group {group!r}; allowed={sorted(allowed_groups)}.{hint}"
                )
        rules = node.get("marker_pos")
        if rules is None:
            continue
        if not isinstance(rules, Mapping) or not rules:
            raise SpecValidationError("select.marker_pos must be a non-empty mapping.")
        for marker, rule in rules.items():
            if not isinstance(marker, str) or not marker.strip():
                raise SpecValidationError("select.marker_pos keys must be non-empty marker names.")
            if not isinstance(rule, str) or rule not in MARKER_THRESHOLD_RULES:
                raise SpecValidationError(
                    f"Unsupported marker threshold rule: {rule!r}; allowed={list(MARKER_THRESHOLD_RULES)}."
                )
        if allowed_markers is not None:
            unknown = sorted({str(item) for item in rules} - allowed_markers)
            if unknown:
                raise SpecValidationError(
                    f"select declares unknown marker(s): {unknown}; allowed={sorted(allowed_markers)}."
                )
