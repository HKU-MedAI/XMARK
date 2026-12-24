"""Patch-level interpreter of the biomarker grammar.

Each reference patch carries the cells assigned to it (position in micrometres,
phenotype, marker intensities) and the slide's marker-positivity thresholds. An
expression is evaluated on one patch at a time and yields one number per patch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from xmark.grammar.spec import (
    KNOWN_OPS,
    MARKER_THRESHOLD_OPERATORS,
    PRIMITIVE_TYPE_SIGNATURES,
    READOUT_REGIONS,
    READOUT_STATS,
    BiomarkerSpecSet,
    primitive_type_contract,
)


@dataclass(frozen=True)
class CellSelection:
    mask: np.ndarray


@dataclass(frozen=True)
class CellLabels:
    labels: np.ndarray
    order: tuple[str, ...]


@dataclass
class PatchContext:
    row: Mapping[str, Any]
    phenotypes: np.ndarray
    points_um: np.ndarray
    markers: list[Mapping[str, Any]]
    groups: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_row(cls, row: Mapping[str, Any], groups: Mapping[str, Sequence[str]] | None = None) -> "PatchContext":
        cells = row.get("cells", [])
        phenotypes = np.asarray([str(cell.get("phenotype", "Other")) for cell in cells], dtype=object)
        points = np.asarray([[float(c.get("x_um", 0.0)), float(c.get("y_um", 0.0))] for c in cells], dtype=float)
        if points.size == 0:
            points = np.empty((0, 2), dtype=float)
        return cls(
            row=row,
            phenotypes=phenotypes,
            points_um=points,
            markers=[dict(cell.get("markers", {})) for cell in cells],
            groups={str(k): tuple(map(str, v)) for k, v in dict(groups or {}).items()},
        )

    @property
    def area_um2(self) -> float:
        return max(float(self.row.get("patch_area_um2", 1.0)), 1e-12)


def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.empty((len(a), len(b)), dtype=float)
    return np.sqrt(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2))


def _directed_proximity(ctx: PatchContext, source: CellSelection, target: CellSelection, radius: float) -> float:
    """Fraction of source cells with a target cell within ``radius`` (a cell is not its own neighbour)."""

    source_idx = np.flatnonzero(source.mask)
    target_idx = np.flatnonzero(target.mask)
    if not len(source_idx) or not len(target_idx):
        return 0.0
    distances = _pairwise(ctx.points_um[source_idx], ctx.points_um[target_idx])
    distances[source_idx[:, None] == target_idx[None, :]] = np.inf
    return float(np.mean(np.min(distances, axis=1) <= radius))


def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if not len(counts):
        return 0.0
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p)))


def _component_sizes(points: np.ndarray, radius: float) -> list[int]:
    """Sizes of the connected components of the ``radius`` neighbourhood graph."""

    parent = list(range(len(points)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    distances = _pairwise(points, points)
    for left in range(len(points)):
        for right in range(left + 1, len(points)):
            if distances[left, right] <= radius:
                a, b = find(left), find(right)
                if a != b:
                    parent[b] = a
    sizes: dict[int, int] = {}
    for i in range(len(points)):
        sizes[find(i)] = sizes.get(find(i), 0) + 1
    return list(sizes.values())


def _selection(ctx: PatchContext, node: Mapping[str, Any]) -> CellSelection:
    mask = np.ones(len(ctx.phenotypes), dtype=bool)
    if "phenotype" in node:
        raw = node["phenotype"]
        mask &= np.isin(ctx.phenotypes, sorted({str(v) for v in (raw if isinstance(raw, list) else [raw])}))
    if "group" in node:
        group = str(node["group"]).strip()
        if group not in ctx.groups:
            raise ValueError(f"Unknown phenotype group: {group!r}")
        mask &= np.isin(ctx.phenotypes, list(ctx.groups[group]))
    marker_pos = node.get("marker_pos")
    if isinstance(marker_pos, Mapping):
        thresholds = dict(ctx.row.get("marker_thresholds", {}))
        for marker, rule in marker_pos.items():
            threshold = float(thresholds.get(str(marker), 0.0))
            values = np.asarray([float(item.get(str(marker), 0.0)) for item in ctx.markers])
            comparison = MARKER_THRESHOLD_OPERATORS.get(rule) if isinstance(rule, str) else None
            if comparison == "gt":
                mask &= values > threshold
            elif comparison == "ge":
                mask &= values >= threshold
            else:
                raise ValueError(f"Unsupported marker threshold rule: {rule!r}")
    return CellSelection(mask)


def _radius(expression: Mapping[str, Any]) -> float:
    return float(expression.get("radius_um", 50.0))


def evaluate_expression(ctx: PatchContext, expression: Any) -> float | CellSelection | CellLabels:
    if isinstance(expression, (int, float)) and not isinstance(expression, bool):
        return float(expression)
    op = str(expression["op"])
    args = [evaluate_expression(ctx, arg) for arg in expression.get("args", [])]
    if op == "select":
        return _selection(ctx, expression)
    if op == "phenotype_label":
        raw = expression.get("phenotype_order")
        order = tuple(map(str, raw)) if isinstance(raw, list) else tuple(sorted(set(ctx.phenotypes.tolist())))
        index = {name: i for i, name in enumerate(order)}
        return CellLabels(np.asarray([index.get(str(p), -1) for p in ctx.phenotypes], dtype=int), order)
    if op == "field":
        fields = ctx.row.get("fields", {})
        name = str(expression["name"])
        if name not in fields:
            raise ValueError(f"Unknown patch field: {name!r}.")
        return float(fields[name])
    if op == "scalar":
        return float(expression["value"])
    if op in {"add", "sub", "mul", "div"}:
        values = [float(v) for v in args]
        result = values[0]
        for value in values[1:]:
            if op == "add":
                result += value
            elif op == "sub":
                result -= value
            elif op == "mul":
                result *= value
            else:
                result = result / value if abs(value) > 1e-12 else 0.0
        return float(result)
    if op == "neg":
        return -float(args[0])
    if op == "log1p":
        return float(np.log1p(max(float(args[0]), -0.999999999)))
    if op == "zscore":  # standardised over the patches of a slide in materialize_patches
        return float(args[0])
    if op == "clip":
        return float(np.clip(float(args[0]), float(expression.get("min", -np.inf)), float(expression.get("max", np.inf))))
    if op in {"count", "density", "fraction"}:
        count = float(args[0].mask.sum())
        if op == "count":
            return count
        if op == "density":
            return count / ctx.area_um2
        denominator_expr = expression.get("denom")
        denominator = (
            float(evaluate_expression(ctx, denominator_expr).mask.sum())
            if isinstance(denominator_expr, Mapping)
            else float(len(ctx.phenotypes))
        )
        return float(count / denominator) if denominator > 0 else 0.0
    if op in {"proximity", "contact_ratio"}:
        return _directed_proximity(ctx, args[0], args[1], _radius(expression))
    if op in {"mixing", "co_neighborhood"}:
        forward = _directed_proximity(ctx, args[0], args[1], _radius(expression))
        backward = _directed_proximity(ctx, args[1], args[0], _radius(expression))
        return 0.5 * (forward + backward) if op == "mixing" else math.sqrt(forward * backward)
    if op == "barrier_score":  # co-proximity of source and blocker relative to target
        source, target, blocker = args
        access = _directed_proximity(ctx, source, target, _radius(expression))
        return float(access * _directed_proximity(ctx, blocker, target, _radius(expression)))
    if op == "motif_enrich":  # first near second, second near third
        first, second, third = args
        pair = _directed_proximity(ctx, first, second, _radius(expression))
        return float(pair * _directed_proximity(ctx, second, third, _radius(expression)))
    if op in {"component_count", "component_size"}:
        sizes = [s for s in _component_sizes(ctx.points_um[args[0].mask], _radius(expression)) if s >= int(expression.get("min_size", 1))]
        return float(len(sizes) if op == "component_count" else max(sizes, default=0))
    if op == "ripley_k":
        points = ctx.points_um[args[0].mask]
        if len(points) < 2:
            return 0.0
        distances = _pairwise(points, points)
        np.fill_diagonal(distances, np.inf)
        radii = [float(r) for r in expression.get("radii", [50.0])]
        n = len(points)
        return float(np.mean([ctx.area_um2 * float(np.sum(distances <= r)) / (n * (n - 1)) for r in radii]))
    if op in {"entropy", "diversity"}:
        labels = args[0].labels if args else np.unique(ctx.phenotypes, return_inverse=True)[1]
        counts = np.bincount(labels[labels >= 0]) if np.any(labels >= 0) else np.asarray([])
        index = str(expression.get("index", "shannon"))
        if index == "richness":
            return float(np.sum(counts > 0))
        if index == "simpson":
            p = counts / counts.sum() if counts.sum() else counts  # no labelled cell: 1.0
            return float(1.0 - np.sum(p**2))
        return _entropy(counts)
    if op == "transition":
        labels = args[0].labels
        if len(labels) < 2:
            return 0.0
        distances = _pairwise(ctx.points_um, ctx.points_um)
        np.fill_diagonal(distances, np.inf)
        nearest = np.argmin(distances, axis=1)
        size = max(int(labels.max(initial=-1)) + 1, 1)
        pairs = (labels * size + labels[nearest])[(labels >= 0) & (labels[nearest] >= 0)]
        return _entropy(np.bincount(pairs)) if len(pairs) else 0.0
    if op == "dispersion":
        labels = args[0].labels
        points = ctx.points_um[labels == int(expression.get("label", 0))]
        if len(points) < max(int(expression.get("min_count", 3)), 2):
            return 0.0
        distances = _pairwise(points, points)
        np.fill_diagonal(distances, np.inf)
        observed = float(np.mean(np.min(distances, axis=1)))
        expected = 0.5 / math.sqrt(len(points) / ctx.area_um2)  # mean nearest-neighbour distance under CSR
        return float(observed / expected) if expected > 0 else 0.0
    if op in {"interaction", "label_distance"}:
        labels = args[0].labels
        left = CellSelection(labels == int(expression.get("a", 0)))
        right = CellSelection(labels == int(expression.get("b", 1)))
        if op == "interaction":
            return _directed_proximity(ctx, left, right, _radius(expression))
        left_idx = np.flatnonzero(left.mask)
        right_idx = np.flatnonzero(right.mask)
        if not len(left_idx) or not len(right_idx):
            return 0.0
        distances = _pairwise(ctx.points_um[left_idx], ctx.points_um[right_idx])
        distances[left_idx[:, None] == right_idx[None, :]] = np.inf
        nearest = np.min(distances, axis=1)
        nearest = nearest[np.isfinite(nearest)]
        if not len(nearest):
            return 0.0
        return float(np.mean(nearest) if expression.get("summary") == "mean" else np.median(nearest))
    raise ValueError(f"Primitive {op!r} has no interpreter implementation.")


def materialize_patches(
    spec_set: BiomarkerSpecSet,
    rows: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Sequence[str]] | None = None,
) -> np.ndarray:
    """``(n_patches, n_specs)`` float32 values of every spec on the patches of one slide."""

    values = np.empty((len(rows), len(spec_set.specs)), dtype=np.float64)
    for i, row in enumerate(rows):
        ctx = PatchContext.from_row(row, groups)
        for j, spec in enumerate(spec_set.specs):
            values[i, j] = float(evaluate_expression(ctx, spec.target["expr"]))
    for j, spec in enumerate(spec_set.specs):
        if spec.target["expr"].get("op") == "zscore":
            column = values[:, j]
            scale = float(np.std(column))
            values[:, j] = (column - float(np.mean(column))) / scale if scale > 0 else 0.0
    return values.astype(np.float32)


def primitive_catalog(
    *,
    phenotypes: Sequence[str] | None = None,
    phenotype_groups: Mapping[str, Sequence[str]] | None = None,
    markers: Sequence[str] | None = None,
    allowed_ops: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The vocabulary and type contract shown to the agent by ``list_biomarker_primitives``."""

    operations = set(KNOWN_OPS) if allowed_ops is None else {str(op) for op in allowed_ops}
    unknown = sorted(operations - set(KNOWN_OPS))
    if unknown:
        raise ValueError(f"Unknown allowed_ops entries: {unknown}.")
    contract = primitive_type_contract()
    contract["operations"] = {op: dict(PRIMITIVE_TYPE_SIGNATURES[op]) for op in sorted(operations)}
    return {
        "schema_version": 2,
        "ops": sorted(operations),
        "expression_type_contract": contract,
        "phenotypes": sorted(str(item) for item in (phenotypes or [])),
        "phenotype_groups": {str(k): [str(v) for v in values] for k, values in dict(phenotype_groups or {}).items()},
        "markers_with_thresholds": sorted(str(item) for item in (markers or [])),
        "fields": {},
        "readout_regions": list(READOUT_REGIONS),
        "readout_stats": list(READOUT_STATS),
        "outcome_isolated": True,
    }
