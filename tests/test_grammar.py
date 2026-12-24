import numpy as np
import pytest

from xmark.grammar import (
    SpecValidationError,
    materialize_patches,
    spec_set_from_dict,
    validate_expression_vocabulary,
    with_identities,
)
from xmark.grammar.primitives import PatchContext, evaluate_expression

GROUPS = {"immune": ["CD8_T", "B_cell"]}


def _spec(expr, regions=("whole_slide",), stats=("mean",)):
    return {"name": "patch_r000_x", "target": {"expr": expr}, "readout": {"regions": list(regions), "stats": list(stats)}}


def _row(cells):
    return {"patch_index": 0, "x_um": 0.0, "y_um": 0.0, "patch_area_um2": 10000.0,
            "marker_thresholds": {"CD8": 1.0}, "cells": cells, "fields": {}}


def test_invalid_specs_are_rejected():
    with pytest.raises(SpecValidationError):
        spec_set_from_dict({"name": "s", "specs": [_spec({"op": "no_such_op", "args": []})]})
    with pytest.raises(SpecValidationError):  # a statistic the readout grammar does not define
        spec_set_from_dict({"name": "s", "specs": [_spec({"op": "count", "args": [{"op": "select", "phenotype": "CD8_T"}]}, stats=("median",))]})
    with pytest.raises(SpecValidationError):  # a slide-level threshold on a whole-slide readout is degenerate
        spec_set_from_dict({"name": "s", "specs": [_spec({"op": "count", "args": [{"op": "select", "phenotype": "CD8_T"}]}, stats=("mean", "high_fraction_q75"))]})
    with pytest.raises(SpecValidationError):  # label-indexed ops need explicit phenotype_order
        spec_set_from_dict({"name": "s", "specs": [_spec({"op": "interaction", "args": [{"op": "phenotype_label"}], "a": 0, "b": 1})]})
    spec_set_from_dict({"name": "s", "specs": [_spec({"op": "interaction", "args": [{"op": "phenotype_label", "phenotype_order": ["CD8_T", "Tumor"]}], "a": 0, "b": 1})]})
    with pytest.raises(ValueError):  # field must not fall back to arbitrary patch-row keys
        evaluate_expression(PatchContext.from_row(_row([]), GROUPS), {"op": "field", "name": "cells"})


def test_semantic_identity_ignores_naming():
    a = with_identities(spec_set_from_dict({"name": "a", "specs": [_spec({"op": "count", "args": [{"op": "select", "phenotype": "CD8_T"}]})]}))
    b = dict(_spec({"op": "count", "args": [{"op": "select", "phenotype": "CD8_T"}]}), name="patch_r003_other")
    b = with_identities(spec_set_from_dict({"name": "b", "specs": [b]}))
    assert a.specs[0].semantic_biomarker_id == b.specs[0].semantic_biomarker_id


def test_fraction_and_proximity_values():
    cells = [{"x_um": 0.0, "y_um": 0.0, "phenotype": "CD8_T", "markers": {"CD8": 2.0}}, {"x_um": 5.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {"CD8": 0.0}},
             {"x_um": 100.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {"CD8": 0.0}}, {"x_um": 0.0, "y_um": 50.0, "phenotype": "B_cell", "markers": {"CD8": 0.0}}]
    context = PatchContext.from_row(_row(cells), GROUPS)
    fraction = {"op": "fraction", "args": [{"op": "select", "group": "immune"}]}
    assert evaluate_expression(context, fraction) == pytest.approx(0.5)
    near = {"op": "proximity", "radius_um": 10, "args": [{"op": "select", "phenotype": "CD8_T"}, {"op": "select", "phenotype": "Tumor"}]}
    assert evaluate_expression(context, near) == pytest.approx(1.0)


def test_cell_is_not_its_own_neighbour():
    cells = [{"x_um": 0.0, "y_um": 0.0, "phenotype": "CD8_T", "markers": {"CD8": 2.0}}, {"x_um": 500.0, "y_um": 0.0, "phenotype": "CD8_T", "markers": {"CD8": 2.0}}]
    context = PatchContext.from_row(_row(cells), GROUPS)
    same = {"op": "proximity", "radius_um": 10, "args": [{"op": "select", "phenotype": "CD8_T"}, {"op": "select", "group": "immune"}]}
    assert evaluate_expression(context, same) == pytest.approx(0.0)


def test_zscore_standardises_within_slide():
    count = {"op": "count", "args": [{"op": "select", "phenotype": "CD8_T"}]}
    spec_set = spec_set_from_dict({"name": "s", "specs": [_spec({"op": "zscore", "args": [count]})]})
    rows = [_row([{"x_um": 1.0, "y_um": 1.0, "phenotype": "CD8_T", "markers": {"CD8": 2.0}}] * n) for n in (1, 2, 3, 6)]
    values = materialize_patches(spec_set, rows, GROUPS)
    assert values.shape == (4, 1) and values.dtype == np.float32
    assert values.mean() == pytest.approx(0.0, abs=1e-6) and values.std() == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(SpecValidationError):
        spec_set_from_dict({"name": "s", "specs": [_spec({"op": "log1p", "args": [{"op": "zscore", "args": [count]}]})]})


def test_simpson_diversity_values():
    empty = PatchContext.from_row(_row([]), GROUPS)
    div = {"op": "diversity", "index": "simpson", "args": [{"op": "phenotype_label"}]}
    ent = {"op": "entropy", "index": "simpson", "args": []}
    assert evaluate_expression(empty, div) == pytest.approx(1.0)  # no labelled cell
    assert evaluate_expression(empty, ent) == pytest.approx(1.0)

    unmatched = PatchContext.from_row(_row([{"x_um": 0.0, "y_um": 0.0, "phenotype": "Other", "markers": {}}]), GROUPS)
    ordered = {"op": "diversity", "index": "simpson", "args": [{"op": "phenotype_label", "phenotype_order": ["CD8_T"]}]}
    assert evaluate_expression(unmatched, ordered) == pytest.approx(1.0)

    mixed = PatchContext.from_row(_row([
        {"x_um": 0.0, "y_um": 0.0, "phenotype": "CD8_T", "markers": {}},
        {"x_um": 10.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
    ]), GROUPS)
    assert evaluate_expression(mixed, div) == pytest.approx(0.5)


def test_label_distance_masks_self_pairs():
    expr_med = {"op": "label_distance", "a": 0, "b": 0, "args": [{"op": "phenotype_label", "phenotype_order": ["Tumor"]}]}
    expr_mean = {**expr_med, "summary": "mean"}

    one = PatchContext.from_row(_row([{"x_um": 0.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}}]), GROUPS)
    assert evaluate_expression(one, expr_med) == pytest.approx(0.0)
    assert evaluate_expression(one, expr_mean) == pytest.approx(0.0)

    two = PatchContext.from_row(_row([
        {"x_um": 0.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
        {"x_um": 10.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
    ]), GROUPS)
    assert evaluate_expression(two, expr_med) == pytest.approx(10.0)
    assert evaluate_expression(two, expr_mean) == pytest.approx(10.0)

    three = PatchContext.from_row(_row([
        {"x_um": 0.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
        {"x_um": 4.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
        {"x_um": 14.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
    ]), GROUPS)
    assert evaluate_expression(three, expr_med) == pytest.approx(4.0)
    assert evaluate_expression(three, expr_mean) == pytest.approx(6.0)


def test_dispersion_enforces_min_count_and_avoids_inf():
    labels = {"op": "phenotype_label", "phenotype_order": ["Tumor"]}
    for bad_min in (0, 1, -1):
        with pytest.raises(SpecValidationError):
            spec_set_from_dict({"name": "s", "specs": [_spec({"op": "dispersion", "label": 0, "min_count": bad_min, "args": [labels]})]})
    spec_set_from_dict({"name": "s", "specs": [_spec({"op": "dispersion", "label": 0, "min_count": 2, "args": [labels]})]})

    one = PatchContext.from_row(_row([{"x_um": 0.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}}]), GROUPS)
    empty = PatchContext.from_row(_row([]), GROUPS)
    assert evaluate_expression(one, {"op": "dispersion", "label": 0, "min_count": 1, "args": [labels]}) == pytest.approx(0.0)
    assert evaluate_expression(empty, {"op": "dispersion", "label": 0, "min_count": 0, "args": [labels]}) == pytest.approx(0.0)

    two = PatchContext.from_row(_row([
        {"x_um": 0.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
        {"x_um": 10.0, "y_um": 0.0, "phenotype": "Tumor", "markers": {}},
    ]), GROUPS)
    value = evaluate_expression(two, {"op": "dispersion", "label": 0, "min_count": 2, "args": [labels]})
    assert np.isfinite(value) and value > 0.0


def test_spec_rejects_unknown_keys_invalid_fields_and_nonfinite_numbers():
    sel = {"op": "select", "phenotype": "CD8_T"}
    cnt = {"op": "count", "args": [sel]}

    bad_exprs = [
        {"op": "proximity", "radius": 30, "args": [sel, sel]},
        {"op": "ripley_k", "radius_um": 30, "args": [sel]},
        {"op": "count", "args": [{"op": "select", "groups": "immune"}]},
        {"op": "count", "unexpected": 1, "args": [sel]},
        {"op": "field", "name": "tumor_fraction"},
        {"op": "scalar", "value": float("nan")},
        {"op": "scalar", "value": float("inf")},
        {"op": "proximity", "radius_um": float("inf"), "args": [sel, sel]},
        {"op": "proximity", "radius_um": float("nan"), "args": [sel, sel]},
        {"op": "ripley_k", "radii": [30.0, float("inf")], "args": [sel]},
        {"op": "ripley_k", "radii": [float("nan")], "args": [sel]},
        {"op": "clip", "min": float("nan"), "args": [cnt]},
        {"op": "clip", "max": float("inf"), "args": [cnt]},
        {"op": "clip", "min": 5.0, "max": 1.0, "args": [cnt]},
        {"op": "add", "args": [cnt, float("nan")]},
    ]
    for expr in bad_exprs:
        with pytest.raises(SpecValidationError):
            spec_set_from_dict({"name": "s", "specs": [_spec(expr)]})

    with pytest.raises(SpecValidationError):
        validate_expression_vocabulary({"op": "field", "name": "tumor_fraction"})
    spec_set_from_dict({"name": "s", "specs": [_spec({"op": "field", "name": "custom_f"})]}, allowed_fields=["custom_f"])
