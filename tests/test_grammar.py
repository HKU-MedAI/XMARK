import numpy as np
import pytest

from xmark.grammar import SpecValidationError, materialize_patches, spec_set_from_dict, with_identities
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
