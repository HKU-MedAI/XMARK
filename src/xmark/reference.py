"""Paired reference cohort: cell tables on the H&E patch grid, and the H&E design matrix.

For every reference section, the mIF cell table is mapped into H&E micrometres with the
section's affine registration, and each cell is assigned to every H&E patch whose
rectangle contains it (patches may overlap). These per-patch cell lists are the input of
the biomarker interpreter; the H&E patch features of the same patches are the design
matrix of the ridge readouts.

Per-patch nuisance controls (cell density, tumour and stromal fraction, cell count, log
patch area) are kept beside the design; the fidelity gate requires a readout not to be a
proxy of them.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import multiprocessing
import os
from pathlib import Path
import pickle
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from xmark.config import RunConfig
from xmark.grammar.primitives import materialize_patches
from xmark.grammar.spec import BiomarkerSpecSet, spec_set_from_dict
from xmark.util import ConfigurationError, read_json, save_array, write_json

CONTROL_COLUMNS = ("density_all_cells", "tumor_fraction", "stromal_fraction", "patch_cell_count", "log_patch_area")


@dataclass(frozen=True)
class ReferenceSlide:
    slide_id: str
    case_id: str
    feature_path: Path
    cell_path: Path
    summary_path: Path
    alignment_path: Path


def reference_slides(config: RunConfig) -> list[ReferenceSlide]:
    """Reference sections in manifest order (the row order of the design matrix)."""

    manifest = read_json(config.file("source", "feature_manifest"), label="reference feature manifest")
    mapping = pd.read_csv(config.file("source", "case_slide_mapping"))
    case_by_slide = {str(r.slide_id): str(r.case_id) for r in mapping[["case_id", "slide_id"]].dropna().itertuples()}
    features = config.file("source", "feature_dir")
    cells = config.file("source", "cell_table_dir")
    alignment = config.file("source", "alignment_dir")
    slides = []
    for raw in manifest["slides"]:
        slide_id = str(raw["slide_id"])
        slides.append(
            ReferenceSlide(
                slide_id=slide_id,
                case_id=case_by_slide[slide_id],
                feature_path=features / str(raw["source_filename"]),
                cell_path=cells / f"{slide_id}.cells.csv",
                summary_path=cells / f"{slide_id}.summary.json",
                alignment_path=alignment / f"{slide_id}.json",
            )
        )
    missing = [str(p) for s in slides for p in (s.feature_path, s.cell_path, s.summary_path, s.alignment_path) if not p.is_file()]
    if missing:
        raise ConfigurationError(f"Missing reference files: {missing[:5]}")
    expected = int(config.section("source").get("expected_slides", 0))
    if expected and len(slides) != expected:
        raise ConfigurationError(f"Expected {expected} reference slides, found {len(slides)}.")
    return slides


def containing_patch_pairs(
    points_um: np.ndarray, patch_coords_px: np.ndarray, *, patch_size_px: int, mpp: float
) -> tuple[np.ndarray, np.ndarray]:
    """(cell, patch) index pairs for every patch rectangle containing a cell (half-open)."""

    if not len(points_um) or not len(patch_coords_px):
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    half = float(patch_size_px) * float(mpp) / 2.0
    centers = (np.asarray(patch_coords_px, dtype=float)[:, :2] + float(patch_size_px) / 2.0) * float(mpp)
    candidates = cKDTree(centers).query_ball_point(points_um, r=math.sqrt(2.0) * half + 1.0e-9, return_sorted=True)
    counts = np.fromiter((len(c) for c in candidates), dtype=np.int64, count=len(candidates))
    if not counts.any():
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    cell_index = np.repeat(np.arange(len(points_um), dtype=np.int64), counts)
    patch_index = np.concatenate(candidates).astype(np.int64, copy=False)
    offsets = points_um[cell_index] - centers[patch_index]
    inside = np.all((offsets >= -half) & (offsets < half), axis=1)
    return cell_index[inside], patch_index[inside]


def build_context(slide: ReferenceSlide) -> dict[str, Any]:
    """Per-patch cell lists and nuisance controls of one reference section."""

    with h5py.File(slide.feature_path, "r") as handle:
        coords = np.asarray(handle["coords"], dtype=np.int64)[:, :2]
        patch_size = int(handle["coords"].attrs.get("patch_size_level0") or handle["coords"].attrs.get("patch_size", 0))
    summary = read_json(slide.summary_path)
    alignment = read_json(slide.alignment_path)
    mpp = float(alignment.get("he_mpp") or summary.get("pixel_size_um") or 0.0)
    if patch_size <= 0 or mpp <= 0:
        raise ConfigurationError(f"{slide.slide_id}: patch size and H&E pixel size are required.")
    transform = np.asarray(alignment["mif_to_he_um"], dtype=float)  # 2 x 3 affine, micrometres
    cells = pd.read_csv(slide.cell_path)
    raw_points = cells[["x", "y"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(raw_points).all(axis=1)
    cells = cells.loc[finite].reset_index(drop=True)
    points = np.column_stack([raw_points[finite], np.ones(int(finite.sum()))]) @ transform.T
    cell_index, patch_index = containing_patch_pairs(points, coords, patch_size_px=patch_size, mpp=mpp)

    marker_columns = [c for c in cells.columns if c not in {"cell_id", "slide_id", "case_id", "x", "y", "phenotype"}]
    numeric = {c: pd.to_numeric(cells[c], errors="coerce").to_numpy(dtype=float) for c in marker_columns}
    phenotypes = cells["phenotype"].astype(str).to_numpy() if "phenotype" in cells else np.full(len(cells), "Other")
    payloads = [
        {
            "x_um": float(points[i, 0]),
            "y_um": float(points[i, 1]),
            "phenotype": str(phenotypes[i]),
            "markers": {str(c): float(v[i]) for c, v in numeric.items() if np.isfinite(v[i])},
        }
        for i in range(len(cells))
    ]
    patch_cells: list[list[dict[str, Any]]] = [[] for _ in range(len(coords))]
    for c, p in zip(cell_index, patch_index, strict=True):
        patch_cells[int(p)].append(payloads[int(c)])
    thresholds = {
        str(k): float(v) for k, v in dict(summary.get("marker_thresholds") or {}).items() if np.isfinite(float(v))
    }
    area = (float(patch_size) * mpp) ** 2
    rows, controls = [], np.empty((len(coords), len(CONTROL_COLUMNS)), dtype=np.float32)
    for i, (coord, assigned) in enumerate(zip(coords, patch_cells, strict=True)):
        count = float(len(assigned))
        fields = {
            "patch_cell_count": count,
            "log_patch_area": float(np.log1p(area)),
            "density_all_cells": count / max(area, 1.0e-12),
            "tumor_fraction": sum(c["phenotype"] == "Tumor" for c in assigned) / count if count else 0.0,
            "stromal_fraction": sum(c["phenotype"] == "Fibroblast" for c in assigned) / count if count else 0.0,
        }
        controls[i] = [fields[name] for name in CONTROL_COLUMNS]
        center = (coord.astype(float) + float(patch_size) / 2.0) * mpp
        rows.append(
            {
                "patch_index": i,
                "x_um": float(center[0]),
                "y_um": float(center[1]),
                "patch_area_um2": area,
                "marker_thresholds": thresholds,
                "cells": assigned,
                "fields": fields,
            }
        )
    return {"slide_id": slide.slide_id, "case_id": slide.case_id, "coords": coords, "controls": controls, "rows": rows}


def _context_path(config: RunConfig, slide_id: str) -> Path:
    return config.shared / "reference_contexts" / f"{slide_id}.pkl"


def load_context(config: RunConfig, slide_id: str) -> dict[str, Any]:
    with _context_path(config, slide_id).open("rb") as handle:
        return pickle.load(handle)  # written by prepare_reference in this run


def prepare_reference(config: RunConfig) -> dict[str, Any]:
    """Cell contexts of every reference section, then the shared H&E design."""

    slides = reference_slides(config)
    for slide in slides:
        path = _context_path(config, slide.slide_id)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.tmp")
            with temporary.open("wb") as handle:
                pickle.dump(build_context(slide), handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)
    return prepare_design(config, slides)


def prepare_design(config: RunConfig, slides: Sequence[ReferenceSlide]) -> dict[str, Any]:
    root = config.shared / "source_design"
    if (root / "MANIFEST.json").is_file():
        return load_design(config)
    features, controls, case_ids, offsets, cursor = [], [], [], [], 0
    for slide in slides:
        with h5py.File(slide.feature_path, "r") as handle:
            slide_features = np.asarray(handle["features"], dtype=np.float32)
            slide_coords = np.asarray(handle["coords"], dtype=np.int64)[:, :2]
        context = load_context(config, slide.slide_id)
        if not np.array_equal(slide_coords, context["coords"]):
            raise ConfigurationError(f"{slide.slide_id}: feature grid differs from the cell context.")
        features.append(slide_features)
        controls.append(context["controls"])
        case_ids.append(np.full(len(slide_features), slide.case_id))
        offsets.append({"slide_id": slide.slide_id, "case_id": slide.case_id, "start": cursor, "stop": cursor + len(slide_features)})
        cursor += len(slide_features)
    source = config.section("source")
    design = np.concatenate(features)
    if design.shape != (int(source["expected_patches"]), int(source["feature_dim"])):
        raise ConfigurationError(f"Reference design has shape {design.shape}.")
    save_array(root / "features.npy", design)
    save_array(root / "controls.npy", np.concatenate(controls))
    save_array(root / "case_ids.npy", np.concatenate(case_ids))
    write_json(root / "MANIFEST.json", {"status": "pass", "n_patches": cursor, "control_columns": list(CONTROL_COLUMNS), "slides": offsets})
    return load_design(config)


def load_design(config: RunConfig) -> dict[str, Any]:
    root = config.shared / "source_design"
    manifest = read_json(root / "MANIFEST.json", label="reference design manifest")
    return {
        **manifest,
        "features": np.load(root / "features.npy", mmap_mode="r"),
        "controls": np.load(root / "controls.npy", mmap_mode="r"),
        "case_ids": np.load(root / "case_ids.npy", mmap_mode="r"),
    }


# ---------------------------------------------------------- biomarker targets

_WORKER: dict[str, Any] = {}


def _init_worker(spec_payload: Mapping[str, Any], groups: Mapping[str, Sequence[str]], config_path: str) -> None:
    from threadpoolctl import threadpool_limits

    _WORKER.update(spec_set=spec_set_from_dict(spec_payload), groups=dict(groups), config=RunConfig.load(config_path))
    _WORKER["limits"] = threadpool_limits(limits=1)


def _materialize_slide(slide_id: str) -> tuple[str, np.ndarray]:
    context = load_context(_WORKER["config"], slide_id)
    return slide_id, materialize_patches(_WORKER["spec_set"], context["rows"], _WORKER["groups"])


def materialize_targets(config: RunConfig, design: Mapping[str, Any], spec_set: BiomarkerSpecSet) -> np.ndarray:
    """``(n_reference_patches, n_specs)`` biomarker values, slides in design order."""

    values = np.empty((int(design["n_patches"]), len(spec_set.specs)), dtype=np.float32)
    span = {s["slide_id"]: (int(s["start"]), int(s["stop"])) for s in design["slides"]}
    largest_first = sorted(span, key=lambda s: _context_path(config, s).stat().st_size, reverse=True)
    workers = min(config.execution("source_target_workers", 8), len(span))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(spec_set.to_dict(), config.phenotype_groups, str(config.path)),
    ) as pool:
        for slide_id, local in pool.map(_materialize_slide, largest_first):
            start, stop = span[slide_id]
            if local.shape != (stop - start, len(spec_set.specs)):
                raise ConfigurationError(f"{slide_id}: target block has shape {local.shape}.")
            values[start:stop] = local
    return values
