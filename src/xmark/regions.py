"""Tissue regions of target slides and the patch-level target cache.

A frozen linear patch classifier (on encoder features aligned to each target patch) labels
every target patch tumour, stroma, immune or other. Regions follow from the labels and patch
geometry (level-0 pixel distances):

- tumour-stroma interface: tumour patches within ``band`` of a stroma patch, and stroma
  patches within ``band`` of a tumour patch;
- tumour core: tumour patches farther than ``core_margin`` from any stroma patch;
- infiltrating edge: immune patches within ``band`` of the interface;
- whole slide: every patch.

Fallbacks keep a region defined on slides where its rule selects nothing: tumour core
becomes the tumour patches outside the interface, then all tumour patches; the
infiltrating edge becomes the immune patches within ``band`` of tumour, then the
interface itself. A region with no patch on a slide is missing for that slide.

The cache stores, per target patch, the H&E features standardised with the reference
design's mean and scale (so that a readout is ``features @ W + b``) and a bit code of the
regions the patch belongs to.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from xmark.config import RunConfig
from xmark.util import ConfigurationError, read_json, save_array, write_json

REGION_BITS = {"whole_slide": 1, "tumor_core": 2, "tumor_stroma_interface": 4, "infiltrating_edge": 8}
REGION_ORDER = tuple(REGION_BITS)
CLASSIFIER_LABELS = ("tumor", "stroma", "immune", "other")
REFERENCE_PATCH_LEVEL0 = 1024.0


class LinearRegionClassifier:
    """Linear head of the patch tissue classifier, read from its PyTorch checkpoint."""

    def __init__(self, checkpoint: Path):
        import torch

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = payload["state_dict"]
        if int(payload.get("hidden_dim", 0)) != 0:
            raise ConfigurationError("The region classifier must be a linear head.")
        self.labels = tuple(str(label) for label in payload["region_labels"])
        if self.labels != CLASSIFIER_LABELS:
            raise ConfigurationError(f"Region classifier labels {self.labels} != {CLASSIFIER_LABELS}.")
        std = state["std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.mean = state["mean"].detach().cpu().numpy().reshape(-1).astype(np.float32)
        self.std = np.where(std < 1.0e-6, 1.0, std).astype(np.float32)
        self.weight = state["classifier.weight"].detach().cpu().numpy().astype(np.float32)
        self.bias = state["classifier.bias"].detach().cpu().numpy().astype(np.float32)

    def predict(self, features: np.ndarray) -> np.ndarray:
        logits = ((np.asarray(features, dtype=np.float32) - self.mean) / self.std) @ self.weight.T + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return np.asarray(self.labels, dtype=str)[np.argmax(probabilities, axis=1)]


def _nearest_distance(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(len(points), np.inf)
    distances, _ = cKDTree(points[mask]).query(points, k=1)
    return np.asarray(distances, dtype=float)


def region_masks(coords: np.ndarray, labels: np.ndarray, *, band_px: float, core_margin_px: float) -> dict[str, np.ndarray]:
    """Boolean patch masks of the four readout regions of one slide."""

    points = np.asarray(coords, dtype=np.int64)[:, :2].astype(float)
    labels = np.asarray(labels, dtype=str)
    tumor, stroma, immune = labels == "tumor", labels == "stroma", labels == "immune"
    band = max(float(band_px), 1.0)
    core_margin = max(float(core_margin_px), band)
    to_tumor, to_stroma = _nearest_distance(points, tumor), _nearest_distance(points, stroma)
    tumor_side = tumor & (to_stroma <= band)
    interface = tumor_side | (stroma & (to_tumor <= band))
    core = tumor & (to_stroma > core_margin)
    if not core.any() and tumor.any():
        core = tumor & ~tumor_side
    if not core.any() and tumor.any():
        core = tumor.copy()
    edge = immune & (_nearest_distance(points, interface) <= band)
    if not edge.any() and immune.any() and tumor.any():
        edge = immune & (to_tumor <= band)
    if not edge.any() and interface.any():
        edge = interface.copy()
    return {"whole_slide": np.ones(len(labels), dtype=bool), "tumor_core": core,
            "tumor_stroma_interface": interface, "infiltrating_edge": edge}


def _read_h5(path: Path, *keys: str) -> list[np.ndarray]:
    with h5py.File(path, "r") as handle:
        return [np.asarray(handle[key]) for key in keys]


def _read_patch_size_level0(path: Path) -> float | None:
    with h5py.File(path, "r") as handle:
        if "coords" in handle and "patch_size_level0" in handle["coords"].attrs:
            raw = handle["coords"].attrs["patch_size_level0"]
            if isinstance(raw, np.ndarray):
                raw = raw.reshape(-1)[0]
            value = float(raw)
            if np.isfinite(value) and value > 0:
                return value
    return None


def prepare_target_cache(config: RunConfig, mapping: pd.DataFrame, mean: np.ndarray, scale: np.ndarray) -> dict[str, Any]:
    """Standardised patch features and region codes of every target slide (mapping order)."""

    root = config.shared / "target_region_cache"
    if (root / "MANIFEST.json").is_file():
        return load_target_cache(config)
    regions = config.section("regions")
    ref_patch = float(regions.get("reference_patch_level0", REFERENCE_PATCH_LEVEL0))
    classifier = LinearRegionClassifier(config.file("regions", "classifier_checkpoint"))
    features_dir = config.file("target", "feature_dir")
    classifier_dir = config.file("target", "classifier_feature_dir")
    mean, scale = np.asarray(mean, dtype=np.float64), np.asarray(scale, dtype=np.float64)
    blocks, codes, offsets, slides = [], [], [0], []
    for row in mapping.itertuples(index=False):
        feature_path = features_dir / f"{row.slide_id}.h5"
        features, coords = _read_h5(feature_path, "features", "coords")
        patch_size_level0 = _read_patch_size_level0(feature_path)
        spacing_scale = (patch_size_level0 / ref_patch) if (patch_size_level0 and ref_patch > 0) else 1.0
        crop_features, crop_source = _read_h5(classifier_dir / f"{row.slide_id}.h5", "features", "source_coords")
        coords = coords.astype(np.int64)[:, :2]
        if not np.array_equal(coords, crop_source.astype(np.int64)[:, :2]):
            raise ConfigurationError(f"{row.slide_id}: classifier crops are not on the feature grid.")
        masks = region_masks(
            coords, classifier.predict(crop_features),
            band_px=float(regions["band_distance_px"]) * spacing_scale,
            core_margin_px=float(regions["core_margin_distance_px"]) * spacing_scale,
        )
        standardized = (np.asarray(features, dtype=np.float64) - mean) / scale
        blocks.append(np.where(np.isfinite(standardized), standardized, 0.0).astype(np.float32))
        code = np.zeros(len(features), dtype=np.uint8)
        for region, bit in REGION_BITS.items():
            code[masks[region]] |= bit
        codes.append(code)
        offsets.append(offsets[-1] + len(features))
        slides.append({"case_id": row.case_id, "slide_id": row.slide_id, "n_patches": len(features),
                       "region_patches": {r: int(m.sum()) for r, m in masks.items()}})
    save_array(root / "patch_features.npy", np.concatenate(blocks))
    save_array(root / "patch_region_codes.npy", np.concatenate(codes))
    save_array(root / "patch_slide_offsets.npy", np.asarray(offsets, dtype=np.int64))
    write_json(root / "MANIFEST.json", {"status": "pass", "region_order": list(REGION_ORDER), "n_slides": len(slides),
                                        "n_patches": offsets[-1], "slides": slides})
    return load_target_cache(config)


def load_target_cache(config: RunConfig) -> dict[str, Any]:
    root = config.shared / "target_region_cache"
    manifest = read_json(root / "MANIFEST.json", label="target cache manifest")
    if manifest.get("status") != "pass":
        raise ConfigurationError("Target cache is incomplete; rerun the prepare stage.")
    return {
        "patch_features": np.load(root / "patch_features.npy", mmap_mode="r"),
        "patch_region_codes": np.load(root / "patch_region_codes.npy", mmap_mode="r"),
        "patch_slide_offsets": np.load(root / "patch_slide_offsets.npy"),
    }

