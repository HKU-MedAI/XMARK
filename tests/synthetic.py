"""A small synthetic cohort pair for end-to-end tests (CPU, seconds).

Reference: two sections whose patches hold simulated cells; a latent patch state drives
both the cell composition and the H&E features, so biomarkers are recoverable from H&E.
Target: one slide per case on a 6 x 6 patch grid; survival depends on the latent state.
A stub agent script writes valid rounds, so the codex path runs without a language model.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

PHENOTYPES = ["Tumor", "CD8_T", "B_cell", "Macrophage", "Fibroblast", "Other"]
MARKERS = ["CD8", "PANCK", "KI67"]
GROUPS = {"immune": ["CD8_T", "B_cell", "Macrophage"]}
DIM, PATCH_PX, MPP, GRID = 8, 100, 0.5, 6
ROUNDS, PER_ROUND = 2, 3

STUB_AGENT = r'''
import json, os, pathlib, sys
artifacts = pathlib.Path(os.environ["XMARK_ARTIFACT_ROOT"])
design = json.loads(pathlib.Path(os.environ["XMARK_AGENT_DESIGN_INPUT"]).read_text())
r = design["round"]["round_index"]
library = [
    ("cd8_fraction", {"op": "fraction", "args": [{"op": "select", "phenotype": "CD8_T"}]}, ["whole_slide"], ["mean", "q75"]),
    ("immune_density", {"op": "density", "args": [{"op": "select", "group": "immune"}]}, ["tumor_core"], ["mean"]),
    ("cd8_tumor_proximity", {"op": "proximity", "radius_um": 15, "args": [{"op": "select", "phenotype": "CD8_T"}, {"op": "select", "phenotype": "Tumor"}]}, ["tumor_stroma_interface"], ["mean", "std"]),
    ("bcell_fraction", {"op": "fraction", "args": [{"op": "select", "phenotype": "B_cell"}]}, ["whole_slide", "infiltrating_edge"], ["mean"]),
    ("ki67_tumor", {"op": "fraction", "args": [{"op": "select", "phenotype": "Tumor", "marker_pos": {"KI67": ">thr"}}], "denom": {"op": "select", "phenotype": "Tumor"}}, ["tumor_core"], ["mean"]),
    ("macrophage_count", {"op": "count", "args": [{"op": "select", "phenotype": "Macrophage"}]}, ["whole_slide"], ["mean", "top10_mean"]),
]
chosen = library[3 * r: 3 * r + 3]
specs = [{"name": f"patch_r{r:03d}_{n}", "target": {"expr": e}, "readout": {"regions": g, "stats": s},
          "definition": {"hypothesis": f"{n} hypothesis", "axis_tags": [n.split("_")[0]]}} for n, e, g, s in chosen]
(artifacts / "BIOMARKER_SPECS").mkdir(parents=True, exist_ok=True)
(artifacts / "BIOMARKER_SPECS" / f"round_{r:03d}_candidates.json").write_text(json.dumps({"name": f"round_{r:03d}", "specs": specs}))
prior = [row["name"] for row in design["feedback"]["candidate_results"]]
fields = ["hypothesis", "task_link", "panel_link", "feedback_response", "nearest_bank_concept", "differentiation",
          "expected_bank_increment", "falsification", "region_rationale"]
(artifacts / "ROUND_REASONING.json").write_text(json.dumps({
    "schema_version": 1, "round_index": r,
    "feedback_used": [f"{prior[0]}: seen" if prior else "no prior feedback exists"],
    "strategy_update": "first round" if not prior else "moved to new cell populations",
    "candidate_decisions": [{"spec_name": s["name"], **{f: "x" for f in fields}} for s in specs]}))
'''


def _write_h5(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, value in arrays.items():
            handle.create_dataset(key, data=value)
        if "coords" in arrays:
            handle["coords"].attrs["patch_size"] = PATCH_PX


def _grid() -> np.ndarray:
    return np.asarray([[x * PATCH_PX, y * PATCH_PX] for y in range(GRID) for x in range(GRID)], dtype=np.int64)


def _features(state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mixing = np.random.default_rng(7).normal(size=(state.shape[1], DIM))
    return (state @ mixing + 0.3 * rng.normal(size=(len(state), DIM))).astype(np.float32)


def build(root: Path, n_cases: int = 48) -> Path:
    rng = np.random.default_rng(0)
    data = root / "data"
    # reference sections
    manifest, mapping = [], []
    for s in range(2):
        slide = f"REF{s}"
        coords = _grid()
        state = rng.normal(size=(len(coords), 2))
        _write_h5(data / "ref" / "features" / f"{slide}.h5", features=_features(state, rng), coords=coords)
        cells = []
        for (x0, y0), z in zip(coords, state):
            weights = np.exp(np.asarray([z[0], z[1], -z[0], 0.5 * z[1], -z[1], 0.0]))
            for _ in range(int(rng.integers(10, 40))):
                cells.append({"x": (x0 + rng.uniform(0, PATCH_PX)) * MPP, "y": (y0 + rng.uniform(0, PATCH_PX)) * MPP,
                              "phenotype": rng.choice(PHENOTYPES, p=weights / weights.sum()),
                              **{m: rng.uniform(0, 2) + 0.5 * z[0] for m in MARKERS}})
        (data / "ref" / "cells").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cells).to_csv(data / "ref" / "cells" / f"{slide}.cells.csv", index=False)
        (data / "ref" / "cells" / f"{slide}.summary.json").write_text(json.dumps({"marker_thresholds": {m: 1.0 for m in MARKERS}}))
        (data / "ref" / "alignment").mkdir(parents=True, exist_ok=True)
        (data / "ref" / "alignment" / f"{slide}.json").write_text(json.dumps({"he_mpp": MPP, "mif_to_he_um": [[1, 0, 0], [0, 1, 0]]}))
        manifest.append({"slide_id": slide, "source_filename": f"{slide}.h5"})
        mapping.append({"case_id": f"REFCASE{s}", "slide_id": slide})
    (data / "ref" / "FEATURE_MANIFEST.json").write_text(json.dumps({"slides": manifest}))
    pd.DataFrame(mapping).to_csv(data / "ref" / "case_slide_mapping.csv", index=False)

    # target slides, labels from a spatial pattern; classifier features encode the label
    labels = np.asarray(["tumor", "stroma", "immune", "other"])
    rows, clinical = [], []
    for c in range(n_cases):
        case, slide = f"CASE{c:03d}", f"T{c:03d}"
        coords = _grid()
        level = rng.normal()
        state = np.column_stack([level + 0.5 * rng.normal(size=len(coords)), rng.normal(size=len(coords))])
        label = np.where(coords[:, 0] < 2 * PATCH_PX, 0, np.where(coords[:, 0] < 4 * PATCH_PX, 1, 2))
        _write_h5(data / "target" / "features" / f"{slide}.h5", features=_features(state, rng), coords=coords)
        crop = (np.eye(4)[label] * 3 + 0.1 * rng.normal(size=(len(coords), 4))).astype(np.float32)
        _write_h5(data / "target" / "crops" / f"{slide}.h5", features=crop, source_coords=coords)
        rows.append({"case_id": case, "slide_id": slide})
        hazard = np.exp(0.8 * level)
        clinical.append({"case_id": case, "DSS_months": float(rng.exponential(30 / hazard)) + 0.1,
                         "DSS_event": int(rng.random() < 0.6)})
    pd.DataFrame(rows).to_csv(data / "target" / "case_slide_mapping.csv", index=False)
    pd.DataFrame(clinical).to_csv(data / "target" / "clinical.csv", index=False)
    cases = [r["case_id"] for r in rows]
    splits = []
    for fold in range(2):
        test = cases[fold::2]
        train = [c for c in cases if c not in test]
        splits.append({"repetition": 0, "fold": fold, "train_cases": train, "test_cases": test,
                       "inner_folds": {c: i % 3 for i, c in enumerate(train)}})
    (data / "target" / "splits.json").write_text(json.dumps({"splits": splits}))

    import torch

    torch.save({"state_dict": {"mean": torch.zeros(4), "std": torch.ones(4), "classifier.weight": torch.eye(4),
                               "classifier.bias": torch.zeros(4)},
                "region_labels": labels.tolist(), "hidden_dim": 0}, data / "classifier.pt")

    agent = root / "stub_agent.py"
    agent.write_text(STUB_AGENT)
    skill = root / "skills" / "biomarker-round-propose" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("synthetic skill\n")
    config = {
        "experiment_id": "synthetic", "title": "synthetic",
        "task": {"task_type": "survival", "endpoint": "DSS"},
        "cv": {"repetitions": 1, "folds": 2},
        "discovery": {"rounds": ROUNDS, "candidates_per_round": PER_ROUND, "region_source": "synthetic", "max_panel_size": None},
        "source": {"feature_dir": "../data/ref/features", "feature_manifest": "../data/ref/FEATURE_MANIFEST.json",
                   "cell_table_dir": "../data/ref/cells", "alignment_dir": "../data/ref/alignment",
                   "case_slide_mapping": "../data/ref/case_slide_mapping.csv", "expected_slides": 2,
                   "expected_patches": 2 * GRID * GRID, "feature_dim": DIM},
        "target": {"feature_dir": "../data/target/features", "classifier_feature_dir": "../data/target/crops",
                   "case_slide_mapping": "../data/target/case_slide_mapping.csv", "expected_slides": n_cases},
        "regions": {"classifier_checkpoint": "../data/classifier.pt", "band_distance_px": 150.0, "core_margin_distance_px": 150.0},
        "evaluation": {"clinical": "../data/target/clinical.csv", "splits": "../data/target/splits.json",
                       "time_column": "DSS_months", "event_column": "DSS_event", "cox_penalizer": 0.1},
        "ridge": {"folds": 2, "alpha": 1.0, "block_size": 16},
        "bank": {"min_non_missing_rate": 0.8, "min_value_std": 1e-8, "min_single_c_index": 0.0},
        "agent": {"backend": "codex", "disease": "synthetic", "source_modality": "simulated cells",
                  "target_modality": "simulated features", "skill_path": "../skills/biomarker-round-propose/SKILL.md",
                  "command": [sys.executable, str(agent)], "max_attempts": 2, "timeout_seconds": 60,
                  "primitive_tool_parameters": {"phenotypes": PHENOTYPES, "phenotype_groups": GROUPS, "markers": MARKERS}},
        "execution": {"fold_workers": 2, "panel_workers": 2, "source_target_workers": 2},
    }
    path = root / "run" / "config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config, indent=2))
    return path
