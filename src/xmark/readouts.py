"""Declared regional statistics of linear readouts on the target slides.

For each case, the readouts of all its patches (pooled over its slides) are computed as
``features @ W + b``; each declared statistic is then taken over the patches of each
declared region. ``high_fraction_q75`` is the share of a region's patches above the case's
own 75th percentile of that readout (over all its patches).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from xmark.grammar.spec import BiomarkerSpec
from xmark.regions import REGION_BITS

STAT_ORDER = ("mean", "std", "q75", "q90", "q10", "iqr", "top10_mean", "bottom10_mean", "high_fraction_q75", "entropy")


def declared_statistics(spec: BiomarkerSpec) -> list[str]:
    """Declared statistics in canonical order; the mean is always included."""

    declared = {str(value) for value in spec.readout.get("stats") or ()}
    ordered = [name for name in STAT_ORDER if name in declared]
    return ordered if "mean" in ordered else ["mean", *ordered]


def readout_columns(spec: BiomarkerSpec) -> list[str]:
    return [f"{spec.name}__{region}__{stat}" for region in spec.readout["regions"] for stat in declared_statistics(spec)]


def region_statistics(values: np.ndarray, high_threshold: np.ndarray) -> dict[str, np.ndarray]:
    """Every statistic of ``values`` (patches x readouts) over one region."""

    q10, q25, q75, q90 = np.percentile(values, [10, 25, 75, 90], axis=0)
    count = values.shape[0]
    k = max(1, int(round(0.10 * count)))
    shifted = np.clip(values - values.min(axis=0), 1e-12, None)
    shifted = shifted / shifted.sum(axis=0, keepdims=True)
    return {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "q10": q10,
        "q75": q75,
        "q90": q90,
        "iqr": q75 - q25,
        "top10_mean": np.partition(values, -k, axis=0)[-k:].mean(axis=0),
        "bottom10_mean": np.partition(values, k - 1, axis=0)[:k].mean(axis=0),
        "high_fraction_q75": (values > high_threshold[None, :]).mean(axis=0),
        "entropy": -(shifted * np.log(shifted)).sum(axis=0) / np.log(max(count, 2)),
    }


def deploy(
    cache: Mapping[str, Any],
    mapping: pd.DataFrame,
    weights: np.ndarray,
    intercept: np.ndarray,
    plan: Sequence[tuple[str, str, str, int]],
) -> pd.DataFrame:
    """Readout table (cases x columns) for ``plan`` = [(column, region, statistic, readout index)].

    A region without patches in a case leaves its columns missing for that case.
    """

    features, codes = cache["patch_features"], cache["patch_region_codes"]
    offsets = np.asarray(cache["patch_slide_offsets"], dtype=np.int64)
    slides_by_case: dict[str, list[int]] = {}
    for index, row in enumerate(mapping.itertuples(index=False)):
        slides_by_case.setdefault(str(row.case_id), []).append(index)
    by_region: dict[str, list[tuple[str, str, int]]] = {}
    for column, region, statistic, index in plan:
        by_region.setdefault(region, []).append((column, statistic, index))
    columns = [column for column, *_ in plan]
    rows = {}
    for case in sorted(slides_by_case):
        slides = slides_by_case[case]
        design = np.concatenate([np.asarray(features[offsets[i]:offsets[i + 1]], dtype=np.float64) for i in slides])
        case_codes = np.concatenate([np.asarray(codes[offsets[i]:offsets[i + 1]], dtype=np.uint8) for i in slides])
        predictions = design @ weights + intercept[None, :]
        threshold = np.percentile(predictions, 75, axis=0)
        row = dict.fromkeys(columns, np.nan)
        for region in REGION_BITS:
            selected = (case_codes & REGION_BITS[region]) != 0
            if region not in by_region or not selected.any():
                continue
            statistics = region_statistics(predictions[selected], threshold)
            for column, statistic, index in by_region[region]:
                row[column] = float(statistics[statistic][index])
        rows[case] = row
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    frame.index.name = "case_id"
    return frame


def deploy_specs(cache: Mapping[str, Any], mapping: pd.DataFrame, specs: Sequence[BiomarkerSpec],
                 coefficients: np.ndarray, intercept: np.ndarray) -> pd.DataFrame:
    """Declared readouts of ``specs`` whose readouts are the columns of ``coefficients``."""

    plan = [
        (f"{spec.name}__{region}__{stat}", region, stat, index)
        for index, spec in enumerate(specs)
        for region in spec.readout["regions"]
        for stat in declared_statistics(spec)
    ]
    return deploy(cache, mapping, np.asarray(coefficients, dtype=float), np.asarray(intercept, dtype=float), plan)
