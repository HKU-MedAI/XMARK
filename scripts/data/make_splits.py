#!/usr/bin/env python
"""Site-grouped 2 x 5 outer folds, with 3 site-grouped inner folds, for TCGA-CRC DSS.

The grouping unit is the tissue source site (TSS, ``TCGA-<TSS>-<participant>``) in the
outer and the inner folds, so no site has cases on both sides of any split. Any site holding
at least ``PIN_FRACTION`` (0.9) of a fold's target share of cases forms a dedicated fold;
here the largest site (AA, 130 patients) is the same test fold in both repetitions.
The remaining sites are assigned across the other folds by seeded random sampling, accepting
draws whose per-fold event and slide counts lie within tolerance of the mean. Repetition 1
selects the accepted draw with minimum overlap with repetition 0.

    python scripts/data/make_splits.py --clinical data/tcga_crc/clinical_dss.csv \
        --mapping data/tcga_crc/case_slide_mapping.csv --out data/tcga_crc/splits.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

REPETITIONS, FOLDS, INNER_FOLDS = 2, 5, 3
SEED = 20260923
EVENT_COLUMN, TIME_COLUMN = "DSS_event", "DSS_months"
PIN_FRACTION = 0.9  # a site with at least this fraction of one fold's share gets a fold alone
EVENT_TOL_MIN, EVENT_TOL_REL, SLIDE_TOL = 1.5, 0.15, 0.12
DRAWS_PER_BATCH, MAX_BATCHES, REP1_CANDIDATES = 50_000, 40, 2_000
BARCODE = re.compile(r"^TCGA-([0-9A-Z]{2})-[0-9A-Z]{4}$")


def site_of(case_id: str) -> str:
    match = BARCODE.match(case_id)
    if not match:
        raise ValueError(f"case_id is not a bare TCGA patient barcode: {case_id!r}")
    return match.group(1)


def _sampler(
    sites: list[str],
    *,
    n_folds: int,
    rng: np.random.Generator,
    cases: dict[str, int],
    events: dict[str, int],
    slides: dict[str, int],
) -> tuple[list[str], list[str], np.ndarray]:
    """Pin oversized sites, then return (pinned sites, free sites, feasible draws).

    Each row of the returned array assigns every free site (in `free` order, which is
    `sites` minus the pinned ones) to a fold in [len(pinned), n_folds).
    """

    share = sum(cases[s] for s in sites) / n_folds
    pinned = sorted(
        (s for s in sites if cases[s] >= PIN_FRACTION * share), key=lambda s: -cases[s]
    )
    n_free = n_folds - len(pinned)
    if n_free < 2:
        raise SystemExit(f"{len(pinned)} pinned sites leave {n_free} free folds of {n_folds}")
    free = [s for s in sites if s not in pinned]
    ev = np.array([events[s] for s in free], dtype=float)
    sl = np.array([slides[s] for s in free], dtype=float)
    ev_mean, sl_mean = ev.sum() / n_free, sl.sum() / n_free
    ev_tol = max(EVENT_TOL_MIN, EVENT_TOL_REL * ev_mean)

    feasible = []
    for _ in range(MAX_BATCHES):
        draws = rng.integers(0, n_free, size=(DRAWS_PER_BATCH, len(free)))
        onehot = draws[:, :, None] == np.arange(n_free)[None, None, :]
        fold_ev = (onehot * ev[None, :, None]).sum(axis=1)
        fold_sl = (onehot * sl[None, :, None]).sum(axis=1)
        ok = (np.abs(fold_ev - ev_mean) <= ev_tol).all(axis=1)
        ok &= (np.abs(fold_sl - sl_mean) <= SLIDE_TOL * sl_mean).all(axis=1)
        ok &= (fold_ev >= 1).all(axis=1)
        feasible.append(draws[ok] + len(pinned))
        if sum(len(f) for f in feasible) >= REP1_CANDIDATES:
            break
    feasible_draws = np.concatenate(feasible)
    if len(feasible_draws) == 0:
        raise SystemExit(
            f"no feasible site assignment in {MAX_BATCHES * DRAWS_PER_BATCH} draws "
            f"(free sites {len(free)}, free folds {n_free}, event mean {ev_mean:.1f} "
            f"+/- {ev_tol:.1f}, slide mean {sl_mean:.1f} +/- {SLIDE_TOL:.0%}); loosen the tolerances"
        )
    return pinned, free, feasible_draws


def _site_map(pinned: list[str], free: list[str], draw: np.ndarray) -> dict[str, int]:
    out = {site: fold for fold, site in enumerate(pinned)}
    out.update({site: int(fold) for site, fold in zip(free, draw)})
    return out


def _free_overlap(a: dict[str, int], b: dict[str, int], cases: dict[str, int], pinned: list[str]) -> float:
    """Per-fold best-match test-set overlap over the free folds, weighted by cases."""

    free_folds = range(len(pinned), FOLDS)
    size = {f: sum(cases[s] for s, g in a.items() if g == f) for f in free_folds}
    best = []
    for fa in free_folds:
        in_a = {s for s, g in a.items() if g == fa}
        best.append(
            max(sum(cases[s] for s in in_a if b[s] == fb) for fb in free_folds) / size[fa]
        )
    return float(np.mean(best))


def _assert_no_site_leak(train: tuple[str, ...], test: tuple[str, ...], what: str) -> None:
    shared = {site_of(c) for c in train} & {site_of(c) for c in test}
    if shared:
        raise SystemExit(f"site leak in {what}: TSS {sorted(shared)} on both sides")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    clinical = pd.read_csv(args.clinical, dtype={"case_id": str})
    mapping = pd.read_csv(args.mapping, dtype={"case_id": str, "slide_id": str})
    clinical = clinical[clinical[TIME_COLUMN].notna() & clinical[EVENT_COLUMN].notna()]
    clinical = clinical[clinical[TIME_COLUMN].astype(float) > 0]
    cases = sorted(str(value) for value in clinical["case_id"])
    if set(cases) != set(mapping["case_id"].astype(str)) or len(cases) != len(set(cases)):
        raise SystemExit("clinical and mapping files must hold the same unique cases.")
    event_of = {str(c): int(e) for c, e in clinical[["case_id", EVENT_COLUMN]].itertuples(index=False, name=None)}
    slides_of = Counter(mapping["case_id"].astype(str))

    def tallies(members):
        by_site: dict[str, list[str]] = {}
        for case in members:
            by_site.setdefault(site_of(case), []).append(case)
        return ({s: len(v) for s, v in by_site.items()}, {s: sum(event_of[c] for c in v) for s, v in by_site.items()},
                {s: sum(slides_of[c] for c in v) for s, v in by_site.items()})

    n_cases, n_events, n_slides = tallies(cases)
    rng = np.random.default_rng(SEED)
    pinned, free, feasible = _sampler(sorted(n_cases), n_folds=FOLDS, rng=rng, cases=n_cases, events=n_events, slides=n_slides)
    order = rng.permutation(len(feasible))
    rep0 = _site_map(pinned, free, feasible[order[0]])
    candidates = [_site_map(pinned, free, feasible[i]) for i in order[1:1 + REP1_CANDIDATES]]
    rep1 = candidates[int(np.argmin([_free_overlap(rep0, c, n_cases, pinned) for c in candidates]))]

    splits = []
    for repetition, site_fold in enumerate([rep0, rep1]):
        for fold in range(FOLDS):
            test = tuple(c for c in cases if site_fold[site_of(c)] == fold)
            train = tuple(c for c in cases if site_fold[site_of(c)] != fold)
            _assert_no_site_leak(train, test, f"repetition {repetition} fold {fold}")
            tr_cases, tr_events, tr_slides = tallies(train)
            inner_rng = np.random.default_rng(SEED + repetition * 1009 + fold * 97 + 1)
            in_pinned, in_free, in_feasible = _sampler(sorted(tr_cases), n_folds=INNER_FOLDS, rng=inner_rng,
                                                       cases=tr_cases, events=tr_events, slides=tr_slides)
            inner_site = _site_map(in_pinned, in_free, in_feasible[int(inner_rng.integers(len(in_feasible)))])
            inner = {c: inner_site[site_of(c)] for c in train}
            for k in range(INNER_FOLDS):
                _assert_no_site_leak(tuple(c for c in train if inner[c] != k), tuple(c for c in train if inner[c] == k),
                                     f"repetition {repetition} fold {fold} inner {k}")
            splits.append({"repetition": repetition, "fold": fold, "train_cases": list(train), "test_cases": list(test),
                           "inner_folds": inner})
            print(f"repetition {repetition} fold {fold}: {len(test)} test cases, "
                  f"{sum(event_of[c] for c in test)} events, {len({site_of(c) for c in test})} sites")
    bundle = {"cohort": "tcga_crc", "endpoint": "DSS", "grouping_unit": "tissue_source_site", "seed": SEED,
              "repetitions": REPETITIONS, "folds": FOLDS, "inner_folds": INNER_FOLDS, "splits": splits}
    args.out.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
