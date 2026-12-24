"""Command line: ``python -m xmark CONFIG [--stage prepare|folds|panel|all] [--only-fold R:F] [--workers N]``.

``prepare`` builds the shared, outcome-free inputs; ``folds`` runs biomarker discovery in
every outer fold; ``panel`` fits the panel model of every finished fold and writes
``output/aggregate/PANEL_SUMMARY.json``.
"""

from __future__ import annotations

import argparse
import json
import sys

from xmark.config import RunConfig
from xmark.workflows.discovery import prepare, run_folds
from xmark.workflows.panel import run_panel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m xmark", description=__doc__)
    parser.add_argument("config", help="experiment config (JSON)")
    parser.add_argument("--stage", default="all", choices=["prepare", "folds", "panel", "all"])
    parser.add_argument("--only-fold", action="append", metavar="R:F", help="restrict to these outer folds (repeatable)")
    parser.add_argument("--workers", type=int, default=None, help="parallel outer folds")
    args = parser.parse_args(argv)
    config = RunConfig.load(args.config)
    jobs = [(r, f) for r in range(config.repetitions) for f in range(config.folds)]
    if args.only_fold:
        jobs = [tuple(int(v) for v in item.split(":")) for item in args.only_fold]
    result = {}
    if args.stage in {"prepare", "all"}:
        result["prepare"] = prepare(config)
    if args.stage in {"folds", "all"}:
        result["folds"] = run_folds(config, jobs, args.workers or config.execution("fold_workers", 5))
        if result["folds"]["failed"]:
            json.dump(result, sys.stdout, indent=2)
            return 1
    if args.stage in {"panel", "all"}:
        result["panel"] = run_panel(config, jobs, args.workers or config.execution("panel_workers", 5))
    json.dump(result, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
