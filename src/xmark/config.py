"""Run configuration: one JSON file per experiment, paths relative to that file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from xmark.util import ConfigurationError, read_json


@dataclass(frozen=True)
class RunConfig:
    path: Path
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        source = Path(path).expanduser().resolve()
        config = cls(source, read_json(source, label="run config"))
        config.validate()
        return config

    def section(self, name: str) -> dict[str, Any]:
        return dict(self.raw.get(name) or {})

    def file(self, section: str, key: str) -> Path:
        value = self.section(section).get(key)
        if not value:
            raise ConfigurationError(f"Config lacks {section}.{key}.")
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else (self.path.parent / path).resolve()

    @property
    def output(self) -> Path:
        return self.path.parent / "output"

    @property
    def shared(self) -> Path:
        return self.output / "shared"

    def fold_root(self, repetition: int, fold: int) -> Path:
        return self.output / "repetitions" / f"repetition_{repetition}" / f"fold_{fold}"

    @property
    def repetitions(self) -> int:
        return int(self.section("cv")["repetitions"])

    @property
    def folds(self) -> int:
        return int(self.section("cv")["folds"])

    @property
    def agent(self) -> dict[str, Any]:
        return self.section("agent")

    @property
    def vocabulary(self) -> dict[str, Any]:
        """The reference panel: phenotypes, phenotype groups and markers."""

        return dict(self.agent.get("primitive_tool_parameters") or {})

    @property
    def phenotype_groups(self) -> dict[str, tuple[str, ...]]:
        groups = dict(self.vocabulary.get("phenotype_groups") or {})
        return {str(name): tuple(map(str, members)) for name, members in groups.items()}

    def execution(self, key: str, default: int) -> int:
        return int(self.section("execution").get(key, default))

    def validate(self) -> None:
        for name in ("task", "cv", "discovery", "source", "target", "regions", "evaluation", "ridge", "bank", "agent"):
            if not isinstance(self.raw.get(name), Mapping):
                raise ConfigurationError(f"Config section {name!r} is missing.")
        task_type = self.section("task").get("task_type")
        if task_type != "survival":
            raise ConfigurationError(f"Unsupported task_type: {task_type!r}.")
        backend = self.agent.get("backend")
        if backend != "codex":
            raise ConfigurationError(f"Unsupported agent.backend: {backend!r}.")
        if not self.agent.get("command"):
            raise ConfigurationError("agent.command is required for the codex backend.")


# ---------------------------------------------------------------- cohort tables


def load_clinical(config: RunConfig, cases: set[str]) -> pd.DataFrame:
    """``case_id, <time>, <event>`` for the analysed cases, sorted by case."""

    evaluation = config.section("evaluation")
    time_column, event_column = evaluation["time_column"], evaluation["event_column"]
    frame = pd.read_csv(config.file("evaluation", "clinical"))
    frame = frame[["case_id", time_column, event_column]].copy()
    frame["case_id"] = frame["case_id"].astype(str)
    for column in (time_column, event_column):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    subset = frame.loc[frame["case_id"].isin(cases)].copy()
    if subset["case_id"].duplicated().any() or set(subset["case_id"]) != cases:
        raise ConfigurationError("Clinical table must hold exactly one row per analysed case.")
    if subset[[time_column, event_column]].isna().any().any() or (subset[time_column] <= 0).any():
        raise ConfigurationError("Clinical times must be positive and events present.")
    if not set(subset[event_column].astype(int)) <= {0, 1}:
        raise ConfigurationError("Clinical events must be 0/1.")
    subset[event_column] = subset[event_column].astype(int)
    return subset.sort_values("case_id").reset_index(drop=True)


def load_target_mapping(config: RunConfig, cases: set[str]) -> pd.DataFrame:
    """``case_id, slide_id`` of the target slides, sorted by case then slide."""

    frame = pd.read_csv(config.file("target", "case_slide_mapping"))[["case_id", "slide_id"]].astype(str)
    subset = frame.loc[frame["case_id"].isin(cases)]
    if set(subset["case_id"]) != cases or subset["slide_id"].duplicated().any():
        raise ConfigurationError("Target case-slide mapping does not cover the analysed cases one-to-one.")
    expected = int(config.section("target").get("expected_slides", 0))
    if expected and len(subset) != expected:
        raise ConfigurationError(f"Expected {expected} target slides, found {len(subset)}.")
    return subset.sort_values(["case_id", "slide_id"]).reset_index(drop=True)


def load_splits(config: RunConfig) -> list[dict[str, Any]]:
    """Outer folds with their fixed (site-grouped) inner folds, from ``splits.json``."""

    bundle = read_json(config.file("evaluation", "splits"), label="split bundle")
    splits = list(bundle.get("splits") or [])
    expected = {(r, f) for r in range(config.repetitions) for f in range(config.folds)}
    if {(int(s["repetition"]), int(s["fold"])) for s in splits} != expected or len(splits) != len(expected):
        raise ConfigurationError("splits.json does not match the configured repetitions x folds.")
    for split in splits:
        train, test = set(map(str, split["train_cases"])), set(map(str, split["test_cases"]))
        if train & test or set(map(str, split["inner_folds"])) != train:
            raise ConfigurationError("Each split needs disjoint train/test cases and an inner fold per train case.")
    return splits


def split_for(config: RunConfig, repetition: int, fold: int) -> tuple[list[str], list[str], dict[str, int]]:
    """Sorted train cases, sorted test cases and the inner-fold label of each train case."""

    split = next(s for s in load_splits(config) if int(s["repetition"]) == repetition and int(s["fold"]) == fold)
    inner = {str(case): int(label) for case, label in split["inner_folds"].items()}
    return sorted(map(str, split["train_cases"])), sorted(map(str, split["test_cases"])), inner


def analysed_cases(config: RunConfig) -> set[str]:
    splits = load_splits(config)
    return {str(c) for s in splits if int(s["repetition"]) == 0 for c in (*s["train_cases"], *s["test_cases"])}
