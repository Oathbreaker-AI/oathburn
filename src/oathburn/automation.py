# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)

"""
Helpers for unattended runs: a machine-readable progress log, a report of the
selected trial, and score limits for choosing a trial without a prompt.

These are used by services that run Oathburn on a schedule or on rented GPUs,
and are equally useful for local scripts that wrap Oathburn.
"""

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from optuna.trial import FrozenTrial

from .utils import print

REPORT_FORMAT = 1


def _clean(value: Any) -> Any:
    """Make a value JSON-safe: non-finite floats become None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def write_progress(path: str | None, event: str, **data: Any) -> None:
    """
    Append one JSON line describing a run event to `path`, if it is set.

    Each line is flushed immediately, so another process can follow the file
    while the run is in progress. Failures to write are reported but never stop
    the run.
    """
    if not path:
        return

    line = json.dumps(
        _clean({"event": event, "time": time.time(), **data}),
        ensure_ascii=False,
        allow_nan=False,
    )

    try:
        with open(path, "a", encoding="utf-8") as file:
            file.write(line + "\n")
            file.flush()
    except OSError as error:
        print(f"[yellow]Could not write progress file {path}: {error}[/]")


def score_values(trial: FrozenTrial) -> dict[str, float]:
    """The trial's scores (as measured during optimization), by score name."""
    return {
        record["name"]: record["score"]["value"]
        for record in trial.user_attrs.get("scores", [])
    }


def select_trial(
    sorted_trials: Sequence[FrozenTrial],
    index: int,
    max_scores: dict[str, float],
) -> tuple[FrozenTrial, bool]:
    """
    Choose a trial from the sorted Pareto front without a prompt.

    Without score limits, this is `sorted_trials[index]`. With limits, only
    trials whose scores are all at or below their limits are eligible, and
    `index` counts among those, in the same order. If no trial meets every
    limit, the trial with the smallest total excess over the limits (measured
    relative to each limit) is chosen instead, so an unattended run still
    finishes with the closest result.

    Returns the trial and whether it meets every limit.
    """
    if not max_scores:
        return sorted_trials[index], True

    def excess(trial: FrozenTrial) -> float:
        scores = score_values(trial)
        total = 0.0
        for name, limit in max_scores.items():
            value = scores.get(name)
            if value is None or not math.isfinite(value):
                return math.inf
            if value > limit:
                total += (value - limit) / max(abs(limit), 1e-9)
        return total

    eligible = [trial for trial in sorted_trials if excess(trial) == 0.0]
    if eligible:
        return eligible[min(index, len(eligible) - 1)], True

    return min(sorted_trials, key=excess), False


def build_report(
    *,
    oathburn_version: str,
    model: str,
    trial: FrozenTrial | Any,
    trial_count: int,
    max_scores: dict[str, float],
    limits_met: bool,
    merged_scores: list[dict[str, Any]] | None,
    export_strategy: str,
    save_directory: str,
    duration_seconds: float,
) -> dict[str, Any]:
    """Describe the selected trial and the saved model as a JSON-safe dict."""
    scores = []
    for record in trial.user_attrs.get("scores", []):
        scores.append(
            {
                "name": record["name"],
                "value": record["score"]["value"],
                "display": record["score"].get("md_display"),
                "baseline": record.get("baseline", {}).get("value"),
                "baseline_display": record.get("baseline", {}).get("md_display"),
            }
        )

    merged = None
    if merged_scores is not None:
        merged = [
            {"name": record["name"], "value": record["score"]["value"]}
            for record in merged_scores
        ]

    files = []
    directory = Path(save_directory)
    if directory.is_dir():
        for path in sorted(directory.iterdir()):
            if path.is_file():
                files.append({"name": path.name, "bytes": path.stat().st_size})

    return _clean(
        {
            "format": REPORT_FORMAT,
            "oathburn_version": oathburn_version,
            "model": model,
            "trial": {
                "index": trial.user_attrs.get("index"),
                "parameters": trial.user_attrs.get("parameters"),
                "scores": scores,
                "merged_scores": merged,
            },
            "trials_run": trial_count,
            "selection": {
                "max_scores": max_scores,
                "limits_met": limits_met,
            },
            "export_strategy": export_strategy,
            "files": files,
            "duration_seconds": round(duration_seconds, 1),
        }
    )


def write_report(path: str, report: dict[str, Any]) -> None:
    """Write the report atomically, so a reader never sees a partial file."""
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
