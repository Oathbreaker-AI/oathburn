# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)

"""
Helpers for unattended runs: a machine-readable progress log, a report of the
selected trial, score limits for choosing a trial without a prompt, and rules
for ending the optimization early.

These are used by services that run Oathburn on a schedule or on rented GPUs,
and are equally useful for local scripts that wrap Oathburn.
"""

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from optuna.study import Study
from optuna.trial import FrozenTrial, TrialState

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

    eligible = [trial for trial in sorted_trials if _excess(trial, max_scores) == 0.0]
    if eligible:
        return eligible[min(index, len(eligible) - 1)], True

    return min(sorted_trials, key=lambda trial: _excess(trial, max_scores)), False


def _excess(trial: FrozenTrial, max_scores: dict[str, float]) -> float:
    """
    How far the trial's scores are over their limits in total, measured relative
    to each limit. Zero when every score is within its limit; infinite when a
    limited score is missing or not finite.
    """
    scores = score_values(trial)
    total = 0.0
    for name, limit in max_scores.items():
        value = scores.get(name)
        if value is None or not math.isfinite(value):
            return math.inf
        if value > limit:
            total += (value - limit) / max(abs(limit), 1e-9)
    return total


STOPPED_BY_SCORES = "score_limits"
STOPPED_BY_TIME = "time_limit"


def early_stop_reason(
    *,
    trial: FrozenTrial,
    stop_scores: dict[str, float],
    elapsed_seconds: float,
    time_limit: float | None,
) -> str | None:
    """
    Decide, after `trial` has ended, whether the optimization should stop
    before all of its trials have run. Returns the reason, or None to continue.

    * "score_limits": `stop_scores` is not empty and the trial completed with
      every listed score at or below its limit, so it is good enough and
      further trials would only cost time.
    * "time_limit": `time_limit` is set and `elapsed_seconds` has reached it.

    A trial that was pruned or failed never stops the optimization by its
    scores. When both rules apply, the scores are reported.
    """
    if (
        stop_scores
        and trial.state == TrialState.COMPLETE
        and _excess(trial, stop_scores) == 0.0
    ):
        return STOPPED_BY_SCORES

    if time_limit is not None and elapsed_seconds >= time_limit:
        return STOPPED_BY_TIME

    return None


def stop_optimization_early(
    study: Study,
    trial: FrozenTrial,
    *,
    n_trials: int,
    stop_scores: dict[str, float],
    elapsed_seconds: float,
    time_limit: float | None,
    progress_file: str | None,
) -> str | None:
    """
    Stop `study` after `trial` if `early_stop_reason` gives a reason and trials
    are still left to run. Meant to be called from an Optuna callback.

    Records the reason in the study (user attribute "stopped_early") and in the
    progress file, and returns it. Returns None when the optimization goes on,
    or when `trial` was the last planned trial anyway.
    """
    if len(study.trials) >= n_trials:
        return None

    reason = early_stop_reason(
        trial=trial,
        stop_scores=stop_scores,
        elapsed_seconds=elapsed_seconds,
        time_limit=time_limit,
    )
    if reason is None:
        return None

    study.set_user_attr("stopped_early", reason)
    write_progress(
        progress_file,
        "optimization_stopped",
        reason=reason,
        completed_trials=len(study.trials),
        of=n_trials,
    )
    study.stop()
    return reason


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
    stopped_early: str | None = None,
    response_prefix: str | None = None,
) -> dict[str, Any]:
    """
    Describe the selected trial and the saved model as a JSON-safe dict.

    `stopped_early` is the reason the optimization ended before all of its
    trials had run (see `early_stop_reason`), or None if it ran them all.
    `response_prefix` is needed to ask another model in the same way.
    """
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
            "stopped_early": stopped_early,
            "selection": {
                "max_scores": max_scores,
                "limits_met": limits_met,
            },
            "export_strategy": export_strategy,
            "response_prefix": response_prefix,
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
