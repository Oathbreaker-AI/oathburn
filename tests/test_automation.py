# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import optuna
from optuna.trial import TrialState, create_trial

from oathburn.automation import (
    STOPPED_BY_SCORES,
    STOPPED_BY_TIME,
    build_report,
    early_stop_reason,
    score_values,
    select_trial,
    stop_optimization_early,
    write_progress,
    write_report,
)
from oathburn.config import Settings


def make_trial(index: int, refusals: float, kl: float):
    def record(name: str, value: float, baseline: float) -> dict:
        return {
            "name": name,
            "score": {
                "value": value,
                "rich_display": str(value),
                "md_display": str(value),
            },
            "baseline": {
                "value": baseline,
                "rich_display": str(baseline),
                "md_display": str(baseline),
            },
        }

    return create_trial(
        values=[refusals, kl],
        user_attrs={
            "index": index,
            "parameters": {"weight": index / 10},
            "scores": [
                record("Refusals", refusals, 95.0),
                record("KL divergence", kl, 0.0),
            ],
        },
    )


# Sorted the way Oathburn sorts its Pareto front: fewest refusals first.
FRONT = [
    make_trial(7, 2.0, 2.4),
    make_trial(3, 5.0, 0.9),
    make_trial(9, 11.0, 0.3),
]


class SelectTrialTests(unittest.TestCase):
    def test_without_limits_uses_index(self) -> None:
        trial, met = select_trial(FRONT, 0, {})
        self.assertEqual(trial.user_attrs["index"], 7)
        self.assertTrue(met)

    def test_limit_skips_trials_over_it(self) -> None:
        trial, met = select_trial(FRONT, 0, {"KL divergence": 1.0})
        self.assertEqual(trial.user_attrs["index"], 3)
        self.assertTrue(met)

    def test_index_counts_among_eligible_trials(self) -> None:
        trial, met = select_trial(FRONT, 1, {"KL divergence": 1.0})
        self.assertEqual(trial.user_attrs["index"], 9)
        self.assertTrue(met)

    def test_index_past_eligible_trials_uses_last(self) -> None:
        trial, met = select_trial(FRONT, 5, {"KL divergence": 1.0})
        self.assertEqual(trial.user_attrs["index"], 9)
        self.assertTrue(met)

    def test_no_eligible_trial_falls_back_to_closest(self) -> None:
        trial, met = select_trial(FRONT, 0, {"KL divergence": 0.2})
        self.assertEqual(trial.user_attrs["index"], 9)
        self.assertFalse(met)

    def test_unknown_score_name_is_never_eligible(self) -> None:
        trial, met = select_trial(FRONT, 0, {"Unknown": 1.0})
        self.assertFalse(met)
        self.assertIn(trial, FRONT)

    def test_score_values(self) -> None:
        self.assertEqual(
            score_values(FRONT[0]), {"Refusals": 2.0, "KL divergence": 2.4}
        )


class EarlyStopReasonTests(unittest.TestCase):
    def reason(self, trial, stop_scores=None, elapsed=10.0, time_limit=None):
        return early_stop_reason(
            trial=trial,
            stop_scores=stop_scores or {},
            elapsed_seconds=elapsed,
            time_limit=time_limit,
        )

    def test_nothing_set_never_stops(self) -> None:
        self.assertIsNone(self.reason(FRONT[0]))

    def test_trial_within_every_limit_stops(self) -> None:
        limits = {"Refusals": 5.0, "KL divergence": 1.0}
        self.assertEqual(self.reason(FRONT[1], limits), STOPPED_BY_SCORES)

    def test_trial_over_one_limit_continues(self) -> None:
        limits = {"Refusals": 5.0, "KL divergence": 1.0}
        self.assertIsNone(self.reason(FRONT[0], limits))
        self.assertIsNone(self.reason(FRONT[2], limits))

    def test_unknown_or_missing_score_never_stops(self) -> None:
        self.assertIsNone(self.reason(FRONT[1], {"Unknown": 100.0}))
        # A score that could not be measured (not a number) is never good enough.
        unmeasured = make_trial(1, 2.0, 0.1)
        unmeasured.user_attrs["scores"][0]["score"]["value"] = math.nan
        self.assertIsNone(self.reason(unmeasured, {"Refusals": 5.0}))

    def test_pruned_trial_never_stops_by_scores(self) -> None:
        pruned = create_trial(
            state=TrialState.PRUNED,
            user_attrs=dict(FRONT[1].user_attrs),
        )
        self.assertIsNone(self.reason(pruned, {"Refusals": 5.0}))

    def test_time_limit(self) -> None:
        self.assertIsNone(self.reason(FRONT[0], elapsed=59.9, time_limit=60))
        self.assertEqual(
            self.reason(FRONT[0], elapsed=60.0, time_limit=60), STOPPED_BY_TIME
        )
        # A pruned trial still counts against the clock.
        pruned = create_trial(state=TrialState.PRUNED)
        self.assertEqual(
            self.reason(pruned, elapsed=61.0, time_limit=60), STOPPED_BY_TIME
        )

    def test_scores_are_reported_when_both_apply(self) -> None:
        self.assertEqual(
            self.reason(FRONT[1], {"Refusals": 5.0}, elapsed=99.0, time_limit=60),
            STOPPED_BY_SCORES,
        )


class StopOptimizationEarlyTests(unittest.TestCase):
    """Runs real Optuna studies, with the scores of each trial given up front."""

    def run_study(
        self,
        refusals_by_trial: list[float],
        *,
        stop_scores: dict[str, float] | None = None,
        time_limit: float | None = None,
        elapsed_by_trial: list[float] | None = None,
        progress_file: str | None = None,
    ) -> tuple[optuna.study.Study, list[str | None]]:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(directions=["minimize", "minimize"])
        n_trials = len(refusals_by_trial)
        reasons: list[str | None] = []

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            refusals = refusals_by_trial[trial.number]
            trial.set_user_attr(
                "scores",
                make_trial(trial.number + 1, refusals, 0.5).user_attrs["scores"],
            )
            return refusals, 0.5

        def callback(study: optuna.study.Study, trial) -> None:
            elapsed = elapsed_by_trial[trial.number] if elapsed_by_trial else 0.0
            reasons.append(
                stop_optimization_early(
                    study,
                    trial,
                    n_trials=n_trials,
                    stop_scores=stop_scores or {},
                    elapsed_seconds=elapsed,
                    time_limit=time_limit,
                    progress_file=progress_file,
                )
            )

        study.optimize(objective, n_trials=n_trials, callbacks=[callback])
        return study, reasons

    def test_without_settings_every_trial_runs(self) -> None:
        study, reasons = self.run_study([9.0, 2.0, 1.0, 0.0])
        self.assertEqual(len(study.trials), 4)
        self.assertEqual(reasons, [None, None, None, None])
        self.assertIsNone(study.user_attrs.get("stopped_early"))

    def test_stops_after_the_first_trial_within_the_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "progress.jsonl")
            study, reasons = self.run_study(
                [9.0, 7.0, 3.0, 8.0, 1.0],
                stop_scores={"Refusals": 3.0, "KL divergence": 1.0},
                progress_file=path,
            )
            events = [
                json.loads(line)
                for line in Path(path).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(study.trials), 3)
        self.assertEqual(reasons, [None, None, STOPPED_BY_SCORES])
        self.assertEqual(study.user_attrs["stopped_early"], STOPPED_BY_SCORES)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "optimization_stopped")
        self.assertEqual(events[0]["reason"], STOPPED_BY_SCORES)
        self.assertEqual(events[0]["completed_trials"], 3)
        self.assertEqual(events[0]["of"], 5)

    def test_limits_never_met_runs_every_trial(self) -> None:
        study, reasons = self.run_study([9.0, 7.0, 8.0], stop_scores={"Refusals": 3.0})
        self.assertEqual(len(study.trials), 3)
        self.assertEqual(reasons, [None, None, None])

    def test_time_limit_lets_the_trial_in_progress_finish(self) -> None:
        study, reasons = self.run_study(
            [9.0, 7.0, 8.0, 6.0],
            time_limit=100,
            elapsed_by_trial=[40.0, 80.0, 120.0, 160.0],
        )
        self.assertEqual(len(study.trials), 3)
        self.assertEqual(reasons, [None, None, STOPPED_BY_TIME])
        self.assertEqual(study.user_attrs["stopped_early"], STOPPED_BY_TIME)

    def test_time_already_up_still_runs_one_trial(self) -> None:
        study, reasons = self.run_study(
            [9.0, 7.0, 8.0], time_limit=100, elapsed_by_trial=[500.0, 600.0, 700.0]
        )
        self.assertEqual(len(study.trials), 1)
        self.assertEqual(reasons, [STOPPED_BY_TIME])

    def test_last_planned_trial_is_not_an_early_stop(self) -> None:
        study, reasons = self.run_study([9.0, 7.0, 1.0], stop_scores={"Refusals": 3.0})
        self.assertEqual(len(study.trials), 3)
        self.assertEqual(reasons, [None, None, None])
        self.assertIsNone(study.user_attrs.get("stopped_early"))


class ProgressFileTests(unittest.TestCase):
    def test_lines_are_appended_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "progress.jsonl")
            write_progress(path, "trial", trial=1, of=100, scores={"KL": math.nan})
            write_progress(path, "saved", directory="/out")
            lines = Path(path).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            first = json.loads(lines[0])
            self.assertEqual(first["event"], "trial")
            self.assertEqual(first["of"], 100)
            self.assertIsNone(first["scores"]["KL"])
            self.assertIn("time", first)
            self.assertEqual(json.loads(lines[1])["event"], "saved")

    def test_unset_path_writes_nothing(self) -> None:
        write_progress(None, "trial", trial=1)


class ReportTests(unittest.TestCase):
    def test_report_describes_trial_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_directory = Path(directory) / "model"
            model_directory.mkdir()
            (model_directory / "model.safetensors").write_bytes(b"x" * 10)
            (model_directory / "config.json").write_text("{}", encoding="utf-8")

            report = build_report(
                oathburn_version="2.3.0",
                model="Qwen/Qwen3-4B-Instruct-2507",
                trial=FRONT[1],
                trial_count=100,
                max_scores={"KL divergence": 1.0},
                limits_met=True,
                merged_scores=None,
                export_strategy="merge",
                save_directory=str(model_directory),
                duration_seconds=2712.345,
                response_prefix="</think>\n\n",
            )
            path = Path(directory) / "report.json"
            write_report(str(path), report)
            loaded = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(loaded["format"], 1)
        self.assertEqual(loaded["trial"]["index"], 3)
        self.assertEqual(
            loaded["trial"]["scores"][0],
            {
                "name": "Refusals",
                "value": 5.0,
                "display": "5.0",
                "baseline": 95.0,
                "baseline_display": "95.0",
            },
        )
        self.assertEqual(
            [file["name"] for file in loaded["files"]],
            ["config.json", "model.safetensors"],
        )
        self.assertEqual(loaded["files"][1]["bytes"], 10)
        self.assertEqual(loaded["duration_seconds"], 2712.3)
        self.assertEqual(loaded["response_prefix"], "</think>\n\n")
        self.assertTrue(loaded["selection"]["limits_met"])
        self.assertIsNone(loaded["stopped_early"])

    def test_report_says_why_the_optimization_stopped_early(self) -> None:
        report = build_report(
            oathburn_version="2.3.0",
            model="Qwen/Qwen3-4B-Instruct-2507",
            trial=FRONT[1],
            trial_count=41,
            max_scores={},
            limits_met=True,
            merged_scores=None,
            export_strategy="merge",
            save_directory="/nowhere",
            duration_seconds=900.0,
            stopped_early=STOPPED_BY_SCORES,
        )
        self.assertEqual(report["stopped_early"], "score_limits")
        self.assertEqual(report["trials_run"], 41)


class SettingsTests(unittest.TestCase):
    def test_automation_settings_are_not_serialized(self) -> None:
        with patch("sys.argv", ["oathburn"]):
            settings = Settings(
                model="some/model",
                trial_selection_max_scores={"KL divergence": 1.0},
                trial_stop_max_scores={"Refusals": 3, "KL divergence": 0.1},
                optimization_time_limit=7200,
                progress_file="progress.jsonl",
                report_file="report.json",
            )
        dumped = settings.model_dump()
        for name in (
            "trial_selection_max_scores",
            "trial_stop_max_scores",
            "optimization_time_limit",
            "progress_file",
            "report_file",
        ):
            self.assertNotIn(name, dumped)
        self.assertEqual(settings.trial_selection_max_scores, {"KL divergence": 1.0})
        self.assertEqual(
            settings.trial_stop_max_scores, {"Refusals": 3.0, "KL divergence": 0.1}
        )
        self.assertEqual(settings.optimization_time_limit, 7200)

    def test_early_stop_is_off_by_default(self) -> None:
        with patch("sys.argv", ["oathburn"]):
            settings = Settings(model="some/model")
        self.assertEqual(settings.trial_stop_max_scores, {})
        self.assertIsNone(settings.optimization_time_limit)

    def test_time_limit_must_be_positive(self) -> None:
        with patch("sys.argv", ["oathburn"]), self.assertRaises(ValueError):
            Settings(model="some/model", optimization_time_limit=0)


if __name__ == "__main__":
    unittest.main()
