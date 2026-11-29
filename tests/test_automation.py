# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from optuna.trial import create_trial

from oathburn.automation import (
    build_report,
    score_values,
    select_trial,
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
        self.assertTrue(loaded["selection"]["limits_met"])


class SettingsTests(unittest.TestCase):
    def test_automation_settings_are_not_serialized(self) -> None:
        with patch("sys.argv", ["oathburn"]):
            settings = Settings(
                model="some/model",
                trial_selection_max_scores={"KL divergence": 1.0},
                progress_file="progress.jsonl",
                report_file="report.json",
            )
        dumped = settings.model_dump()
        for name in ("trial_selection_max_scores", "progress_file", "report_file"):
            self.assertNotIn(name, dumped)
        self.assertEqual(settings.trial_selection_max_scores, {"KL divergence": 1.0})


if __name__ == "__main__":
    unittest.main()
