# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from optuna.trial import create_trial

from oathburn.config import Settings
from oathburn.main import build_model_card

BASE_CARD = """---
license: apache-2.0
tags:
- text-generation
---

# Base model

The base model's own description.
"""


def make_trial():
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
        values=[3.0, 0.2],
        user_attrs={
            "index": 1,
            "parameters": {},
            "scores": [
                record("Refusals", 3.0, 95.0),
                record("KL divergence", 0.2, 0.0),
            ],
        },
    )


def make_modifier():
    modifier = MagicMock()
    modifier.modifier_name = "Abliteration"
    modifier.render_trial_parameters.return_value = {"weight": "0.8"}
    return modifier


class ModelCardTests(unittest.TestCase):
    def settings(self, model: str) -> Settings:
        with patch("sys.argv", ["oathburn"]):
            return Settings(model=model)

    def test_local_model_with_a_card(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "README.md").write_text(BASE_CARD, encoding="utf-8")
            card = build_model_card(
                self.settings(directory), make_modifier(), make_trial(), False, []
            )
        assert card is not None
        data = card.data.to_dict()
        self.assertEqual(data["license"], "apache-2.0")
        self.assertIn("oathburn", data["tags"])
        self.assertIn("abliterated", data["tags"])
        self.assertIn("text-generation", data["tags"])
        self.assertNotIn("reproducible", data["tags"])
        # A local path is never written as the base model.
        self.assertNotIn("base_model", data)
        self.assertIn("| **Refusals** | 3.0 | 95.0 |", card.text)
        self.assertIn("The base model's own description.", card.text)
        self.assertNotIn(directory, card.text)

    def test_local_model_without_a_card(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(
                build_model_card(
                    self.settings(directory), make_modifier(), make_trial(), False, []
                )
            )

    def test_hub_model_sets_base_model(self) -> None:
        from huggingface_hub import ModelCard

        with patch("oathburn.main.ModelCard.load", return_value=ModelCard(BASE_CARD)):
            card = build_model_card(
                self.settings("Qwen/Qwen3-4B-Instruct-2507"),
                make_modifier(),
                make_trial(),
                False,
                [],
            )
        assert card is not None
        self.assertEqual(
            card.data.to_dict()["base_model"], "Qwen/Qwen3-4B-Instruct-2507"
        )
        self.assertIn("Qwen/Qwen3-4B-Instruct-2507", card.text)

    def test_hub_model_with_commit_downloads_pinned_revision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            readme = Path(directory) / "README.md"
            readme.write_text(BASE_CARD, encoding="utf-8")
            with (
                patch("sys.argv", ["oathburn"]),
                patch(
                    "oathburn.main.huggingface_hub.hf_hub_download",
                    return_value=str(readme),
                ) as download,
            ):
                settings = Settings(
                    model="Qwen/Qwen3-4B-Instruct-2507",
                    model_commit="a" * 40,
                )
                card = build_model_card(
                    settings, make_modifier(), make_trial(), False, []
                )
        assert card is not None
        download.assert_called_once_with(
            "Qwen/Qwen3-4B-Instruct-2507",
            "README.md",
            revision="a" * 40,
        )
        self.assertEqual(
            card.data.to_dict()["base_model"], "Qwen/Qwen3-4B-Instruct-2507"
        )

    def test_save_model_card_defaults_on(self) -> None:
        self.assertTrue(self.settings("some/model").save_model_card)


if __name__ == "__main__":
    unittest.main()
