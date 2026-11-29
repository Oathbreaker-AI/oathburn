# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from oathburn.compat import normalize_plugin_name
from oathburn.config import ModifierConfig, ScorerConfig, Settings
from oathburn.plugin import is_builtin_plugin, load_plugin
from oathburn.reproduce import get_manifest_tool
from oathburn.scorer import Scorer
from oathburn.scorers.keyword_rate import KeywordRate
from oathburn.utils import get_readme_intro


class PluginNameTests(unittest.TestCase):
    def test_builtin_heretic_path_is_rewritten(self) -> None:
        self.assertEqual(
            normalize_plugin_name("heretic.scorers.keyword_rate.KeywordRate"),
            "oathburn.scorers.keyword_rate.KeywordRate",
        )

    def test_other_paths_are_unchanged(self) -> None:
        for name in [
            "oathburn.modifiers.ara.ARA",
            "my_package.scorers.Judge",
            "plugins/heretic.py:MyScorer",
            "hereticx.module.Class",
        ]:
            self.assertEqual(normalize_plugin_name(name), name)

    def test_configs_store_oathburn_names(self) -> None:
        scorer = ScorerConfig(
            plugin="heretic.scorers.keyword_rate.KeywordRate",
            optimization="minimize",
        )
        modifier = ModifierConfig(plugin="heretic.modifiers.ara.ARA")

        self.assertEqual(scorer.plugin, "oathburn.scorers.keyword_rate.KeywordRate")
        self.assertEqual(modifier.plugin, "oathburn.modifiers.ara.ARA")

    def test_heretic_builtin_paths_count_as_builtin(self) -> None:
        self.assertTrue(is_builtin_plugin("heretic.modifiers.ara.ARA"))
        self.assertTrue(is_builtin_plugin("oathburn.modifiers.ara.ARA"))
        self.assertFalse(is_builtin_plugin("plugins/judge.py:Judge"))

    def test_heretic_builtin_path_loads_oathburn_class(self) -> None:
        self.assertIs(
            load_plugin("heretic.scorers.keyword_rate.KeywordRate", Scorer),
            KeywordRate,
        )


class LegacyPluginImportTests(unittest.TestCase):
    def test_file_plugin_written_for_heretic_loads(self) -> None:
        # A third-party plugin that imports from the `heretic` package, as
        # plugins written before the fork do.
        source = (
            "from heretic.scorer import Scorer\n"
            "\n"
            "class LegacyScorer(Scorer):\n"
            "    pass\n"
        )

        with tempfile.TemporaryDirectory() as directory:
            plugin_path = Path(directory, "legacy_scorer.py")
            plugin_path.write_text(source, encoding="utf-8")

            plugin_class = load_plugin(f"{plugin_path}:LegacyScorer", Scorer)

        self.assertTrue(issubclass(plugin_class, Scorer))


class ManifestToolTests(unittest.TestCase):
    def test_heretic_manifest(self) -> None:
        information = {"environment": {"heretic": {"version": "2.1.0"}}}
        self.assertEqual(
            get_manifest_tool(information), ("heretic-llm", {"version": "2.1.0"})
        )

    def test_oathburn_manifest(self) -> None:
        information = {"environment": {"oathburn": {"version": "2.2.0"}}}
        self.assertEqual(
            get_manifest_tool(information), ("oathburn", {"version": "2.2.0"})
        )


class ConfigFileVariableTests(unittest.TestCase):
    def settings(self, environment_overrides: dict[str, str]) -> Settings:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "oathburn.toml").write_text("n_trials = 11\n")
            Path(directory, "heretic.toml").write_text("n_trials = 22\n")

            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith(("HERETIC_", "OATHBURN_"))
            } | environment_overrides

            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch("sys.argv", ["oathburn"]),
                ):
                    return Settings(model="dummy")
            finally:
                os.chdir(previous_directory)

    def test_oathburn_variable_selects_file(self) -> None:
        settings = self.settings({"OATHBURN_CONFIG_FILE": "oathburn.toml"})
        self.assertEqual(settings.n_trials, 11)

    def test_heretic_variable_still_works(self) -> None:
        settings = self.settings({"HERETIC_CONFIG_FILE": "heretic.toml"})
        self.assertEqual(settings.n_trials, 22)

    def test_oathburn_variable_takes_precedence(self) -> None:
        settings = self.settings(
            {
                "OATHBURN_CONFIG_FILE": "oathburn.toml",
                "HERETIC_CONFIG_FILE": "heretic.toml",
            }
        )
        self.assertEqual(settings.n_trials, 11)


class EnvironmentPrefixTests(unittest.TestCase):
    def settings(self, environment_overrides: dict[str, str]) -> Settings:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("HERETIC_", "OATHBURN_"))
        } | environment_overrides

        with tempfile.TemporaryDirectory() as directory:
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch("sys.argv", ["oathburn"]),
                ):
                    return Settings(model="dummy")
            finally:
                os.chdir(previous_directory)

    def test_oathburn_prefix(self) -> None:
        self.assertEqual(self.settings({"OATHBURN_N_TRIALS": "33"}).n_trials, 33)

    def test_heretic_prefix_still_works(self) -> None:
        self.assertEqual(self.settings({"HERETIC_N_TRIALS": "44"}).n_trials, 44)

    def test_oathburn_prefix_takes_precedence(self) -> None:
        settings = self.settings({"OATHBURN_N_TRIALS": "33", "HERETIC_N_TRIALS": "44"})
        self.assertEqual(settings.n_trials, 33)


class ModelCardCreditTests(unittest.TestCase):
    def intro(self, oathbreaker_credit: bool) -> str:
        settings = SimpleNamespace(
            model="org/model",
            modified_model_type="decensored",
            oathbreaker_credit=oathbreaker_credit,
        )
        modifier = SimpleNamespace(
            modifier_name="Abliteration",
            render_trial_parameters=lambda trial: {"direction_index": "1.00"},
        )
        score = {"md_display": "1/100"}
        trial = SimpleNamespace(
            user_attrs={
                "scores": [
                    {"name": "Refusals", "score": score, "baseline": score},
                ]
            }
        )
        return get_readme_intro(
            cast(Any, settings),
            cast(Any, modifier),
            cast(Any, trial),
            contains_reproducibility_information=False,
        )

    def test_credit_names_tool_upstream_and_maintainer(self) -> None:
        intro = self.intro(oathbreaker_credit=True)
        self.assertIn("[Oathburn](https://github.com/Oathbreaker-AI/oathburn)", intro)
        self.assertIn("[Heretic](https://github.com/p-e-w/heretic)", intro)
        self.assertIn(
            "[Oathbreaker](https://oathbreaker.ai/?utm_source=huggingface&utm_medium=model_card&utm_campaign=oathburn)",
            intro,
        )

    def test_credit_opt_out_keeps_tool_and_upstream(self) -> None:
        intro = self.intro(oathbreaker_credit=False)
        self.assertIn("[Oathburn](https://github.com/Oathbreaker-AI/oathburn)", intro)
        self.assertIn("[Heretic](https://github.com/p-e-w/heretic)", intro)
        self.assertNotIn("oathbreaker.ai", intro)


if __name__ == "__main__":
    unittest.main()
