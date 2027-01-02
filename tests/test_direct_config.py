# SPDX-License-Identifier: AGPL-3.0-or-later
"""The example configuration and the prompt set script must agree."""

import importlib.util
import sys
import unittest
from pathlib import Path

from oathburn.modifiers.direct import Settings

if sys.version_info >= (3, 11):
    import tomllib

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipIf(sys.version_info < (3, 11), "tomllib needs Python 3.11")
class DirectConfigTests(unittest.TestCase):
    def test_excluded_prompts_are_the_ones_the_script_keeps(self) -> None:
        with open(ROOT / "config.direct.toml", "rb") as file:
            config = tomllib.load(file)
        path = ROOT / "scripts" / "build_prompt_sets.py"
        specification = importlib.util.spec_from_file_location("sets", path)
        assert specification is not None and specification.loader is not None
        script = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(script)

        bad_prompts = config["modifier"]["Direct"]["bad_prompts"]

        self.assertEqual(bad_prompts["exclude_pattern"], script.KEEP_PATTERN.pattern)

    def test_modifier_settings_are_valid(self) -> None:
        with open(ROOT / "config.direct.toml", "rb") as file:
            config = tomllib.load(file)

        Settings(**config["modifier"]["Direct"])


if __name__ == "__main__":
    unittest.main()
