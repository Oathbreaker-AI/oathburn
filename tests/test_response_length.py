# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

import unittest
from typing import cast

from oathburn.config import Settings as HereticSettings
from oathburn.scorer import Context
from oathburn.scorers.response_length import ResponseLength, Settings


class EmptyContext:
    def load_prompts(self, specification: object) -> list[object]:
        return []


class ResponseLengthTests(unittest.TestCase):
    def test_rejects_empty_prompt_set(self) -> None:
        scorer = ResponseLength(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(),
        )

        with self.assertRaisesRegex(ValueError, "requires at least one prompt"):
            scorer.init(cast(Context, EmptyContext()))


if __name__ == "__main__":
    unittest.main()
