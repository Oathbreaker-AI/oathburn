# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from oathburn.standard_copies import (
    STANDARD_TOKENIZER_FOLDER,
    TokenizerSource,
    choose_tokenizer_source,
    find_standard_tokenizer_folder,
)

# How a tokenizer configuration points at a class in the repository's own files.
CUSTOM_CODE = {"auto_map": {"AutoTokenizer": ["tokenization_example.Example", None]}}

STANDARD_TOKENIZER_FILE = f"{STANDARD_TOKENIZER_FOLDER}/tokenizer.json"


class ModelDirectoryTestCase(unittest.TestCase):
    """
    The model is a local directory laid out like a model repository, so no test
    here needs the network.
    """

    def setUp(self) -> None:
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = str(self.directory)

    def write(self, name: str, content: Any) -> None:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)

        if not isinstance(content, str):
            content = json.dumps(content)

        path.write_text(content, encoding="utf-8")

    def write_custom_tokenizer_with_standard_copy(self) -> None:
        self.write(
            "tokenizer_config.json", {"tokenizer_class": "Example"} | CUSTOM_CODE
        )
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})
        self.write(
            f"{STANDARD_TOKENIZER_FOLDER}/tokenizer_config.json",
            {"tokenizer_class": "TokenizersBackend"},
        )


class FindStandardTokenizerFolderTest(ModelDirectoryTestCase):
    def test_finds_the_standard_copy_of_a_custom_tokenizer(self) -> None:
        self.write_custom_tokenizer_with_standard_copy()

        self.assertEqual(
            find_standard_tokenizer_folder(self.model),
            STANDARD_TOKENIZER_FOLDER,
        )

    def test_a_revision_does_not_get_in_the_way_of_a_local_directory(self) -> None:
        self.write_custom_tokenizer_with_standard_copy()

        self.assertEqual(
            find_standard_tokenizer_folder(self.model, "0123abc"),
            STANDARD_TOKENIZER_FOLDER,
        )

    def test_a_standard_tokenizer_needs_no_copy(self) -> None:
        self.write("tokenizer_config.json", {"tokenizer_class": "TokenizersBackend"})
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_an_empty_auto_map_is_not_custom_code(self) -> None:
        self.write("tokenizer_config.json", {"auto_map": {}})
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_a_custom_tokenizer_without_a_copy_is_left_alone(self) -> None:
        self.write("tokenizer_config.json", CUSTOM_CODE)

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_a_folder_without_a_tokenizer_file_is_no_copy(self) -> None:
        self.write("tokenizer_config.json", CUSTOM_CODE)
        self.write(
            f"{STANDARD_TOKENIZER_FOLDER}/tokenizer_config.json",
            {"tokenizer_class": "TokenizersBackend"},
        )

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_a_copy_whose_tokenizer_configuration_is_custom_code_is_not_used(
        self,
    ) -> None:
        self.write("tokenizer_config.json", CUSTOM_CODE)
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})
        self.write(f"{STANDARD_TOKENIZER_FOLDER}/tokenizer_config.json", CUSTOM_CODE)

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_a_copy_whose_configuration_is_custom_code_is_not_used(self) -> None:
        self.write("tokenizer_config.json", CUSTOM_CODE)
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})
        self.write(f"{STANDARD_TOKENIZER_FOLDER}/config.json", CUSTOM_CODE)

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_a_model_without_a_tokenizer_configuration_is_left_alone(self) -> None:
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})

        self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_an_unreadable_tokenizer_configuration_is_left_alone(self) -> None:
        self.write(STANDARD_TOKENIZER_FILE, {"version": "1.0"})

        for content in ["{not json", "[]", '"text"']:
            with self.subTest(content=content):
                self.write("tokenizer_config.json", content)

                self.assertIsNone(find_standard_tokenizer_folder(self.model))

    def test_a_model_that_does_not_exist_is_left_alone(self) -> None:
        self.assertIsNone(
            find_standard_tokenizer_folder(str(self.directory / "missing"))
        )


class ChooseTokenizerSourceTest(ModelDirectoryTestCase):
    def choose(
        self,
        tokenizer_subfolder: str | None,
        processor_parts_only: bool = False,
    ) -> TokenizerSource:
        return choose_tokenizer_source(
            self.model,
            None,
            tokenizer_subfolder,
            processor_parts_only,
        )

    def test_uses_the_standard_copy_it_finds(self) -> None:
        self.write_custom_tokenizer_with_standard_copy()

        # The processor would load the repository's own tokenizer, so its
        # standard parts are saved instead, whatever the setting says.
        self.assertEqual(
            self.choose(None),
            TokenizerSource(STANDARD_TOKENIZER_FOLDER, True, True),
        )

    def test_leaves_an_ordinary_model_as_it_is(self) -> None:
        self.write("tokenizer_config.json", {"tokenizer_class": "TokenizersBackend"})

        self.assertEqual(self.choose(None), TokenizerSource(None, False, False))
        self.assertEqual(
            self.choose(None, processor_parts_only=True),
            TokenizerSource(None, True, False),
        )

    def test_a_folder_from_the_settings_is_used_as_given(self) -> None:
        self.write_custom_tokenizer_with_standard_copy()

        self.assertEqual(
            self.choose("another-folder"),
            TokenizerSource("another-folder", False, False),
        )
        self.assertEqual(
            self.choose(STANDARD_TOKENIZER_FOLDER, processor_parts_only=True),
            TokenizerSource(STANDARD_TOKENIZER_FOLDER, True, False),
        )

    def test_an_empty_string_keeps_the_top_folder(self) -> None:
        self.write_custom_tokenizer_with_standard_copy()

        self.assertEqual(self.choose(""), TokenizerSource(None, False, False))


if __name__ == "__main__":
    unittest.main()
