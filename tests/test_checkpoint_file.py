# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

import json
import os
import tempfile
import unittest

from optuna.study import create_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from oathburn.main import get_study_checkpoint_file


def create_legacy_study(path: str, model: str) -> None:
    lock = JournalFileOpenLock(path)
    storage = JournalStorage(JournalFileBackend(path, lock_obj=lock))
    study = create_study(storage=storage)
    study.set_user_attr("settings", json.dumps({"model": model}))


class StudyCheckpointFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint_dir = self.directory.name

    def test_colliding_models_get_distinct_files(self) -> None:
        # "user/repo" and "user.repo" sanitize to the same legacy name,
        # but must not share a study journal.
        path_a = get_study_checkpoint_file("user/repo", self.checkpoint_dir)
        path_b = get_study_checkpoint_file("user.repo", self.checkpoint_dir)

        self.assertNotEqual(path_a, path_b)
        self.assertEqual(os.path.dirname(path_a), self.checkpoint_dir)

    def test_same_model_gets_stable_file(self) -> None:
        path_a = get_study_checkpoint_file("user/repo", self.checkpoint_dir)
        path_b = get_study_checkpoint_file("user/repo", self.checkpoint_dir)

        self.assertEqual(path_a, path_b)

    def test_matching_legacy_journal_is_adopted(self) -> None:
        legacy_path = os.path.join(self.checkpoint_dir, "user--repo.jsonl")
        create_legacy_study(legacy_path, "user/repo")

        path = get_study_checkpoint_file("user/repo", self.checkpoint_dir)

        self.assertEqual(path, legacy_path)

    def test_foreign_legacy_journal_is_not_adopted(self) -> None:
        # A legacy journal that belongs to a different model (the very
        # collision this guards against) must be left alone.
        legacy_path = os.path.join(self.checkpoint_dir, "user--repo.jsonl")
        create_legacy_study(legacy_path, "user/repo")

        path = get_study_checkpoint_file("user.repo", self.checkpoint_dir)

        self.assertNotEqual(path, legacy_path)
        self.assertTrue(os.path.exists(legacy_path))


if __name__ == "__main__":
    unittest.main()
