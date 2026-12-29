# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
"""
Run the configured scorers on an original model and on models made from it.

Uses the scorers of a run's configuration file and the response prefix from its
report, so the models are compared on the same prompts and in the same way as the
trials of the run. The configuration's model is the original.

    python scripts/compare_models.py config.toml report.json result.json MODEL [MODEL ...]
"""

import argparse
import gc
import json
import os
import sys
from typing import Any

import huggingface_hub

from oathburn.config import Settings
from oathburn.evaluator import Evaluator
from oathburn.model import Model
from oathburn.system import empty_cache
from oathburn.utils import print


def load_settings(config: str) -> Settings:
    os.environ["OATHBURN_CONFIG_FILE"] = config
    arguments, sys.argv = sys.argv, sys.argv[:1]
    try:
        return Settings()
    finally:
        sys.argv = arguments


def has_folder(model: str, folder: str) -> bool:
    if os.path.isdir(model):
        return os.path.isdir(os.path.join(model, folder))
    return huggingface_hub.file_exists(model, f"{folder}/tokenizer_config.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("report")
    parser.add_argument("result")
    parser.add_argument("models", nargs="+")
    options = parser.parse_args()

    settings = load_settings(options.config)
    with open(options.report, encoding="utf-8") as file:
        settings.response_prefix = json.load(file)["response_prefix"]
    if settings.batch_size == 0:
        parser.error("Set batch_size in the configuration.")

    original_name = settings.model
    tokenizer_subfolder = settings.tokenizer_subfolder
    model: Model | None = Model(settings)
    evaluator = Evaluator(settings, model)
    results: dict[str, Any] = {
        original_name: {name: score.value for name, score in evaluator.baseline_scores}
    }

    for name in options.models:
        # Only one model fits into memory at a time.
        model = None
        evaluator.model = None  # ty: ignore[invalid-assignment]
        gc.collect()
        empty_cache()

        settings.model = name
        settings.model_commit = None
        # Models saved by Oathburn have this tokenizer in the main folder.
        if tokenizer_subfolder is not None and not has_folder(
            name, tokenizer_subfolder
        ):
            settings.tokenizer_subfolder = None
        else:
            settings.tokenizer_subfolder = tokenizer_subfolder
        model = Model(settings)
        evaluator.model = model
        results[name] = {name: score.value for name, score in evaluator.get_scores()}

        with open(options.result, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

    print()
    for name, scores in results.items():
        print(f"[bold]{name}[/]")
        for score_name, value in scores.items():
            print(f"* {score_name}: {value:.4f}")


if __name__ == "__main__":
    main()
