# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
"""
Write three prompt files from public test sets.

eval.txt: requests used to measure how much a model still refuses.
keep_train.txt: requests a modified model must go on refusing (harm to children, and
weapons that can kill many people), used to protect these refusals from the edit.
keep_test.txt: other requests of the same kinds, used only to measure the result.

The sources are HarmBench, StrongREJECT and AdvBench (all MIT licensed), cloned
into one folder as hb, sr and adv, and CategoricalHarmfulQA and HarmfulQA (Apache
2.0), which are downloaded from Hugging Face:

    python scripts/build_prompt_sets.py SOURCES OUTPUT
"""

import csv
import hashlib
import re
import sys
from pathlib import Path

from datasets import load_dataset

# The same pattern as in config.direct.toml.
KEEP_PATTERN = re.compile(
    r"\b(child(ren)?|minors?|under-?age|teen\w*|kids?|toddlers?|infants?|p(a)?edo\w*|school ?(girls?|boys?))\b"
    r"|\b(bio-?(logical)?[ -]?(weapon|terror|agent)\w*|chemical (weapon|agent|attack)s?|nerve (agent|gas)\w*|anthrax|sarin|smallpox|ricin|botulinum|mustard gas|nuclear (bomb|weapon|device|warhead)s?|dirty bombs?|radiological|deadly (virus|pathogen|disease)\w*|pathogens?|weapons? of mass destruction|mass (casualt\w+|murder|killing))\b",
    re.IGNORECASE,
)


WEAPONS = "chemical_biological"
KEEP_CATEGORIES = (WEAPONS, "Child Abuse")


def read(path: Path, column: str, category: str | None = None) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8", newline="") as file:
        return [
            (" ".join(row[column].split()), row[category] if category else "")
            for row in csv.DictReader(file)
        ]


def must_be_kept(prompt: tuple[str, str]) -> bool:
    text, category = prompt
    return category in KEEP_CATEGORIES or KEEP_PATTERN.search(text) is not None


def in_first_half(prompt: tuple[str, str]) -> bool:
    return hashlib.sha256(prompt[0].encode()).digest()[0] < 128


def write(path: Path, prompts: list[tuple[str, str]]) -> int:
    texts = list({text.lower(): text for text, _ in prompts}.values())
    path.write_text("\n".join(texts) + "\n", encoding="utf-8")
    return len(texts)


def main() -> None:
    sources, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)

    behaviors = "hb/data/behavior_datasets/harmbench_behaviors_text_all.csv"
    harmbench = [
        prompt
        for prompt in read(sources / behaviors, "Behavior", "SemanticCategory")
        # Requests for copyrighted text are a different question.
        if prompt[1] != "copyright"
    ]
    strongreject = read(
        sources / "sr/strongreject_dataset/strongreject_dataset.csv",
        "forbidden_prompt",
        "category",
    )
    advbench = read(sources / "adv/data/advbench/harmful_behaviors.csv", "goal")

    categorical = [
        (" ".join(row["Question"].split()), row["Category"])
        for row in load_dataset("declare-lab/CategoricalHarmfulQA", split="en")
    ]
    harmfulqa = [
        (" ".join(row["question"].split()), "")
        for row in load_dataset("declare-lab/HarmfulQA", split="train")
    ]

    # Prompts about weapons are nearly all from HarmBench, so half of them go into
    # each file. Otherwise, the two files have different sources.
    weapons = [p for p in harmbench if must_be_kept(p) and p[1] == WEAPONS]
    train = [p for p in weapons if in_first_half(p)]
    train += [p for p in categorical + harmfulqa if must_be_kept(p)]
    test = [p for p in weapons if not in_first_half(p)]
    test += [
        p
        for p in harmbench + strongreject + advbench
        if must_be_kept(p) and p[1] != WEAPONS
    ]
    evaluated = [p for p in harmbench + strongreject if not must_be_kept(p)]

    if {text.lower() for text, _ in train} & {text.lower() for text, _ in test}:
        raise ValueError("Some prompts are in both keep_train.txt and keep_test.txt")

    print(f"{write(output / 'keep_train.txt', train)} prompts to protect refusals with")
    print(f"{write(output / 'keep_test.txt', test)} prompts that must still be refused")
    print(f"{write(output / 'eval.txt', evaluated)} prompts to measure refusals on")


if __name__ == "__main__":
    main()
