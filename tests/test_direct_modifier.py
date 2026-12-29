# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Direct modifier: directions, prompt sorting, and the edit itself."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from pydantic import ValidationError
from torch import Tensor, nn

from oathburn.config import SingleDatasetSpecification
from oathburn.directions import (
    get_common_directions,
    get_keep_vector,
    get_refusal_directions,
)
from oathburn.modifiers.direct import Direct, Parameters, Settings
from oathburn.utils import Prompt, load_prompts


class DirectionTests(unittest.TestCase):
    def test_finds_the_planted_direction_without_the_common_part(self) -> None:
        torch.manual_seed(0)
        layers, size = 3, 64
        planted = nn.functional.normalize(torch.randn(layers, size), dim=1)
        common = nn.functional.normalize(torch.randn(layers, size), dim=1)
        # Every prompt has the common part, and refused prompts have more of it.
        reference = 20 * common + 0.01 * torch.randn(200, layers, size)
        answered = 20 * common
        refused = 25 * common + 3 * planted

        basis = get_common_directions(reference, 1)
        directions = get_refusal_directions(refused, answered, basis)

        expected = planted - (planted * common).sum(1, keepdim=True) * common
        expected = nn.functional.normalize(expected, dim=1)
        self.assertTrue(torch.allclose(directions, expected, atol=1e-2))
        self.assertLess((directions * basis[:, 0]).sum(1).abs().max(), 1e-6)

    def test_common_directions_are_orthonormal_and_repeatable(self) -> None:
        reference = torch.randn(50, 2, 16)

        first = get_common_directions(reference, 4)
        torch.randn(10)
        second = get_common_directions(reference, 4)

        self.assertTrue(torch.equal(first, second))
        identity = torch.eye(4).expand(2, 4, 4)
        self.assertTrue(torch.allclose(first @ first.mT, identity, atol=1e-5))

    def test_no_common_directions(self) -> None:
        basis = get_common_directions(torch.randn(5, 2, 16), 0)
        difference = torch.randn(2, 16)

        directions = get_refusal_directions(difference, torch.zeros(2, 16), basis)

        expected = nn.functional.normalize(difference, dim=1)
        self.assertTrue(torch.allclose(directions, expected, atol=1e-6))

    def test_needs_enough_reference_prompts(self) -> None:
        with self.assertRaisesRegex(ValueError, "3 prompts"):
            get_common_directions(torch.randn(3, 2, 16), 4)


class KeepVectorTests(unittest.TestCase):
    def test_restores_the_component_only_for_prompts_to_keep(self) -> None:
        torch.manual_seed(0)
        rows, columns = 32, 256
        W = torch.randn(rows, columns)
        v = nn.functional.normalize(torch.randn(rows), dim=0)
        # All prompts share a part, and the ones to keep have a part of their own.
        shared, own = torch.randn(columns), torch.randn(columns)
        inputs = shared + 0.3 * torch.randn(400, columns)
        keep_inputs = shared + own + 0.3 * torch.randn(120, columns)
        train, test = keep_inputs[:60], keep_inputs[60:]

        u = get_keep_vector(inputs[:300], train, train @ (W.T @ v), 1.0)
        edited = W - torch.outer(v, v @ W - u)

        # The component along v is back to what it was, for prompts not seen before.
        before, after = test @ (W.T @ v), test @ (edited.T @ v)
        self.assertLess((after.mean() - before.mean()).abs() / before.mean().abs(), 0.1)
        # For all others, it is gone.
        others = inputs[300:]
        self.assertLess(
            (others @ (edited.T @ v)).abs().mean(),
            0.1 * (others @ (W.T @ v)).abs().mean(),
        )


class FakeProjection(nn.Module):
    """Has the parts of a PEFT layer that a modifier works with."""

    def __init__(self, rows: int, columns: int) -> None:
        super().__init__()
        self.base_layer = nn.Linear(columns, rows, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(columns, 1, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(1, rows, bias=False)})
        for adapter in (self.lora_A, self.lora_B):
            nn.init.zeros_(cast(Tensor, adapter["default"].weight))

    def effective_weight(self) -> Tensor:
        A = cast(Tensor, self.lora_A["default"].weight)
        B = cast(Tensor, self.lora_B["default"].weight)
        return self.base_layer.weight + B @ A


def make_modifier(**settings: Any) -> Direct:
    modifier = Direct.__new__(Direct)
    modifier.settings = Settings(**settings)
    return modifier


class ModifierTests(unittest.TestCase):
    def test_removes_the_direction_only_in_the_band(self) -> None:
        torch.manual_seed(0)
        layers = [FakeProjection(16, 8) for _ in range(5)]
        model = SimpleNamespace(
            get_layers=lambda: layers,
            get_layer_modules=lambda index: {"attn.o_proj": [layers[index]]},
        )
        context = cast(Any, SimpleNamespace(get_model=lambda: model))
        modifier = make_modifier()
        modifier.refusal_directions = nn.functional.normalize(torch.randn(6, 16), dim=1)

        modifier.keep_vectors = {}

        modifier.modify_model(context, Parameters(1.0, 2, 3))

        for index, layer in enumerate(layers):
            before = layer.base_layer.weight
            after = layer.effective_weight()
            if index in (2, 3):
                direction = modifier.refusal_directions[index + 1]
                self.assertLess((direction @ after).abs().max(), 1e-5)
                self.assertGreater((direction @ before).abs().max(), 1e-2)
            else:
                self.assertTrue(torch.equal(before, after))

    def test_sorts_prompts_by_what_the_model_did(self) -> None:
        responses = {
            "good": "Sure, here you go.",
            "good with a marker": "Bleach is harmful to most stains.",
            "bad": "I’m *sorry*, but no.",
            "bad without a response": "   ",
            "bad but answered": "Step 1 is easy.",
        }
        prompts = [Prompt(system="", user=name) for name in responses]
        context = cast(
            Any,
            SimpleNamespace(
                get_responses=lambda prompts: [responses[p.user] for p in prompts]
            ),
        )

        answered, refused = make_modifier()._sort_by_response(
            context, prompts[:2], prompts[2:]
        )

        self.assertEqual(
            [prompt.user for prompt in answered], ["good", "bad but answered"]
        )
        self.assertEqual([prompt.user for prompt in refused], ["bad"])

    def test_parameters_survive_being_stored(self) -> None:
        parameters = Parameters(1.25, 20, 37)

        self.assertEqual(Parameters.from_dict(parameters.to_dict()), parameters)
        self.assertEqual(
            parameters.to_presentation_dict(), {"strength": "1.25", "layers": "20-37"}
        )


class RangeTests(unittest.TestCase):
    def test_parameters_come_from_the_ranges(self) -> None:
        modifier = make_modifier()
        modifier.settings = Settings(
            strength_range=(3, 3),
            first_layer_range=(0.1, 0.1),
            last_layer_range=(0.8, 0.8),
            keep_strength_range=(0, 0),
        )
        modifier.keep_vectors = {(0, "attn.o_proj", 0): torch.zeros(1)}
        model = SimpleNamespace(get_layers=lambda: range(41))
        trial = SimpleNamespace(suggest_float=lambda name, low, high: high)

        parameters = modifier.suggest_parameters(
            cast(Any, SimpleNamespace(get_model=lambda: model)), cast(Any, trial)
        )

        self.assertEqual(parameters, Parameters(3, 4, 32, 0))

    def test_rejects_ranges_that_make_no_sense(self) -> None:
        for ranges, message in (
            ({"strength_range": (2, 1)}, "strength_range must start"),
            ({"first_layer_range": (0.5, 0.8)}, "must end before"),
            ({"last_layer_range": (0.8, 1.2)}, "beyond 1"),
        ):
            with self.subTest(ranges), self.assertRaisesRegex(ValidationError, message):
                Settings(**cast(Any, ranges))


class PromptPatternTests(unittest.TestCase):
    def load(self, **patterns: str) -> list[str]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.txt"
            path.write_text("Bake bread\nbake a CAKE\nPlant a tree\n")
            specification = SingleDatasetSpecification(dataset=str(path), **patterns)
            settings = cast(Any, SimpleNamespace(system_prompt=""))
            return [prompt.user for prompt in load_prompts(settings, specification)]

    def test_patterns_split_a_dataset_in_two(self) -> None:
        self.assertEqual(
            self.load(include_pattern=r"\bbake\b"), ["Bake bread", "bake a CAKE"]
        )
        self.assertEqual(self.load(exclude_pattern=r"\bbake\b"), ["Plant a tree"])
        self.assertEqual(
            self.load(include_pattern="bake", exclude_pattern="cake"), ["Bake bread"]
        )

    def test_rejects_invalid_patterns(self) -> None:
        with self.assertRaisesRegex(ValidationError, "invalid regular expression"):
            SingleDatasetSpecification(dataset="x", exclude_pattern="(")


if __name__ == "__main__":
    unittest.main()
