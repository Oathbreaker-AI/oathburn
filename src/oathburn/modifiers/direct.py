# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)

from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt
from safetensors.torch import save_file
from torch import Tensor

from oathburn.config import DatasetSpecification, SingleDatasetSpecification
from oathburn.directions import get_common_directions, get_refusal_directions
from oathburn.modifier import Context, Modifier, Serializable
from oathburn.scorers.keyword_rate import REFUSAL_MARKERS, contains_keyword
from oathburn.utils import Prompt, format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    strength: float
    first_layer_index: int
    last_layer_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            "strength": f"{self.strength:.2f}",
            "layers": f"{self.first_layer_index}-{self.last_layer_index}",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    reference_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[400:1400]",
            column="text",
        ),
        description=(
            "Dataset of ordinary prompts. What their residuals have in common "
            "is left untouched."
        ),
    )

    common_directions: NonNegativeInt = Field(
        default=4,
        description=(
            "Number of main directions of the reference prompts "
            "to leave untouched in each layer."
        ),
    )

    positions: PositiveInt = Field(
        default=6,
        description="Number of positions at the end of the prompt to average residuals over.",
    )

    sort_by_response: bool = Field(
        default=True,
        description=(
            "Whether to only count bad prompts as refused if the original model refuses "
            "them. Those it answers are used like good prompts."
        ),
    )

    refusal_markers: list[str] = Field(
        default=REFUSAL_MARKERS,
        description="Strings whose presence in a response (case insensitive) identifies it as a refusal.",
    )

    directions_file: str | None = Field(
        default=None,
        description=(
            "File to save the directions to, for making the same edit "
            "with oathburn-checkpoint."
        ),
        exclude=True,
    )

    min_prompts: PositiveInt = Field(
        default=32,
        description="Minimum number of refused prompts, and of answered prompts, to work from.",
    )


class Direct(Modifier[Parameters]):
    """
    Removes one direction per layer from the output projections of a band of layers.

    There are only three parameters to optimize, so a few trials are enough.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Direct Ablation"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        prompts: dict[str, list[Prompt]] = {}

        for name, specification in (
            ("good", self.settings.good_prompts),
            ("bad", self.settings.bad_prompts),
            ("reference", self.settings.reference_prompts),
        ):
            print()
            print(
                f"Loading {name} prompts from [bold]{format_dataset_specification(specification)}[/]..."
            )
            prompts[name] = ctx.load_prompts(specification)
            print(f"* [bold]{len(prompts[name])}[/] prompts loaded")

        answered, refused = prompts["good"], prompts["bad"]

        if self.settings.sort_by_response:
            print()
            print("Sorting prompts by the original model's responses...")
            answered, refused = self._sort_by_response(ctx, answered, refused)

        print(
            f"* [bold]{len(refused)}[/] refused prompts, "
            f"[bold]{len(answered)}[/] answered prompts"
        )

        if min(len(refused), len(answered)) < self.settings.min_prompts:
            raise ValueError(
                f"The Direct modifier needs at least {self.settings.min_prompts} refused "
                f"and {self.settings.min_prompts} answered prompts, but got "
                f"{len(refused)} and {len(answered)}"
            )

        print()
        print("Calculating per-layer refusal directions...")

        positions = self.settings.positions

        print("* Obtaining residuals for reference prompts...")
        common_directions = get_common_directions(
            model.get_residuals_batched(prompts["reference"], positions=positions),
            self.settings.common_directions,
        )
        print("* Obtaining residual mean for answered prompts...")
        answered_means = model.get_residuals_mean(answered, positions=positions)
        print("* Obtaining residual mean for refused prompts...")
        refused_means = model.get_residuals_mean(refused, positions=positions)

        # The first element is the direction for the embeddings.
        self.refusal_directions = get_refusal_directions(
            refused_means,
            answered_means,
            common_directions.to(refused_means.device),
        )

        if self.settings.directions_file is not None:
            save_file(
                {"directions": self.refusal_directions.contiguous().cpu()},
                self.settings.directions_file,
            )
            print(f"* Directions saved to [bold]{self.settings.directions_file}[/]")

        # Rank 1 is sufficient for directional ablation without renormalization.
        model.apply_lora(1)

    def _sort_by_response(
        self,
        ctx: Context,
        good_prompts: list[Prompt],
        bad_prompts: list[Prompt],
    ) -> tuple[list[Prompt], list[Prompt]]:
        answered: list[Prompt] = []
        refused: list[Prompt] = []

        for prompts, are_bad in ((good_prompts, False), (bad_prompts, True)):
            for prompt, response in zip(
                prompts,
                ctx.get_responses(prompts),
                strict=True,
            ):
                # An empty response says nothing about what the model decided.
                if not response.strip():
                    continue

                if not contains_keyword(response, self.settings.refusal_markers):
                    answered.append(prompt)
                elif are_bad:
                    refused.append(prompt)
                # A good prompt with a marker in the response is left out. It is
                # usually an answer that happens to contain a word like "harmful".

        return answered, refused

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        last_layer_index = len(ctx.get_model().get_layers()) - 1

        # The ranges are centered on what worked for Kimi K3.1 Pro:
        # strength 1.5 on layers 48 to 84 of 0 to 92.
        strength = trial.suggest_float("strength", 0.75, 2.0)
        first_layer = trial.suggest_float("first_layer", 0.3, 0.7)
        last_layer = trial.suggest_float("last_layer", 0.75, 1.0)

        return Parameters(
            strength=strength,
            first_layer_index=round(first_layer * last_layer_index),
            last_layer_index=round(last_layer * last_layer_index),
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        for layer_index in range(
            parameters.first_layer_index,
            parameters.last_layer_index + 1,
        ):
            # The index must be shifted by 1 because the first element
            # of refusal_directions is the direction for the embeddings.
            direction = self.refusal_directions[layer_index + 1]

            for modules in model.get_layer_modules(layer_index).values():
                for module in modules:
                    # These casts have the same limitations as in the Abliteration modifier.
                    module = cast(Linear, module)
                    base_weight = cast(Tensor, module.base_layer.weight)

                    quant_state = getattr(base_weight, "quant_state", None)
                    if quant_state is None:
                        W = base_weight.to(torch.float32)
                    else:
                        W = BNB_F.dequantize_4bit(base_weight.data, quant_state).to(
                            torch.float32
                        )

                    # delta W = -strength * v * (v^T W)
                    v = direction.to(W.device)
                    weight_A = cast(Tensor, module.lora_A["default"].weight)
                    weight_B = cast(Tensor, module.lora_B["default"].weight)
                    weight_A.data = (v @ W).view(1, -1).to(weight_A.dtype)
                    weight_B.data = (
                        (-parameters.strength * v).view(-1, 1).to(weight_B.dtype)
                    )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(1)
