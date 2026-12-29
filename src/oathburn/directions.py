# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
"""
Refusal directions for the direct method.

The method is the one Moe Adham published for Kimi K3.1 Pro
(https://github.com/moeadham/kimi-k3.1-pro-abliterated, MIT License): the
difference between the mean activations of prompts the model refused and prompts
it answered, without what ordinary prompts have in common. This is an independent
implementation. All functions work layer by layer on (layer, component) tensors.
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def get_common_directions(residuals: Tensor, count: int) -> Tensor:
    """
    Get the main directions that the residuals of ordinary prompts have in common.

    The residuals are deliberately not centered, so the first direction is close to
    their mean.

    Args:
        residuals: The residuals, with shape (prompt, layer, component).
        count: The number of directions per layer.

    Returns:
        Orthonormal directions with shape (layer, direction, component).
    """
    if not 0 <= count <= min(residuals.shape[0], residuals.shape[2]):
        raise ValueError(
            f"cannot get {count} directions from {residuals.shape[0]} prompts "
            f"with {residuals.shape[2]} components"
        )

    layers = []

    for layer_residuals in residuals.unbind(dim=1):
        # The SVD is exact, so unlike with svd_lowrank, the result doesn't
        # depend on the state of the random number generator.
        _, _, Vh = torch.linalg.svd(
            layer_residuals.to(torch.float64),
            full_matrices=False,
        )
        layers.append(Vh[:count])

    return torch.stack(layers).to(torch.float32)


def get_refusal_directions(
    refused_means: Tensor,
    answered_means: Tensor,
    common_directions: Tensor,
) -> Tensor:
    """
    Get the unit direction per layer that separates refused from answered prompts.

    Args:
        refused_means: Mean residuals of refused prompts, shape (layer, component).
        answered_means: Mean residuals of answered prompts, same shape.
        common_directions: The result of `get_common_directions`.

    Returns:
        Unit directions with shape (layer, component), orthogonal to the common ones.
    """
    difference = (refused_means - answered_means).to(torch.float64)
    common = common_directions.to(torch.float64)

    # Twice, because a single pass leaves a remainder if the
    # difference lies almost entirely in the common directions.
    for _ in range(2):
        coefficients = torch.einsum("lkc,lc->lk", common, difference)
        difference = difference - torch.einsum("lkc,lk->lc", common, coefficients)

    return F.normalize(difference, p=2, dim=1).to(torch.float32)


def get_keep_vector(
    inputs: Tensor,
    keep_inputs: Tensor,
    keep_components: Tensor,
    regularization: float,
) -> Tensor:
    """
    Get a vector that protects some prompts from the ablation of a matrix.

    Ablating W with the direction v removes v^T W x from the output for every input
    x. This fits a vector u to be added back, so that u^T x is close to the mean of
    v^T W x for the inputs of prompts to keep and close to 0 for all others:
    W - strength * v * (v^T W - u^T). The change still has rank 1.

    Args:
        inputs: Inputs of the matrix for prompts the ablation is for, and for ordinary
            prompts, with shape (prompt, component).
        keep_inputs: Inputs for prompts to keep, same shape.
        keep_components: v^T W x for the prompts to keep, with shape (prompt). Fitting
            to the mean rather than to each prompt protects unseen prompts better.
        regularization: Strength of the ridge penalty, relative to the mean
            squared size of an input component.

    Returns:
        The vector u.
    """
    # Both groups count the same, whatever their sizes.
    X = torch.cat(
        [
            inputs.to(torch.float64) / len(inputs) ** 0.5,
            keep_inputs.to(torch.float64) / len(keep_inputs) ** 0.5,
        ]
    )
    y = torch.zeros(len(X), dtype=torch.float64, device=X.device)
    y[len(inputs) :] = (
        keep_components.to(torch.float64).mean() / len(keep_inputs) ** 0.5
    )

    # Ridge regression, solved for one unknown per prompt rather than per component,
    # because there are usually fewer prompts.
    kernel = X @ X.T
    penalty = regularization * kernel.trace() / X.shape[1]
    kernel.diagonal().add_(penalty.clamp(min=torch.finfo(torch.float64).tiny))

    return (X.T @ torch.linalg.solve(kernel, y)).to(torch.float32)
