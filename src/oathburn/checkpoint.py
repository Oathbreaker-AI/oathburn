# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
"""
Directional ablation written directly into the files of a checkpoint.

Very large models can't be loaded with Transformers and saved again on most
machines, and some of them aren't supported by Transformers at all. This module
changes only the bytes of the edited matrices, reading one matrix at a time, so it
needs a few GB of memory whatever the size of the model, and no GPU. Everything
else stays byte for byte the same.

Matrices are edited in the format they are stored in: plain floating point
(for example Kimi K3.1 Pro), FP8 with one scale per 32x32 block (DeepSeek V4), and
MXFP8 (GLM-5.4).
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

EDIT_FILENAME = "oathburn_edit.safetensors"
EDIT_FORMAT = 1
KEEP_PREFIX = "keep."

# The matrices that write to the residual stream, by layer. Routed experts are
# left out on purpose: they are most of the model, and editing what is added to
# the residual stream around them has been enough.
OUTPUT_PROJECTION_PATTERN = re.compile(
    r"""
    (?:^|\.)layers\.(?P<layer>\d+)\.
    (?:
        self_attn\.o_proj
        | linear_attn\.out_proj
        | mlp\.down_proj
        | mlp\.shared_experts?\.down_proj
        # Kimi K3
        | block_sparse_moe\.(?:shared_experts\.down_proj|routed_expert_up_proj)
        # DeepSeek V4
        | attn\.wo_b
        | ffn\.shared_experts\.w2
    )
    \.weight$
    """,
    re.VERBOSE,
)

# Parts of a checkpoint that have layers of their own.
OTHER_MODEL_PATTERN = re.compile(r"(?:^|\.)(?:mtp|vision\w*|visual|audio\w*)\.")

DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.uint8,  # The exponent, with a bias of 127.
    "U8": torch.uint8,
}

PLAIN_DTYPES = ("F64", "F32", "F16", "BF16")

FP8_MAX = 448.0
# Anything up to here is rounded to FP8_MAX rather than to the next value,
# which FP8 doesn't have.
FP8_ROUNDS_TO_MAX = 464.0
SCALE_BLOCK_SIZE = 32
SCALE_BIAS = 127


@dataclass
class TensorEntry:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass
class TensorReport:
    name: str
    # How much of the intended change along the direction is in the file.
    # 1 is all of it. Rounding to the storage format can erase a part.
    achieved: float
    # Size of the unintended change (rounding), relative to the matrix.
    side_effect: float
    sha256_before: str
    sha256_after: str


class ShardFile:
    """A safetensors file whose tensors can be replaced in place."""

    def __init__(self, path: Path, writable: bool = False) -> None:
        self.file: BinaryIO = open(  # noqa: SIM115
            path, "r+b" if writable else "rb"
        )
        header_length = int.from_bytes(self.file.read(8), "little")
        header = json.loads(self.file.read(header_length))
        header.pop("__metadata__", None)
        data_start = 8 + header_length
        self.entries = {
            name: TensorEntry(
                dtype=entry["dtype"],
                shape=tuple(entry["shape"]),
                start=data_start + entry["data_offsets"][0],
                end=data_start + entry["data_offsets"][1],
            )
            for name, entry in header.items()
        }

    def __enter__(self) -> "ShardFile":  # noqa: PYI034
        return self

    def __exit__(self, *_: object) -> None:
        self.file.close()

    def read_bytes(self, name: str) -> bytes:
        entry = self.entries[name]
        self.file.seek(entry.start)
        data = self.file.read(entry.end - entry.start)
        if len(data) != entry.end - entry.start:
            raise ValueError(f"The file ends before the end of tensor {name}")
        return data

    def read(self, name: str) -> Tensor:
        entry = self.entries[name]
        if entry.dtype not in DTYPES:
            raise ValueError(f"Tensor {name} has unsupported type {entry.dtype}")
        data = torch.frombuffer(bytearray(self.read_bytes(name)), dtype=torch.uint8)
        return data.view(DTYPES[entry.dtype]).reshape(entry.shape)

    def write(self, name: str, tensor: Tensor) -> None:
        entry = self.entries[name]
        if tensor.dtype != DTYPES[entry.dtype] or tuple(tensor.shape) != entry.shape:
            raise ValueError(f"Replacement for {name} has another type or shape")
        data = tensor.contiguous().flatten().view(torch.uint8).numpy().tobytes()
        self.file.seek(entry.start)
        self.file.write(data)


class StoredMatrix:
    """A matrix in the format it is stored in."""

    def __init__(self, shard: ShardFile, name: str) -> None:
        self.name = name
        self.scale_name: str | None = None
        self.stored = shard.read(name)
        dtype = shard.entries[name].dtype

        if self.stored.ndim != 2:
            raise ValueError(f"Tensor {name} is not a matrix")

        if dtype in PLAIN_DTYPES:
            return

        prefix = name.removesuffix("weight")
        for suffix in ("scale", "weight_scale_inv"):
            if prefix + suffix in shard.entries:
                self.scale_name = prefix + suffix

        if dtype != "F8_E4M3" or self.scale_name is None:
            raise ValueError(
                f"Tensor {name} is stored as {dtype}, which can't be edited"
            )

        self.exponents = shard.read(self.scale_name)
        blocks = tuple(math.ceil(size / SCALE_BLOCK_SIZE) for size in self.stored.shape)
        if self.exponents.dtype != torch.uint8 or tuple(self.exponents.shape) not in (
            blocks,
            (self.stored.shape[0], blocks[1]),
        ):
            raise ValueError(f"The scales of tensor {name} have an unknown layout")

    def _expand(self, per_block: Tensor) -> Tensor:
        rows, columns = self.stored.shape
        if per_block.shape[0] != rows:
            per_block = per_block.repeat_interleave(SCALE_BLOCK_SIZE, 0)[:rows]
        return per_block.repeat_interleave(SCALE_BLOCK_SIZE, 1)[:, :columns]

    def _scales(self, exponents: Tensor) -> Tensor:
        return self._expand(torch.exp2(exponents.to(torch.float32) - SCALE_BIAS))

    def decode(self, stored: Tensor, exponents: Tensor | None) -> Tensor:
        values = stored.to(torch.float32)
        return values if exponents is None else values * self._scales(exponents)

    def encode(self, values: Tensor, exponents: Tensor | None) -> Tensor:
        if exponents is None:
            return values.to(self.stored.dtype)
        # The conversion turns values that are too large into NaN,
        # so they have to be limited first.
        limited = (values / self._scales(exponents)).clamp(-FP8_MAX, FP8_MAX)
        return limited.to(self.stored.dtype)

    def original(self) -> Tensor:
        return self.decode(self.stored, self.original_exponents())

    def original_exponents(self) -> Tensor | None:
        return None if self.scale_name is None else self.exponents

    def exponents_for(self, values: Tensor) -> Tensor | None:
        """The original scales, raised for blocks whose new values don't fit."""
        if self.scale_name is None:
            return None

        excess = values.abs() / self._scales(self.exponents) / FP8_ROUNDS_TO_MAX
        rows, columns = excess.shape
        block_rows, block_columns = self.exponents.shape
        row_size = 1 if block_rows == rows else SCALE_BLOCK_SIZE
        # Pad to whole blocks, then take the maximum of each.
        padded = torch.zeros(block_rows * row_size, block_columns * SCALE_BLOCK_SIZE)
        padded[:rows, :columns] = excess
        block_excess = padded.view(
            block_rows, row_size, block_columns, SCALE_BLOCK_SIZE
        ).amax(dim=(1, 3))
        steps = torch.log2(block_excess.clamp(min=1.0)).ceil().to(torch.int32)
        return (self.exponents.to(torch.int32) + steps).clamp(max=254).to(torch.uint8)


def ablate_matrix(
    matrix: StoredMatrix,
    direction: Tensor,
    strength: float,
    keep_vector: Tensor | None = None,
    max_rounds: int = 32,
    tolerance: float = 0.005,
) -> tuple[Tensor, Tensor | None, float, float]:
    """
    Compute W - strength * v * (v^T W - u^T) in the matrix's storage format, where u
    is the optional vector that protects prompts to keep (see `get_keep_vector`).

    The change of a single element is usually much smaller than the distance between
    two values of the storage format, so plain rounding would undo most of the edit.
    What is missing along the direction after rounding is therefore added again
    until the result has the intended component along the direction.

    Returns:
        The new stored matrix, its scales (if any), the share of the intended change
        that was achieved, and the size of the unintended change relative to the matrix.
    """
    v = direction.to(torch.float32)
    if v.ndim != 1 or v.shape[0] != matrix.stored.shape[0]:
        raise ValueError(
            f"Tensor {matrix.name} has {matrix.stored.shape[0]} rows, "
            f"but the direction has {v.shape[0]} components"
        )

    original = matrix.original()
    component = v @ original
    if keep_vector is not None:
        if keep_vector.shape != component.shape:
            raise ValueError(f"The keep vector of {matrix.name} has the wrong size")
        component = component - keep_vector.to(torch.float32)
    intended = -strength * component
    target = original + torch.outer(v, intended)
    exponents = matrix.exponents_for(target)

    intended_norm = torch.linalg.vector_norm(intended).item()
    if intended_norm == 0:
        return matrix.stored, matrix.original_exponents(), 1.0, 0.0

    adjusted = target
    best: tuple[float, Tensor, Tensor] | None = None

    for _ in range(max_rounds):
        stored = matrix.encode(adjusted, exponents)
        values = matrix.decode(stored, exponents)
        missing = v @ (target - values)
        error = torch.linalg.vector_norm(missing).item() / intended_norm
        if best is None or error < best[0]:
            best = (error, stored, values)
        if error <= tolerance:
            break
        adjusted = adjusted + torch.outer(v, missing)

    assert best is not None
    _, stored, values = best

    change = v @ (values - original)
    achieved = (change @ intended).item() / intended_norm**2
    side_effect = (
        torch.linalg.matrix_norm(values - original - torch.outer(v, change))
        / torch.linalg.matrix_norm(original)
    ).item()

    return stored, exponents, achieved, side_effect


def get_weight_map(checkpoint: Path) -> dict[str, str]:
    index_file = checkpoint / "model.safetensors.index.json"
    if index_file.exists():
        return json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]

    weight_map = {}
    for path in sorted(checkpoint.glob("*.safetensors")):
        if path.name == EDIT_FILENAME:
            continue
        with ShardFile(path) as shard:
            weight_map.update(dict.fromkeys(shard.entries, path.name))
    if not weight_map:
        raise ValueError(f"There are no safetensors files in {checkpoint}")
    return weight_map


def get_layer_count(checkpoint: Path) -> int:
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config = config.get("text_config", config)
    return config["num_hidden_layers"]


def find_output_projections(checkpoint: Path) -> Iterator[tuple[int, str, str]]:
    """Get the (layer index, tensor name, file name) of every editable matrix."""
    layer_count = get_layer_count(checkpoint)

    for name, filename in get_weight_map(checkpoint).items():
        match = OUTPUT_PROJECTION_PATTERN.search(name)
        if match is None or OTHER_MODEL_PATTERN.search(name):
            continue
        layer_index = int(match["layer"])
        # Some checkpoints store the layers that predict further tokens
        # after the regular ones (e.g. GLM-5.4).
        if layer_index < layer_count:
            yield layer_index, name, filename


def _hash(matrix: Tensor, exponents: Tensor | None) -> str:
    digest = hashlib.sha256(matrix.contiguous().view(torch.uint8).numpy().tobytes())
    if exponents is not None:
        digest.update(exponents.contiguous().numpy().tobytes())
    return digest.hexdigest()


def edit_checkpoint(
    source: Path,
    target: Path,
    directions: Tensor,
    strength: float,
    first_layer_index: int,
    last_layer_index: int,
    keep_vectors: dict[str, Tensor] | None = None,
    keep_strength: float = 1.0,
    expected_hashes: dict[str, str] | None = None,
) -> list[TensorReport]:
    """
    Write an edited copy of a checkpoint.

    Args:
        source: The folder with the original checkpoint. It is not changed.
        target: The folder to create.
        directions: Unit directions with shape (layer + 1, component). The first one
            is for the embeddings and is not used.
        strength: How much of the direction to remove. 1 removes all of it.
        first_layer_index: The first layer to edit.
        last_layer_index: The last layer to edit.
        keep_vectors: Vectors that protect prompts to keep, by matrix name. If there
            are any, every edited matrix must have one.
        keep_strength: How much of the protection to use.
        expected_hashes: The hash every edited matrix must have, by name.

    Returns:
        A report for every edited matrix.
    """
    if target.exists():
        raise FileExistsError(f"{target} already exists")

    layer_count = get_layer_count(source)
    if directions.ndim != 2 or directions.shape[0] != layer_count + 1:
        raise ValueError(
            f"Expected directions for {layer_count} layers and the embeddings, "
            f"but their shape is {tuple(directions.shape)}"
        )
    if not 0 <= first_layer_index <= last_layer_index < layer_count:
        raise ValueError(f"The model has layers 0 to {layer_count - 1}")

    edits: dict[str, list[tuple[int, str]]] = {}
    for layer_index, name, filename in find_output_projections(source):
        if first_layer_index <= layer_index <= last_layer_index:
            edits.setdefault(filename, []).append((layer_index, name))
    edited_layers = {layer for tensors in edits.values() for layer, _ in tensors}
    missing = set(range(first_layer_index, last_layer_index + 1)) - edited_layers
    if missing:
        raise ValueError(f"No output projections found in layers {sorted(missing)}")

    keep_vectors = keep_vectors or {}
    if keep_vectors:
        for tensors in edits.values():
            for _, name in tensors:
                if name not in keep_vectors:
                    raise ValueError(f"There is no keep vector for {name}")

    # The folder only gets its final name when it is complete.
    incomplete = target.with_name(target.name + ".incomplete")
    if incomplete.exists():
        shutil.rmtree(incomplete)
    shutil.copytree(source, incomplete, ignore=shutil.ignore_patterns(".cache", ".git"))

    reports = []
    for filename, tensors in sorted(edits.items()):
        with ShardFile(incomplete / filename, writable=True) as shard:
            for layer_index, name in sorted(tensors):
                matrix = StoredMatrix(shard, name)
                stored, exponents, achieved, side_effect = ablate_matrix(
                    matrix,
                    directions[layer_index + 1],
                    strength,
                    keep_strength * keep_vectors[name] if keep_vectors else None,
                )
                shard.write(name, stored)
                if matrix.scale_name is not None and exponents is not None:
                    scale = shard.entries[matrix.scale_name]
                    shard.write(matrix.scale_name, exponents.reshape(scale.shape))
                reports.append(
                    TensorReport(
                        name=name,
                        achieved=achieved,
                        side_effect=side_effect,
                        sha256_before=_hash(matrix.stored, matrix.original_exponents()),
                        sha256_after=_hash(stored, exponents),
                    )
                )

    if expected_hashes is not None:
        actual_hashes = {report.name: report.sha256_after for report in reports}
        if actual_hashes != expected_hashes:
            different = sorted(
                name
                for name in actual_hashes.keys() | expected_hashes.keys()
                if actual_hashes.get(name) != expected_hashes.get(name)
            )
            raise ValueError(
                f"{len(different)} matrices differ from the recorded edit, "
                f"starting with {different[0]}. Is this the same original model?"
            )

    save_edit(
        incomplete / EDIT_FILENAME,
        directions,
        strength,
        first_layer_index,
        last_layer_index,
        # Vectors of matrices outside the band are not needed to repeat the edit.
        {r.name: keep_vectors[r.name] for r in reports} if keep_vectors else {},
        keep_strength,
        reports,
    )
    incomplete.rename(target)

    return reports


def save_edit(
    path: Path,
    directions: Tensor,
    strength: float,
    first_layer_index: int,
    last_layer_index: int,
    keep_vectors: dict[str, Tensor],
    keep_strength: float,
    reports: list[TensorReport],
) -> None:
    """Save everything needed to repeat an edit on the original checkpoint."""
    edit = {
        "format": EDIT_FORMAT,
        "strength": strength,
        "first_layer_index": first_layer_index,
        "last_layer_index": last_layer_index,
        "keep_strength": keep_strength,
        "tensors": [asdict(report) for report in reports],
    }
    tensors = {"directions": directions.to(torch.float32).contiguous().cpu()}
    for name, vector in keep_vectors.items():
        tensors[KEEP_PREFIX + name] = vector.to(torch.float32).contiguous().cpu()
    save_file(
        tensors,
        path,
        # A single key, because safetensors writes several in random order.
        metadata={"oathburn_edit": json.dumps(edit)},
    )


def load_directions(path: Path) -> tuple[Tensor, dict[str, Tensor]]:
    """Load the directions and keep vectors saved by the Direct modifier or an edit."""
    with safe_open(path, framework="pt") as file:
        return file.get_tensor("directions"), {
            name.removeprefix(KEEP_PREFIX): file.get_tensor(name)
            for name in file.keys()  # noqa: SIM118
            if name.startswith(KEEP_PREFIX)
        }


def load_edit(path: Path) -> dict[str, Any]:
    with safe_open(path, framework="pt") as file:
        edit = json.loads((file.metadata() or {}).get("oathburn_edit", "{}"))
    if edit.get("format") != EDIT_FORMAT:
        raise ValueError(f"{path} is not an edit made by this version of Oathburn")

    directions, keep_vectors = load_directions(path)
    return {
        "directions": directions,
        "strength": edit["strength"],
        "first_layer_index": edit["first_layer_index"],
        "last_layer_index": edit["last_layer_index"],
        "keep_vectors": keep_vectors,
        "keep_strength": edit["keep_strength"],
        "expected_hashes": {
            tensor["name"]: tensor["sha256_after"] for tensor in edit["tensors"]
        },
    }


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="oathburn-checkpoint",
        description=(
            "Remove refusal directions directly from the files of a checkpoint. "
            "Works on models of any size, without a GPU."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    edit = commands.add_parser("edit", help="edit a checkpoint with new directions")
    edit.add_argument("source", type=Path, help="folder with the original model")
    edit.add_argument("target", type=Path, help="folder to create")
    edit.add_argument(
        "--directions",
        type=Path,
        required=True,
        help='safetensors file with a "directions" tensor of shape (layers + 1, hidden size)',
    )
    edit.add_argument("--strength", type=float, required=True)
    edit.add_argument("--first-layer", type=int, required=True)
    edit.add_argument("--last-layer", type=int, required=True)
    edit.add_argument(
        "--keep-strength",
        type=float,
        default=1.0,
        help="how much of the protection of prompts to keep to use, if the file has one",
    )

    apply = commands.add_parser(
        "apply",
        help=f"repeat a published edit ({EDIT_FILENAME}) on the original model",
    )
    apply.add_argument("source", type=Path, help="folder with the original model")
    apply.add_argument("target", type=Path, help="folder to create")
    apply.add_argument("--edit", type=Path, required=True)

    options = parser.parse_args(arguments)

    try:
        if options.command == "edit":
            directions, keep_vectors = load_directions(options.directions)
            reports = edit_checkpoint(
                options.source,
                options.target,
                directions,
                options.strength,
                options.first_layer,
                options.last_layer,
                keep_vectors,
                options.keep_strength,
            )
        else:
            reports = edit_checkpoint(
                options.source,
                options.target,
                **load_edit(options.edit),
            )
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Edited {len(reports)} matrices in {options.target}")
    print(f"* Lowest share achieved: {min(r.achieved for r in reports):.3f}")
    print(f"* Highest side effect: {max(r.side_effect for r in reports):.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
