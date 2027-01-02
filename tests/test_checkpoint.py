# SPDX-License-Identifier: AGPL-3.0-or-later
"""Edits written directly into checkpoint files."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor

from oathburn.checkpoint import (
    EDIT_FILENAME,
    ShardFile,
    StoredMatrix,
    ablate_matrix,
    edit_checkpoint,
    find_output_projections,
    load_edit,
    main,
)

HIDDEN_SIZE = 96
LAYERS = 4


def to_fp8(values: Tensor, block_rows: int) -> tuple[Tensor, Tensor]:
    """Store a matrix as FP8 with a power-of-two scale per block."""
    rows, columns = values.shape
    blocks = values.abs().view(rows // block_rows, block_rows, columns // 32, 32)
    exponents = torch.ceil(torch.log2(blocks.amax(dim=(1, 3)) / 448)) + 127
    scales = torch.exp2(exponents - 127).repeat_interleave(block_rows, 0)
    scales = scales.repeat_interleave(32, 1)
    return (values / scales).to(torch.float8_e4m3fn), exponents.to(torch.uint8)


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = self.root / "edited"
        torch.manual_seed(0)
        self.directions = F.normalize(torch.randn(LAYERS + 1, HIDDEN_SIZE), dim=1)

    def make_checkpoint(self, kind: str) -> Path:
        source = self.root / kind
        source.mkdir()
        (source / "config.json").write_text(
            json.dumps({"text_config": {"num_hidden_layers": LAYERS}})
        )
        (source / "tokenizer.json").write_text("{}")

        shards: list[dict[str, Tensor]] = [{}, {}]
        # One layer more than the model has, like GLM-5.4's prediction layer.
        for layer in range(LAYERS + 1):
            shard = shards[layer % 2]
            weights = torch.randn(HIDDEN_SIZE, 128) * 0.02
            expert = torch.randn(HIDDEN_SIZE, 128) * 0.02

            if kind == "bf16":
                prefix = f"language_model.model.layers.{layer}."
                name = prefix + "block_sparse_moe.routed_expert_up_proj.weight"
                shard[name] = weights.to(torch.bfloat16)
                shard[f"{prefix}block_sparse_moe.experts.0.w2.weight_packed"] = (
                    torch.randint(0, 255, (HIDDEN_SIZE, 64), dtype=torch.uint8)
                )
            elif kind == "fp8":
                prefix = f"layers.{layer}."
                stored, scale = to_fp8(weights, 32)
                shard[prefix + "attn.wo_b.weight"] = stored
                shard[prefix + "attn.wo_b.scale"] = scale
                shard["mtp.0.layers.0.attn.wo_b.weight"] = weights
            else:
                prefix = f"model.language_model.layers.{layer}."
                stored, scale = to_fp8(weights, 1)
                shard[prefix + "self_attn.o_proj.weight"] = stored
                shard[prefix + "self_attn.o_proj.weight_scale_inv"] = scale
                stored, scale = to_fp8(expert, 1)
                shard[prefix + "mlp.experts.0.down_proj.weight"] = stored
                shard[prefix + "mlp.experts.0.down_proj.weight_scale_inv"] = scale

        weight_map = {}
        for index, tensors in enumerate(shards):
            filename = f"model-{index + 1}.safetensors"
            save_file(tensors, source / filename, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(tensors, filename))
        (source / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        return source

    def edit(self, source: Path, strength: float = 1.5):
        return edit_checkpoint(source, self.target, self.directions, strength, 1, 3)

    def test_edits_only_the_output_projections_in_the_band(self) -> None:
        for kind in ("bf16", "fp8", "mxfp8"):
            with self.subTest(kind=kind):
                source = self.make_checkpoint(kind)
                self.target = self.root / f"{kind}-edited"

                reports = self.edit(source)

                self.assertEqual(len(reports), 3)
                edited = {report.name for report in reports}
                for filename in ("model-1.safetensors", "model-2.safetensors"):
                    with (
                        ShardFile(source / filename) as before,
                        ShardFile(self.target / filename) as after,
                    ):
                        self.assertEqual(before.entries, after.entries)
                        for name in before.entries:
                            if name in edited:
                                self.check_edited_matrix(before, after, name)
                            elif not name.endswith((".scale", "_scale_inv")):
                                self.assertEqual(
                                    before.read_bytes(name), after.read_bytes(name)
                                )
                self.assertEqual(
                    (self.target / "tokenizer.json").read_text(),
                    (source / "tokenizer.json").read_text(),
                )

    def check_edited_matrix(
        self, before: ShardFile, after: ShardFile, name: str
    ) -> None:
        layer = int(name.split("layers.")[1].split(".")[0])
        direction = self.directions[layer + 1]
        old = StoredMatrix(before, name).original()
        new = StoredMatrix(after, name).original()

        # Strength 1.5 turns the component along the direction into -0.5 times itself.
        error = direction @ new + 0.5 * (direction @ old)
        self.assertLess(error.norm() / (direction @ old).norm(), 0.05)
        remainder = new - old - torch.outer(direction, direction @ (new - old))
        self.assertLess(remainder.norm() / old.norm(), 0.03)

    def test_rounding_does_not_undo_the_edit(self) -> None:
        # With many rows, each element changes by far less than one FP8 step.
        rows = 4096
        weights = torch.randn(rows, 64) * 0.02
        direction = F.normalize(torch.randn(rows), dim=0)
        stored, scale = to_fp8(weights, 32)
        path = self.root / "matrix.safetensors"
        save_file({"wo_b.weight": stored, "wo_b.scale": scale}, path)

        with ShardFile(path) as shard:
            matrix = StoredMatrix(shard, "wo_b.weight")
            _, _, rounded, _ = ablate_matrix(matrix, direction, 1.0, max_rounds=1)
            _, _, corrected, side_effect = ablate_matrix(matrix, direction, 1.0)

        self.assertLess(rounded, 0.9)
        self.assertAlmostEqual(corrected, 1.0, delta=0.01)
        self.assertLess(side_effect, 0.03)

    def test_raises_the_scale_of_a_block_that_no_longer_fits(self) -> None:
        # All elements are at the top of the range, and the edit makes them larger.
        path = self.root / "matrix.safetensors"
        save_file(
            {
                "wo_b.weight": torch.full((32, 32), 448.0).to(torch.float8_e4m3fn),
                "wo_b.scale": torch.full((1, 1), 120, dtype=torch.uint8),
            },
            path,
        )
        direction = F.normalize(torch.ones(32), dim=0)

        with ShardFile(path) as shard:
            matrix = StoredMatrix(shard, "wo_b.weight")
            stored, exponents, achieved, _ = ablate_matrix(matrix, direction, -0.5)

        assert exponents is not None
        self.assertEqual(exponents.item(), 121)
        self.assertFalse(stored.to(torch.float32).isnan().any())
        self.assertAlmostEqual(achieved, 1.0, delta=0.2)

    def test_finds_no_projections_outside_the_model_itself(self) -> None:
        for kind in ("bf16", "fp8", "mxfp8"):
            with self.subTest(kind=kind):
                found = list(find_output_projections(self.make_checkpoint(kind)))

                self.assertEqual(sorted(layer for layer, _, _ in found), [0, 1, 2, 3])
                self.assertFalse(any("mtp" in name for _, name, _ in found))
                self.assertFalse(any("experts.0" in name for _, name, _ in found))

    def test_published_edit_can_be_repeated(self) -> None:
        source = self.make_checkpoint("fp8")
        self.edit(source)
        repeated = self.root / "repeated"

        with contextlib.redirect_stdout(io.StringIO()):
            status = main(
                [
                    "apply",
                    str(source),
                    str(repeated),
                    "--edit",
                    str(self.target / EDIT_FILENAME),
                ]
            )

        self.assertEqual(status, 0)
        for path in self.target.iterdir():
            self.assertEqual(path.read_bytes(), (repeated / path.name).read_bytes())

    def test_keep_vectors_are_added_back_and_published(self) -> None:
        source = self.make_checkpoint("mxfp8")
        names = [name for _, name, _ in find_output_projections(source)]
        keep_vectors = {name: torch.randn(128) * 0.02 for name in names}

        edit_checkpoint(
            source, self.target, self.directions, 1.0, 1, 3, keep_vectors, 1.5
        )

        for layer, name, filename in find_output_projections(source):
            with ShardFile(self.target / filename) as shard:
                component = self.directions[layer + 1] @ (
                    StoredMatrix(shard, name).original()
                )
            expected = 1.5 * keep_vectors[name]
            if layer >= 1:
                self.assertLess((component - expected).norm() / expected.norm(), 0.05)

        edit = load_edit(self.target / EDIT_FILENAME)
        self.assertEqual(edit["keep_strength"], 1.5)
        # Only the edited layers.
        self.assertEqual(set(edit["keep_vectors"]), set(names[1:]))
        repeated = self.root / "repeated"
        edit_checkpoint(source, repeated, **edit)
        for path in self.target.iterdir():
            self.assertEqual(path.read_bytes(), (repeated / path.name).read_bytes())

    def test_every_edited_matrix_needs_its_keep_vector(self) -> None:
        source = self.make_checkpoint("bf16")

        with self.assertRaisesRegex(ValueError, "no keep vector"):
            edit_checkpoint(
                source, self.target, self.directions, 1.0, 1, 3, {"x": torch.ones(1)}
            )
        self.assertFalse(self.target.exists())

    def test_published_edit_is_refused_on_another_model(self) -> None:
        self.edit(self.make_checkpoint("fp8"))
        edit_file = self.target / EDIT_FILENAME
        edit = edit_file.read_bytes()
        (self.root / "fp8").rename(self.root / "first")
        other = self.make_checkpoint("fp8")
        repeated = self.root / "repeated"
        edit_file.write_bytes(edit)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            status = main(
                ["apply", str(other), str(repeated), "--edit", str(edit_file)]
            )

        self.assertEqual(status, 1)
        self.assertIn("same original model", errors.getvalue())
        self.assertFalse(repeated.exists())

    def test_an_interrupted_edit_leaves_no_finished_folder(self) -> None:
        source = self.make_checkpoint("bf16")

        with patch.object(ShardFile, "write", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.edit(source)
        self.assertFalse(self.target.exists())

        self.edit(source)
        self.assertTrue((self.target / EDIT_FILENAME).exists())

    def test_never_overwrites_a_folder(self) -> None:
        source = self.make_checkpoint("bf16")

        with self.assertRaises(FileExistsError):
            edit_checkpoint(source, source, self.directions, 1.0, 1, 3)

    def test_rejects_directions_for_another_model(self) -> None:
        source = self.make_checkpoint("bf16")

        with self.assertRaisesRegex(ValueError, "Expected directions for 4 layers"):
            edit_checkpoint(source, self.target, self.directions[:-1], 1.0, 1, 3)
        with self.assertRaisesRegex(ValueError, "layers 0 to 3"):
            edit_checkpoint(source, self.target, self.directions, 1.0, 1, 4)

    def test_rejects_formats_it_does_not_know(self) -> None:
        path = self.root / "matrix.safetensors"
        save_file({"w2.weight": torch.zeros(4, 4, dtype=torch.int8)}, path)

        with ShardFile(path) as shard:
            with self.assertRaisesRegex(ValueError, "unsupported type I8"):
                StoredMatrix(shard, "w2.weight")


if __name__ == "__main__":
    unittest.main()
