# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import httpx
import torch
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    HFValidationError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from oathburn.config import QuantizationMethod, Settings
from oathburn.model import Model, is_unrecoverable_load_error


def make_settings(dtypes: list[str]) -> Settings:
    return cast(
        Settings,
        SimpleNamespace(
            dtypes=dtypes,
            model="org/test-model",
            # Pinned, so no test queries the Hub for a commit hash.
            model_commit="a" * 40,
            # Set, so that no test looks for a standard tokenizer copy on the Hub.
            tokenizer_subfolder="",
            processor_parts_only=False,
            trust_remote_code=None,
            max_memory=None,
            device_map="auto",
            system_prompt="",
            quantization=QuantizationMethod.NONE,
        ),
    )


def make_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("GET", "https://huggingface.co/org/test-model"),
    )


def make_http_error(status_code: int) -> HfHubHTTPError:
    return HfHubHTTPError(f"HTTP {status_code}", response=make_response(status_code))


class DtypeFallbackTests(unittest.TestCase):
    def test_classifies_unrecoverable_and_retryable_errors(self) -> None:
        wrapped_gated = OSError("You are trying to access a gated repo.")
        wrapped_gated.__cause__ = GatedRepoError("gated", response=make_response(403))

        unrecoverable = [
            ModuleNotFoundError("No module named 'mamba_ssm'"),
            ImportError("bitsandbytes is required"),
            FileNotFoundError("missing model.safetensors"),
            PermissionError("permission denied"),
            RepositoryNotFoundError("repo not found", response=make_response(404)),
            RevisionNotFoundError("revision not found", response=make_response(404)),
            EntryNotFoundError("missing config.json"),
            HFValidationError("invalid repo id"),
            make_http_error(401),
            make_http_error(403),
            make_http_error(404),
            wrapped_gated,
            OSError("org/repo does not appear to have a file named model.safetensors."),
            ValueError(
                "Unrecognized configuration class FooConfig for this kind of AutoModel"
            ),
            ValueError("Transformers does not recognize this architecture."),
            ValueError("Model type should be one of LlamaConfig, Qwen2Config."),
            ValueError(
                "Please pass the argument `trust_remote_code=True` to allow custom code to be run."
            ),
        ]
        for error in unrecoverable:
            with self.subTest(unrecoverable=repr(error)):
                self.assertTrue(is_unrecoverable_load_error(error))

        oom_with_import_context = RuntimeError("CUDA out of memory")
        oom_with_import_context.__context__ = ModuleNotFoundError("flash_attn")

        retryable = [
            RuntimeError("CUDA out of memory"),
            RuntimeError("bfloat16 is not supported on this GPU"),
            RuntimeError("Unsupported dtype float16"),
            RuntimeError(
                "probability tensor contains either `inf`, `nan` or element < 0"
            ),
            ValueError("auto is unsupported"),
            AttributeError("module 'torch' has no attribute 'fp8'"),
            TypeError("unexpected dtype argument"),
            make_http_error(429),
            make_http_error(503),
            oom_with_import_context,
        ]
        for error in retryable:
            with self.subTest(retryable=repr(error)):
                self.assertFalse(is_unrecoverable_load_error(error))

    def test_stops_fallback_immediately_on_unrecoverable_error(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        root_error = ModuleNotFoundError("No module named 'mamba_ssm'")
        model_class.from_pretrained.side_effect = [
            root_error,
            SimpleNamespace(dtype=torch.float16),
        ]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.empty_cache") as empty_cache,
        ):
            with self.assertRaises(RuntimeError) as raised:
                Model(make_settings(["auto", "float16", "float32"]))

        self.assertEqual(model_class.from_pretrained.call_count, 1)
        self.assertEqual(empty_cache.call_count, 1)
        self.assertIs(raised.exception.__cause__, root_error)
        message = str(raised.exception)
        self.assertIn("unrecoverable", message)
        self.assertIn("- auto: No module named 'mamba_ssm'", message)
        self.assertNotIn("float16", message)

    def test_retries_retryable_errors_and_reports_all_failures(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        second_error = RuntimeError("float16 ran out of memory")
        model_class.from_pretrained.side_effect = [
            RuntimeError("bfloat16 is not supported on this GPU"),
            second_error,
        ]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.empty_cache") as empty_cache,
        ):
            with self.assertRaises(RuntimeError) as raised:
                Model(make_settings(["auto", "float16"]))

        self.assertEqual(
            [
                call.kwargs["dtype"]
                for call in model_class.from_pretrained.call_args_list
            ],
            ["auto", "float16"],
        )
        self.assertEqual(empty_cache.call_count, 2)
        self.assertIs(raised.exception.__cause__, second_error)
        message = str(raised.exception)
        self.assertIn("Failed to load model with all configured dtypes:", message)
        self.assertIn("- auto: bfloat16 is not supported on this GPU", message)
        self.assertIn("- float16: float16 ran out of memory", message)

    def test_falls_back_to_next_dtype_after_retryable_error(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        loaded_model = SimpleNamespace(dtype=torch.float16)
        model_class.from_pretrained.side_effect = [
            RuntimeError("bfloat16 is not supported on this GPU"),
            loaded_model,
        ]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.check_model_resident"),
            patch("oathburn.model.empty_cache") as empty_cache,
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            model = Model(make_settings(["auto", "float16"]))

        self.assertIs(model.model, loaded_model)
        self.assertEqual(model.dtype, torch.float16)
        self.assertEqual(empty_cache.call_count, 1)
        self.assertEqual(
            [
                call.kwargs["dtype"]
                for call in model_class.from_pretrained.call_args_list
            ],
            ["auto", "float16"],
        )

    def test_multiline_error_indents_continuation_lines(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        model_class.from_pretrained.side_effect = [
            ValueError(
                "Unrecognized configuration class FooConfig\nInstall a newer transformers."
            ),
        ]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.empty_cache"),
        ):
            with self.assertRaises(RuntimeError) as raised:
                Model(make_settings(["auto", "float16"]))

        self.assertIn(
            "- auto: Unrecognized configuration class FooConfig\n  Install a newer transformers.",
            str(raised.exception),
        )

    def test_retries_when_probe_generation_fails_with_retryable_error(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()
        first_model = SimpleNamespace(dtype=torch.bfloat16)
        second_model = SimpleNamespace(dtype=torch.float16)
        model_class.from_pretrained.side_effect = [first_model, second_model]
        generate = Mock(
            side_effect=[
                RuntimeError(
                    "probability tensor contains either `inf`, `nan` or element < 0"
                ),
                ["2"],
            ]
        )

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.check_model_resident"),
            patch("oathburn.model.empty_cache") as empty_cache,
            patch.object(Model, "generate", generate),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            model = Model(make_settings(["auto", "float16"]))

        self.assertIs(model.model, second_model)
        self.assertEqual(model.dtype, torch.float16)
        self.assertEqual(empty_cache.call_count, 1)
        self.assertEqual(generate.call_count, 2)

    def test_empty_dtypes_raises_clear_error(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        model_class = Mock()

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
        ):
            with self.assertRaisesRegex(
                RuntimeError, r"^Failed to load model with all configured dtypes\.$"
            ):
                Model(make_settings([]))


if __name__ == "__main__":
    unittest.main()
