# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
# Part of Oathburn, a fork of Heretic by Philipp Emanuel Weidmann. See NOTICE.

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    LlamaConfig,
    LlamaForCausalLM,
)

from oathburn.config import ExportStrategy, QuantizationMethod, Settings
from oathburn.main import obtain_export_strategy
from oathburn.model import Model, _uses_remote_code, get_model_class
from oathburn.utils import create_reproduce_folder


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "dtypes": ["bfloat16"],
        "model": "org/test-model",
        "model_commit": "a" * 40,
        "tokenizer_subfolder": "",
        "processor_parts_only": False,
        "trust_remote_code": None,
        "max_memory": None,
        "device_map": "auto",
        "system_prompt": "",
        "quantization": QuantizationMethod.NONE,
    }
    values.update(overrides)
    return cast(Settings, SimpleNamespace(**values))


def make_dynamic_object(
    *,
    model_module: str = "transformers.models.llama.modeling_llama",
    config_module: str = "transformers.models.llama.configuration_llama",
) -> Any:
    config_cls = type(
        "FakeConfig",
        (),
        {"__module__": config_module, "name_or_path": "org/test-model"},
    )
    model_cls = type(
        "FakeModel",
        (),
        {
            "__module__": model_module,
            "dtype": torch.bfloat16,
            "config": config_cls(),
        },
    )
    return model_cls()


class RemoteCodeTrustTests(unittest.TestCase):
    def test_uses_remote_code_detects_dynamic_modules_only(self) -> None:
        builtin = make_dynamic_object()
        custom_model = make_dynamic_object(
            model_module="transformers_modules.org.repo.abc123.modeling_custom"
        )
        custom_config = make_dynamic_object(
            config_module="transformers_modules.org.repo.abc123.configuration_custom"
        )
        self.assertFalse(_uses_remote_code(builtin))
        self.assertFalse(_uses_remote_code(SimpleNamespace(dtype=torch.float16)))
        self.assertTrue(_uses_remote_code(custom_model))
        self.assertTrue(_uses_remote_code(custom_config))

    def test_builtin_model_is_not_marked_trusted_and_reloads_with_false(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loaded = make_dynamic_object()
        reloaded = make_dynamic_object()
        model_class = Mock()
        model_class.from_pretrained.side_effect = [loaded, reloaded]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.check_model_resident"),
            patch("oathburn.model.empty_cache"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            model = Model(make_settings())
            self.assertEqual(model.trusted_models, set())
            self.assertIsNone(
                model_class.from_pretrained.call_args_list[0].kwargs[
                    "trust_remote_code"
                ]
            )

            model.needs_reload = True
            model.reset_model()

        self.assertIs(
            model_class.from_pretrained.call_args_list[1].kwargs["trust_remote_code"],
            False,
        )

    def test_dynamic_model_is_marked_trusted_for_reload_and_merge(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loaded = make_dynamic_object(
            model_module="transformers_modules.org.repo.abc123.modeling_custom"
        )
        reloaded = make_dynamic_object(
            model_module="transformers_modules.org.repo.abc123.modeling_custom"
        )
        model_class = Mock()
        model_class.from_pretrained.side_effect = [loaded, reloaded]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.check_model_resident"),
            patch("oathburn.model.empty_cache"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            model = Model(make_settings())
            self.assertEqual(model.trusted_models, {"org/test-model"})
            model.needs_reload = True
            model.reset_model()

        self.assertIs(
            model_class.from_pretrained.call_args_list[1].kwargs["trust_remote_code"],
            True,
        )

    def test_trust_remote_code_true_passed_to_loaders(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        processor = SimpleNamespace()
        loaded = make_dynamic_object()
        reloaded = make_dynamic_object()
        model_class = Mock()
        model_class.from_pretrained.side_effect = [loaded, reloaded]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ) as tok_from_pretrained,
            patch(
                "oathburn.model.AutoProcessor.from_pretrained", return_value=processor
            ) as proc_from_pretrained,
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch(
                "oathburn.model.get_model_class",
                side_effect=[AutoModelForImageTextToText, model_class, model_class],
            ),
            patch("oathburn.model.check_model_resident"),
            patch("oathburn.model.empty_cache"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            model = Model(make_settings(trust_remote_code=True))
            self.assertEqual(model.trusted_models, {"org/test-model"})
            self.assertIs(
                tok_from_pretrained.call_args.kwargs["trust_remote_code"], True
            )
            self.assertIs(
                proc_from_pretrained.call_args.kwargs["trust_remote_code"], True
            )
            self.assertIs(
                model_class.from_pretrained.call_args_list[0].kwargs[
                    "trust_remote_code"
                ],
                True,
            )

            model.needs_reload = True
            model.reset_model()
            self.assertIs(
                model_class.from_pretrained.call_args_list[1].kwargs[
                    "trust_remote_code"
                ],
                True,
            )

    def test_trust_remote_code_false_enforced_everywhere(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        processor = SimpleNamespace()
        loaded = make_dynamic_object()
        reloaded = make_dynamic_object()
        cpu_base = make_dynamic_object()
        model_class = Mock()
        model_class.from_pretrained.side_effect = [loaded, reloaded, cpu_base]

        with (
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ) as tok_from_pretrained,
            patch(
                "oathburn.model.AutoProcessor.from_pretrained", return_value=processor
            ) as proc_from_pretrained,
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch(
                "oathburn.model.get_model_class",
                side_effect=[
                    AutoModelForImageTextToText,
                    model_class,
                    model_class,
                    model_class,
                ],
            ),
            patch("oathburn.model.check_model_resident"),
            patch("oathburn.model.empty_cache"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = make_settings(
                trust_remote_code=False,
                quantization=QuantizationMethod.BNB_4BIT,
            )
            model = Model(settings)
            self.assertEqual(model.trusted_models, set())
            self.assertIs(
                tok_from_pretrained.call_args.kwargs["trust_remote_code"], False
            )
            self.assertIs(
                proc_from_pretrained.call_args.kwargs["trust_remote_code"], False
            )
            self.assertIs(
                model_class.from_pretrained.call_args_list[0].kwargs[
                    "trust_remote_code"
                ],
                False,
            )

            model.needs_reload = True
            model.reset_model()
            self.assertIs(
                model_class.from_pretrained.call_args_list[1].kwargs[
                    "trust_remote_code"
                ],
                False,
            )

            fake_peft = Mock(spec=PeftModel)
            fake_peft.dtype = torch.bfloat16
            fake_peft.named_parameters.return_value = []
            model.model = fake_peft
            model.peft_config = Mock()
            merged_peft = Mock()
            merged_peft.named_parameters.return_value = []
            merged_peft.merge_and_unload.return_value = cpu_base
            with patch("oathburn.model.get_peft_model", return_value=merged_peft):
                model.get_merged_model()
            self.assertIs(
                model_class.from_pretrained.call_args_list[2].kwargs[
                    "trust_remote_code"
                ],
                False,
            )

    def test_obtain_export_strategy_meta_load_respects_trust_and_revision(self) -> None:
        fake_meta = Mock()
        fake_meta.get_memory_footprint.return_value = 1024**3
        model_class = Mock()
        model_class.from_pretrained.return_value = fake_meta
        model = cast(
            Model,
            SimpleNamespace(
                trusted_models=set(),
                revision_kwargs={"revision": "b" * 40},
            ),
        )
        with (
            patch("oathburn.main.get_model_class", return_value=model_class) as get_cls,
            patch(
                "oathburn.main.ask_if_unset",
                return_value=ExportStrategy.MERGE,
            ),
            patch("oathburn.main.questionary.select"),
            patch("oathburn.main.print"),
            patch("sys.argv", ["oathburn"]),
        ):
            settings = Settings(
                model="org/test-model",
                model_commit="b" * 40,
                quantization=QuantizationMethod.BNB_4BIT,
            )
            result = obtain_export_strategy(settings, model)

        self.assertIs(result, ExportStrategy.MERGE)
        get_cls.assert_called_once_with("org/test-model", revision="b" * 40)
        self.assertIs(
            model_class.from_pretrained.call_args.kwargs["trust_remote_code"], False
        )
        self.assertEqual(
            model_class.from_pretrained.call_args.kwargs["revision"], "b" * 40
        )

    def test_real_builtin_model_with_auto_map_does_not_execute_on_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            sentinel = model_dir / "ran.txt"
            config = LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
            tiny = LlamaForCausalLM(config)
            tiny.save_pretrained(model_dir)

            # Plant repository-side custom code alongside a built-in architecture.
            (model_dir / "modeling_custom.py").write_text(
                f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n",
                encoding="utf-8",
            )
            custom_gen = model_dir / "custom_generate"
            custom_gen.mkdir()
            (custom_gen / "generate.py").write_text(
                f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('gen')\n",
                encoding="utf-8",
            )
            config_path = model_dir / "config.json"
            raw_config = json.loads(config_path.read_text(encoding="utf-8"))
            raw_config["auto_map"] = {
                "AutoModelForCausalLM": "modeling_custom.CustomModel"
            }
            config_path.write_text(json.dumps(raw_config), encoding="utf-8")

            tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
            with (
                patch(
                    "oathburn.model.AutoTokenizer.from_pretrained",
                    return_value=tokenizer,
                ),
                patch(
                    "oathburn.model.chat_template_supports_system_role",
                    return_value=True,
                ),
                patch.object(Model, "generate"),
            ):
                settings = make_settings(
                    model=str(model_dir),
                    model_commit=None,
                    dtypes=["float32"],
                    device_map="cpu",
                    layer_module_targets={
                        "attn.o_proj": ["self_attn.o_proj"],
                        "mlp.down_proj": ["mlp.down_proj"],
                    },
                )
                model = Model(settings)
                self.assertEqual(model.trusted_models, set())
                self.assertFalse(sentinel.exists())

                model.needs_reload = True
                model.reset_model()
                self.assertFalse(sentinel.exists())


class RevisionPinningTests(unittest.TestCase):
    def test_get_model_class_forwards_revision(self) -> None:
        with patch(
            "oathburn.model.PretrainedConfig.get_config_dict",
            return_value=({"model_type": "llama"}, {}),
        ) as get_dict:
            self.assertIs(
                get_model_class("org/repo", revision="c" * 40), AutoModelForCausalLM
            )
            get_dict.assert_called_once_with("org/repo", revision="c" * 40)

        with patch(
            "oathburn.model.PretrainedConfig.get_config_dict",
            return_value=({"vision_config": {}}, {}),
        ) as get_dict:
            self.assertIs(get_model_class("org/repo"), AutoModelForImageTextToText)
            get_dict.assert_called_once_with("org/repo")

    def test_auto_pins_hub_model_commit_at_load_time(self) -> None:
        sha = "d" * 40
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loaded = make_dynamic_object()
        model_class = Mock()
        model_class.from_pretrained.return_value = loaded

        with (
            patch(
                "oathburn.model.huggingface_hub.model_info",
                return_value=SimpleNamespace(sha=sha),
            ) as model_info,
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ) as tok_from_pretrained,
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch(
                "oathburn.model.get_model_class", return_value=model_class
            ) as get_cls,
            patch("oathburn.model.check_model_resident"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = make_settings(model_commit=None)
            model = Model(settings)

        model_info.assert_called_once_with("org/test-model")
        self.assertEqual(settings.model_commit, sha)
        self.assertEqual(model.revision_kwargs, {"revision": sha})
        self.assertEqual(tok_from_pretrained.call_args.kwargs["revision"], sha)
        self.assertEqual(model_class.from_pretrained.call_args.kwargs["revision"], sha)
        for call in get_cls.call_args_list:
            self.assertEqual(call.kwargs["revision"], sha)

    def test_auto_pin_tolerates_offline_hub_errors(self) -> None:
        tokenizer = SimpleNamespace(pad_token="pad", eos_token="eos")
        loaded = make_dynamic_object()
        model_class = Mock()
        model_class.from_pretrained.return_value = loaded

        with (
            patch(
                "oathburn.model.huggingface_hub.model_info",
                side_effect=OSError("offline"),
            ),
            patch(
                "oathburn.model.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            patch(
                "oathburn.model.chat_template_supports_system_role", return_value=True
            ),
            patch("oathburn.model.get_model_class", return_value=model_class),
            patch("oathburn.model.check_model_resident"),
            patch.object(Model, "generate"),
            patch.object(Model, "get_layers", return_value=[]),
        ):
            settings = make_settings(model_commit=None)
            model = Model(settings)

        self.assertIsNone(settings.model_commit)
        self.assertEqual(model.revision_kwargs, {})

    def test_create_reproduce_folder_keeps_existing_model_commit(self) -> None:
        pinned = "e" * 40
        with tempfile.TemporaryDirectory() as directory:
            with patch("sys.argv", ["oathburn"]):
                settings = Settings(model="org/test-model", model_commit=pinned)
            trial = SimpleNamespace(
                user_attrs={"index": 1, "parameters": {}, "scores": []}
            )
            checkpoint = Path(directory) / "study.log"
            checkpoint.write_text("", encoding="utf-8")
            with patch("oathburn.utils.huggingface_hub.model_info") as model_info:
                create_reproduce_folder(
                    Path(directory),
                    settings,
                    [],
                    checkpoint,
                    cast(Any, trial),
                    {},
                    include_system_information=False,
                )
        model_info.assert_not_called()
        self.assertEqual(settings.model_commit, pinned)


if __name__ == "__main__":
    unittest.main()
