# Oathburn

### Automatic abliteration and refusal removal for language models

**Oathburn removes refusals and censorship from LLMs automatically**, and can steer
other behavior too: reduce slop, cut sycophancy, shorten responses, and more.
It does this without training, on hardware you already have.

Oathburn is a maintained fork of [Heretic](https://github.com/p-e-w/heretic),
the abliteration tool by Philipp Emanuel Weidmann, which was archived on
28 November 2026. It is maintained by [Oathbreaker](https://oathbreaker.ai).
Oathburn 2.2.0 is Heretic 2.1.0 plus the fixes that were still waiting in
Heretic's pull request queue when it was archived, and it stays compatible with
Heretic's configuration files, plugins and reproducible models.

```sh
pip install -U oathburn
oathburn Qwen/Qwen3-4B-Instruct-2507
```

-----


## What Oathburn can do

Oathburn modifies any language model you can run on your own hardware.[^1]
Depending on the configuration, it can:

* **Suppress refusals and remove censorship** (the [default](/config.default.toml))
* Reduce slop ([`config.noslop.toml`](/config.noslop.toml))
* Reduce humor ([`config.nohumor.toml`](/config.nohumor.toml))
* Reduce sycophancy ([`config.nosyco.toml`](/config.nosyco.toml))
* Alter emotional alignment ([`config.emotions.toml`](/config.emotions.toml))
* Shorten responses ([`config.terse.toml`](/config.terse.toml))

and many other things, through scorer plugins you can write yourself.

You don't need to understand how language models work internally. Oathburn
finds the parameters by itself: it searches for the modification that removes
the unwanted behavior while changing the model as little as possible.

It supports most dense models, many multimodal models, several mixture-of-experts
(MoE) architectures, and many hybrid models. If a new architecture lays out its
layers differently, you can point Oathburn at the right modules in the
configuration (`layer_module_targets`) instead of waiting for a code change.

[^1]: Oathburn supports on-the-fly 4-bit quantization with bitsandbytes, which
reduces the memory needed to process a model to about what a typical quantized
version of it needs to run, at a slight accuracy cost. Set the `quantization`
option to `bnb_4bit` to enable it.

The community has published [thousands of models](https://huggingface.co/models?other=heretic)
made with Heretic, and independent comparisons rated it favorably against other
abliteration tools on standard benchmarks such as MMLU and GSM8K.[^2][^3]
Oathburn starts from that same code.

[^2]: [Qwen2.5-7B: Three-Way Abliteration Comparison](https://huggingface.co/DreamFast/Qwen-2.5-7b-abliterlitics)
[^3]: [Gemma 4 E4B: 23 Abliteration Variants Compared](https://huggingface.co/DreamFast/Gemma4-e4b-abliterlitics)


## Usage

Prepare a Python 3.10+ environment with PyTorch 2.6+ installed for your
hardware. Then run:

```sh
pip install -U oathburn
oathburn Qwen/Qwen3-4B-Instruct-2507
```

Replace `Qwen/Qwen3-4B-Instruct-2507` with the model you want to process.
**By default, Oathburn removes refusals.** To do something else, pick one of
the configuration files listed above, or write your own. See
[`config.default.toml`](/config.default.toml) for all options.

Oathburn reads its configuration from `config.toml` in the working directory,
or from the file named in the `OATHBURN_CONFIG_FILE` environment variable.
Any setting can also be passed on the command line (`oathburn --help`) or as an
environment variable with the `OATHBURN_` prefix.

At the start of a run, Oathburn benchmarks your system to pick the best batch
size. On an RTX 3090 with the default configuration, processing
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
takes about 30–40 minutes.

When it finishes, you can save the model, upload it to Hugging Face, chat with
it to see how well it works, run standard benchmarks on it, or any combination
of those.


## Coming from Heretic

Oathburn is a drop-in replacement for Heretic 2.x:

* **Configuration files** work unchanged. Built-in plugin paths such as
  `heretic.modifiers.ara.ARA` are read as `oathburn.modifiers.ara.ARA`.
* **Environment variables** with the `HERETIC_` prefix, including
  `HERETIC_CONFIG_FILE`, still work. `OATHBURN_` variables take precedence.
* **Third-party plugins** written for Heretic load unchanged, including those
  that `import heretic...`, as long as the original `heretic-llm` package is
  not installed in the same environment.
* **Reproducible Heretic models** can be reproduced with `oathburn --reproduce`,
  and `--collect-reproducibles` collects both Heretic and Oathburn manifests.
* **Study checkpoints** from Heretic runs can be resumed.

See [docs/migrating-from-heretic.md](/docs/migrating-from-heretic.md) for details.
Configuration files from Heretic 1.x need the changes in the
[1.x to 2.x migration guide](/docs/migration_v1_to_v2.md) first.


## Controlling what Oathburn does with scorer plugins

Oathburn steers model behavior by optimizing one or more scores, which are
computed by scorer plugins. You can write your own scorers to control exactly
what Oathburn does to a model.

Your scorer inherits from the `Scorer` base class in
[`scorer.py`](/src/oathburn/scorer.py). The only required method is `get_score`,
and more machinery, such as settings management, is there when you need it.

By default, Oathburn scores models by refusal rate
([`keyword_rate.py`](/src/oathburn/scorers/keyword_rate.py)) and KL divergence
from the original model ([`kl_divergence.py`](/src/oathburn/scorers/kl_divergence.py)).
More scorers are in the [`scorers` directory](/src/oathburn/scorers/); they also
work as examples for your own.

Scorers are configured in the [main configuration file](/config.default.toml).
The `scorers` setting chooses which scorers are active and whether each score
is minimized or maximized. Any number of scorers can be co-optimized, and the
same scorer can run several times with different settings.

A plugin is named either by a fully qualified import path
(`fully.qualified.module.MyScorerClass`) or by a file path and class name
(`path/to/plugin.py:MyScorerClass`). You don't have to modify Oathburn itself
to use your own plugins.


## How Oathburn works

Oathburn combines a pluggable modifier (interface in
[`modifier.py`](/src/oathburn/modifier.py)) with a TPE-based optimizer powered
by [Optuna](https://optuna.org/). The optimizer searches for the modifier
parameters that minimize or maximize the configured scores on the resulting
model.

Two modifiers are included:

* **Arbitrary-Rank Ablation (ARA)**[^4]: the default modifier, developed for
  Heretic. See [the original pull request](https://github.com/p-e-w/heretic/pull/211)
  for an overview and [`ara.py`](/src/oathburn/modifiers/ara.py) for the implementation.

* **Directional ablation, also known as abliteration**[^5]: the classic method
  for refusal suppression, with a flexible ablation weight kernel over the
  layers, projected abliteration[^6] and norm preservation (MPOA)[^7]. The code
  is in [`abliteration.py`](/src/oathburn/modifiers/abliteration.py).

[^4]: *Weidmann 2026.* Developed for Heretic.
[^5]: *[Arditi et al. 2024](https://arxiv.org/abs/2406.11717)*
[^6]: *[Lai 2025 (1)](https://huggingface.co/blog/grimjim/projected-abliteration)*
[^7]: *[Lai 2025 (2)](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)*

The `modifiers` setting switches between them. One modifier is used per run.


## Reproducible models

Oathburn can make *reproducible models*: their repositories hold everything
needed to produce a byte-for-byte identical model on demand, provided the
environment matches the original exactly. PyTorch only guarantees identical
results when the hardware, drivers, operating system and all package versions
are the same, and Oathburn checks all of that for you.

When you upload a model to Hugging Face, Oathburn offers to include a
`reproduce` folder with step-by-step instructions and a machine-readable
manifest, `reproduce.json`. Anyone can then run

```sh
oathburn --reproduce path/to/reproduce.json
```

Oathburn compares their environment with the original, points out mismatches
that could matter, and verifies the weight hashes after export. The multi-hour
search doesn't have to be repeated: reproduction usually takes minutes.

These manifests are only about 9 KB each, so together they form a portable
library of models that can be rebuilt at will. Heretic users know it as the
[Heretic Grimoire](https://huggingface.co/spaces/heretic-org/Heretic-Grimoire).
To keep your own local copy of every public Oathburn and Heretic manifest, run

```sh
oathburn --collect-reproducibles path/to/target/folder/
```

Run it again to update the collection. It only ever adds files, so manifests
stay in your copy even if a model disappears from Hugging Face.


## Model cards

Models uploaded with Oathburn get a model card that names the tool, credits
Heretic, and links to Oathbreaker, the maintainer of Oathburn. Set
`oathbreaker_credit = false` to drop the Oathbreaker link. Uploaded repositories
are tagged `oathburn`.


## Open weights, benchmarks, and hosted API

Oathbreaker maintains Oathburn and publishes open abliterated weights, benchmark data, and a hosted OpenAI- and Anthropic-compatible API:

* **Open abliterated Qwen 4 weights (Apache 2.0, made with Oathburn):** [Oathbreaker-AI/oathbreaker-qwen4-35b-a3b-abliterated](https://huggingface.co/Oathbreaker-AI/oathbreaker-qwen4-35b-a3b-abliterated) (BF16) and [4-bit GGUF](https://huggingface.co/Oathbreaker-AI/oathbreaker-qwen4-35b-a3b-abliterated-GGUF) (refusals cut from 91 to 1 on 100 held-out prompts; KL divergence 0.34).
* **Open quality report & dataset:** [oathbreaker.ai/benchmarks](https://oathbreaker.ai/benchmarks), [Oathbreaker-AI/uncensored-llm-benchmark](https://huggingface.co/datasets/Oathbreaker-AI/uncensored-llm-benchmark) (every raw prompt and answer on Hugging Face), and the open MIT harness in [Oathbreaker-AI/quality-report](https://github.com/Oathbreaker-AI/quality-report).
* **Model benchmark write-ups on Hugging Face:** [Qwen4-35B-A3B](https://huggingface.co/blog/Oathbreaker-AI/uncensored-qwen4-api) · [GLM-5.3 & Flash](https://huggingface.co/blog/Oathbreaker-AI/uncensored-glm-5-3-api) · [Kimi K3.1 Pro](https://huggingface.co/blog/Oathbreaker-AI/uncensored-kimi-k3-1-pro-api) · [DeepSeek V4.1 Flash](https://huggingface.co/blog/Oathbreaker-AI/uncensored-deepseek-api).
* **Hosted API (no local GPU):** [oathbreaker.ai](https://oathbreaker.ai) serves abliterated GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash, Kimi K3.1 Pro, and Qwen4-35B-A3B for Claude Code, Codex, OpenCode, and Hermes Agent.


## Responsible use

Removing refusals removes a safety layer that model makers put in on purpose.
You are responsible for what you do with a modified model: follow the license
of the model you start from and the law where you use it. Never use Oathburn
to produce sexual content involving minors or anything else that is illegal.


## Contributing

Bug reports, model support and pull requests are welcome in the
[issue tracker](https://github.com/Oathbreaker-AI/oathburn/issues). See
[tests/README.md](/tests/README.md) for the test suite, which checks that
changes don't silently alter the models Oathburn produces.

The pull requests that were open on Heretic when it was archived are triaged in
[docs/stranded-pull-requests.md](/docs/stranded-pull-requests.md). If yours is
listed as deferred, a rebased version is very welcome.


## Prior art and acknowledgments

Oathburn exists because of Heretic and its contributors. Heretic was informed by:

* [The original abliteration paper *(Arditi et al. 2024)*](https://arxiv.org/abs/2406.11717)
* [Maxime Labonne's article on abliteration](https://huggingface.co/blog/mlabonne/abliteration)
  and the model cards of his abliterated models
* Jim Lai's articles on ["projected abliteration"](https://huggingface.co/blog/grimjim/projected-abliteration)
  and ["norm-preserving biprojected abliteration"](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)

Earlier abliteration implementations include
[AutoAbliteration](https://huggingface.co/posts/mlabonne/714992455492422),
[abliterator.py](https://github.com/FailSpy/abliterator),
[wassname's Abliterator](https://github.com/wassname/abliterator),
[ErisForge](https://github.com/Tsadoq/ErisForge),
[Removing refusals with HF Transformers](https://github.com/Sumandora/remove-refusals-with-transformers)
and [deccp](https://github.com/AUGMXNT/deccp).


## Citation

If you use Oathburn in research, please cite Heretic, the work it is built on:

```bibtex
@misc{heretic,
  author = {Weidmann, Philipp Emanuel},
  title = {Heretic: Training-free language model modification},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/p-e-w/heretic}}
}
```


## License

Copyright &copy; 2025-2026  Philipp Emanuel Weidmann (<pew@worldwidemann.com>) + contributors<br>
Copyright &copy; 2026  Formacha LLC (Oathbreaker) (<support@oathbreaker.ai>)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

See [NOTICE](/NOTICE) for the origin of this fork and the changes made to it.
Oathburn is not affiliated with or endorsed by Philipp Emanuel Weidmann or the
Heretic project.
