# Changelog

## Oathburn 2.3.1

### Security and revision pinning

- Model reloads (during trial reset, 4-bit CPU merging, and quantized export
  memory estimation) no longer pass `trust_remote_code=True` unless remote code
  was explicitly enabled or actually loaded from a dynamic module during the
  initial model load. Built-in architectures now always reload with
  `trust_remote_code=False`.
- Added a `trust_remote_code` setting (`true`, `false`, or unset to keep the
  interactive prompt; excluded from exported reproducibility files). Setting
  `trust_remote_code = false` disallows remote code across every tokenizer,
  processor, and model load.
- Pinned `model_commit` across `get_model_class()` and `build_model_card()`,
  preserved an already-pinned `model_commit` when writing `reproduce/`, and
  auto-pinned Hugging Face Hub model IDs to their resolved commit SHA at load
  time so initial loads and later reads stay on the same revision.
- Skipped the post-export trial model reload when running with both a fixed
  `trial_index` and a fixed `model_action` and exiting immediately afterward.

### Model loading and dtype fallback

- Model loading now stops trying remaining dtypes when a failure does not depend
  on dtype (such as missing dependencies, missing or gated Hugging Face
  repositories, unrecognized model architectures, or declined
  `trust_remote_code`).
- When model loading fails, the raised exception now lists each attempted dtype
  and its formatted error reason instead of discarding them, while preserving
  the underlying exception cause.

## Oathburn 2.3.0

### Python 3.11 or newer

- Python 3.10 is no longer supported. It reached the end of its life in October
  2026, and the fixed Pillow release (13.0.0) needs 3.11 or newer
  ([#28](https://github.com/Vinay-Umrethe/heretic/pull/28), Vinay Umrethe).
- The checks now run on the Python version each job is named after. Until now
  every job used Python 3.12, whatever its label, because uv took the version
  from `.python-version`
  ([#15](https://github.com/Vinay-Umrethe/heretic/pull/15), SamAcctX).
- Locked dependencies are the ones Heretic locks today. `filelock` 4.3.2,
  `pillow` 13.0.0, `pyasn1` 0.6.5 and `dnspython` 2.9.2 fix published security
  advisories; `pyarrow`, `pydantic`, `pydantic-settings` and `pyyaml` move to
  releases with prebuilt wheels for Python 3.15
  ([#16](https://github.com/Vinay-Umrethe/heretic/pull/16),
  [#22](https://github.com/Vinay-Umrethe/heretic/pull/22), Vinay Umrethe).

### Direct ablation, and models of any size

- New modifier `oathburn.modifiers.direct.Direct`. It takes the direction that
  separates prompts the original model refuses from prompts it answers, leaves
  what ordinary prompts have in common untouched, and removes the rest from the
  output projections of a band of layers. Four parameters at most, so a couple of
  dozen trials are enough. The method is the one
  [Moe Adham published for Kimi K3.1 Pro](https://github.com/moeadham/kimi-k3.1-pro-abliterated).
  `config.direct.toml` is a ready-made configuration. The ranges to search are
  settings, because models need edits of very different strength.
- New command `oathburn-checkpoint`. It writes an edit directly into the files of
  a checkpoint, one matrix at a time, without a GPU and with a few GB of memory.
  It knows plain floating point (Kimi K3.1 Pro), FP8 with 32x32 blocks (DeepSeek
  V4), and MXFP8 (GLM-5.4), and corrects for rounding, which would otherwise undo
  part of the edit. The edit is also saved as a small file that repeats it on the
  original model and checks the result.
- The Direct modifier can protect refusals. Give it prompts the model must go on
  refusing (`keep_prompts`), and the edit is shaped to have little effect on
  prompts like them. It stays a single direction per matrix. On
  Qwen2.5-0.5B-Instruct, with the same strength and layers, refusals of requests
  to keep went from 36 of 63 to 1 without the protection and to 30 with it, while
  other refusals went from 26 of 64 to 1 and 7. The prompts measured were not used
  for the edit.
- `config.direct.toml` protects refusals about harm to children and about weapons
  that can kill many people. `scripts/build_prompt_sets.py` creates the prompt
  files, and `invert` in the KeywordRate scorer counts the refusals that were lost.
- `scripts/compare_models.py` runs a configuration's scorers on several models.
- Prompt datasets can be filtered with `include_pattern` and `exclude_pattern`.
- The JSON report contains the response prefix.

### Fixes from the new official Heretic

Heretic is continued at
[Vinay-Umrethe/heretic](https://github.com/Vinay-Umrethe/heretic). These changes
are taken from there, with their authors in the Git history:

- Models that run some of their layers more than once per forward pass are now
  detected. They return one hidden state per layer run, so directions used to be
  assigned to the wrong layers from the start of the loop on, without an error.
  The Abliteration modifier now stops with a clear message, and ARA uses every
  run of a layer ([#17](https://github.com/Vinay-Umrethe/heretic/pull/17),
  SamAcctX).
- Output projections wrapped in a custom module (Inkling 2) are resolved to the
  matrix inside ([#17](https://github.com/Vinay-Umrethe/heretic/pull/17),
  SamAcctX).
- `export_strategy = "both"` exports the LoRA adapter and the merged model in one
  go, and `adapter_config.json` no longer changes between identical runs
  ([#34](https://github.com/Vinay-Umrethe/heretic/pull/34), Vinay Umrethe).
- `--collect-reproducibles` downloads the recorded revision and never leaves a
  half-written file behind
  ([#31](https://github.com/Vinay-Umrethe/heretic/pull/31), Daniel Luca).
- Configuration errors, including an unknown `model_action`, end with a non-zero
  exit status ([#38](https://github.com/Vinay-Umrethe/heretic/pull/38),
  kaixin liu).
- Flattened module input and output of some mixture-of-experts models (the
  shared expert of Qwen 3.5 and 3.6 MoE) is handled by the version of the fix
  that Heretic merged. It replaces the earlier draft Oathburn carried: a module
  whose input and output differ in dimensions is now rejected, a partial
  two-dimensional tensor raises an error that names the layer, component and
  module, and no forward hook is left behind after a failure
  ([#37](https://github.com/Vinay-Umrethe/heretic/pull/37), Vinay Umrethe,
  John Stockdale, Matt Van Horn).
- `--collect-reproducibles` names each stored file after the full commit hash,
  which can't be reconstructed from seven characters once a repository is
  deleted. An archive collected earlier keeps its short-named files; a later
  run stores those revisions once more under the full name
  ([#21](https://github.com/Vinay-Umrethe/heretic/pull/21), Vinay Umrethe).

### Study journal file names

- Study journal file names now end in a short hash of the model identifier, so
  two models whose sanitized names collide (for example the Hugging Face ID
  `user/repo` and a local directory `user.repo`) no longer share a journal:
  continuing a run used to silently replace the requested model with the one
  stored in the reused study. Existing journals are still found and resumed
  when they belong to the requested model; a journal belonging to a different
  model is left untouched.

### Qwen 4 and other models with custom tokenizer code

- Qwen 4 loads like any other model, with no extra settings:
  `oathburn Qwen/Qwen4-35B-A3B`. Its repository ships its tokenizer as Python
  code next to a standard copy in `tokenizer-compat`. Oathburn finds that copy
  by itself and loads it, and saves the image and video processors (standard
  classes) in place of the processor, so none of the repository's code runs.
- `tokenizer_subfolder` names the folder to load the tokenizer from when you
  want to choose it yourself; an empty string keeps the top of the repository.
  `processor_parts_only` saves the standard parts of a processor whose class is
  custom code. A configuration that sets them works as before.
- Allows `huggingface-hub` 2.x, which transformers 5.26 (the first release
  with Qwen 4) requires.
- Qwen 4 is part of the checks: two end-to-end tests on
  `tiny-random/qwen4-moe`, one with the default method and one with ARA, run
  with the unit tests on transformers 5.26.0 and huggingface-hub 2.6.0
  (`tests/newer-libraries`).

### Chat templates that print the date (gpt-oss)

- Models whose chat template prints the current date, such as gpt-oss, load
  with transformers 5.22.2 and newer. Oathburn renders these templates with a
  fixed date so that results don't depend on the day of the run; it now does so
  in a way that both older and newer releases accept.

### Stopping a run early

- `trial_stop_max_scores`: score limits that end the optimization early, for
  example `{ "Refusals" = 3, "KL divergence" = 0.1 }`. As soon as a trial
  finishes within every limit, no further trials are run. Off by default.
- `optimization_time_limit`: a number of seconds, counted from the start of the
  program, after which no new trial is started. The trial in progress
  finishes, at least one trial always runs, and the result is chosen from the
  trials completed by then. Off by default.
- When either one ends a run early, the progress file gets an
  `optimization_stopped` line with the reason (`score_limits` or
  `time_limit`), and the report's new `stopped_early` field carries the same
  reason (`null` when every trial ran). A run that reached its score limits
  counts as finished; one that ran out of time can be continued from its
  checkpoint. Trials added by hand afterwards always run.

### Unattended runs

- `progress_file`: appends one JSON line per run event (optimization started,
  each finished trial with its scores, trial selected, model saved), so another
  program can follow a run.
- `report_file`: after the model is saved, writes a JSON report with the
  selected trial's parameters, its scores next to the original model's, the
  saved files and the run time.
- `trial_selection_max_scores`: upper limits on scores when `trial_index`
  chooses a trial without a prompt, for example `{ "KL divergence" = 1.0 }`.
  Only trials within every limit are eligible; if none is, the trial closest
  to the limits is used and the report says so.
- `save_model_card` (default on): a locally saved model now gets the same
  model card (`README.md`) as an uploaded one: the base model's card with
  Oathburn's introduction, scores and tags. A missing base card or a network
  error only prints a warning; the saved model is kept.

## Oathburn 2.2.0 (unreleased; pre-releases 2.2.0rc1 and 2.2.0rc2 published)

2.2.0rc2 changes only documentation and the model card link: the README now
renders on PyPI with its graphics and working links, and model cards link to
Oathbreaker with campaign tags (`utm_source=huggingface`).

The first Oathburn release: Heretic 2.1.0, plus the pull requests that were
still open when Heretic was archived, under a new name.

### Fork

- Renamed the package to `oathburn` (`pip install oathburn`) and the command
  to `oathburn`.
- Compatibility with Heretic 2.x: configuration files, `HERETIC_` environment
  variables, built-in plugin paths, third-party plugins that `import heretic`,
  reproduce.json manifests and study checkpoints. See
  [docs/migrating-from-heretic.md](docs/migrating-from-heretic.md).
- `--collect-reproducibles` collects manifests tagged `oathburn` and `heretic`.
- Model cards name Oathburn and credit Heretic and Oathbreaker. New setting
  `oathbreaker_credit` (default `true`) drops the Oathbreaker link.
- Uploads are tagged `oathburn`, and the default repository name ends in
  `-oathburn`.

### From Heretic's pull request queue

Triage of all 35 open pull requests: [docs/stranded-pull-requests.md](docs/stranded-pull-requests.md).

- Configurable modifiable module paths (`layer_module_targets`), so new
  architectures can be supported from the configuration file
  ([#515](https://github.com/p-e-w/heretic/pull/515), Andrea Paletto).
- Capture two-dimensional MoE module activations, for example Qwen3.5/3.6 MoE
  shared experts ([#600](https://github.com/p-e-w/heretic/pull/600), Matt Van Horn).
- Keep the Chain-of-Thought recheck from adding reasoning text to the response
  prefix ([#501](https://github.com/p-e-w/heretic/pull/501), akushonkamen).
  This can change results for models that generate their own reasoning, such
  as Qwen3.
- Optionally re-score the top trials on merged models, which can score
  differently than the live LoRA they were selected by
  ([#495](https://github.com/p-e-w/heretic/pull/495), akushonkamen).
  Opt-in in Oathburn: set `n_merged_score_trials`, for example to 3.
- List public datasets in the model card when reproducibility information is
  shared ([#578](https://github.com/p-e-w/heretic/pull/578), Vinay Umrethe).
- Remember a validated Hugging Face token between uploads, in memory only
  ([#492](https://github.com/p-e-w/heretic/pull/492), Yi-111-a).
- Exit with an error when a predefined action fails
  ([#518](https://github.com/p-e-w/heretic/pull/518), benthecarman).
- Handle weight files without LFS information when reading hashes
  ([#497](https://github.com/p-e-w/heretic/pull/497), Woohyuck Jeong).
- One shared progress display for downloads, and clean shutdown on Ctrl+C
  ([#457](https://github.com/p-e-w/heretic/pull/457), umran666).
- Reject empty scorer prompt sets
  ([#408](https://github.com/p-e-w/heretic/pull/408), Bortlesboat).
- Dependency updates: certifi ([#591](https://github.com/p-e-w/heretic/pull/591)),
  nltk ([#577](https://github.com/p-e-w/heretic/pull/577)).

### Testing

All unit tests and the reproducibility test suite pass on CPU. GPU runs and
large MoE models have not been re-validated for this release yet; please report
any regressions.

## Earlier versions

Oathburn's history before 2.2.0 is Heretic's. See the
[Heretic releases](https://github.com/p-e-w/heretic/releases) for versions up
to 2.1.0.
