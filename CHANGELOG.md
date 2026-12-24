# Changelog

## Unreleased (2.3.0)

### Model loading and dtype fallback

- Model loading now stops trying remaining dtypes when a failure does not depend
  on dtype (such as missing dependencies, missing or gated Hugging Face
  repositories, unrecognized model architectures, or declined
  `trust_remote_code`).
- When model loading fails, the raised exception now lists each attempted dtype
  and its formatted error reason instead of discarding them, while preserving
  the underlying exception cause.

### Study journal file names

- Study journal file names now end in a short hash of the model identifier, so
  two models whose sanitized names collide (for example the Hugging Face ID
  `user/repo` and a local directory `user.repo`) no longer share a journal:
  continuing a run used to silently replace the requested model with the one
  stored in the reused study. Existing journals are still found and resumed
  when they belong to the requested model; a journal belonging to a different
  model is left untouched.

### Models with custom tokenizer code (Qwen 4)

- `tokenizer_subfolder`: loads the tokenizer from a folder of the model
  repository, such as Qwen 4's `tokenizer-compat`, whose standard tokenizer
  needs no code from the repository. Off by default.
- `processor_parts_only`: for a multimodal model whose processor class is
  custom code, saves its image and video processors (standard classes) instead
  of the processor. Off by default.
- Allows `huggingface-hub` 2.x, which transformers 5.26 (the first release
  with Qwen 4) requires. Tested with transformers 5.26.0, huggingface-hub
  2.6.0 and datasets 5.2.0; the unit tests pass, and a run on
  `tiny-random/qwen4-moe` with both settings above loads, modifies and saves
  the model.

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
