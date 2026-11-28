# Pull requests stranded by the Heretic archive

When Heretic was archived on 2026-11-28, 35 pull requests were still open.
This page records what Oathburn did with each one. Merged pull requests keep
their original commits and authors in the Git history.

"Deferred" means the change looks useful but no longer applies to the current
code, or needs testing on a GPU first. Rebased versions are welcome as pull
requests against Oathburn.

## Merged in 2.2.0

| PR | Author | Change |
| :- | :----- | :----- |
| [#600](https://github.com/p-e-w/heretic/pull/600) | Matt Van Horn | Capture two-dimensional MoE module activations (Qwen3.5/3.6 MoE shared experts) |
| [#578](https://github.com/p-e-w/heretic/pull/578) | Vinay Umrethe | List the datasets used in the model card, only when reproducibility information is shared and the datasets are public |
| [#515](https://github.com/p-e-w/heretic/pull/515) | Andrea Paletto (DonPalius) | Make the modifiable module paths configurable (`layer_module_targets`) |
| [#518](https://github.com/p-e-w/heretic/pull/518) | benthecarman | Exit with an error when a predefined action fails |
| [#501](https://github.com/p-e-w/heretic/pull/501) | akushonkamen | Keep the Chain-of-Thought recheck from adding reasoning text to the response prefix |
| [#497](https://github.com/p-e-w/heretic/pull/497) | Woohyuck Jeong | Handle weight files without LFS information when reading hashes |
| [#495](https://github.com/p-e-w/heretic/pull/495) | akushonkamen | Optionally re-score the top trials on merged models (opt-in in Oathburn, see below) |
| [#492](https://github.com/p-e-w/heretic/pull/492) | Yi-111-a | Remember a validated Hugging Face token between uploads, in memory only |
| [#457](https://github.com/p-e-w/heretic/pull/457) | umran666 | Share one Rich progress display across tqdm bars, and clean up on Ctrl+C |
| [#408](https://github.com/p-e-w/heretic/pull/408) | Bortlesboat | Reject empty scorer prompt sets |
| [#591](https://github.com/p-e-w/heretic/pull/591) | dependabot | Bump certifi |
| [#577](https://github.com/p-e-w/heretic/pull/577) | dependabot | Bump nltk |

Notes:

- **#495** re-scores trials by default upstream. Oathburn sets
  `n_merged_score_trials = 0` until it has been checked on large models, where
  each merge can take minutes and needs a full reload. Set it to 3 to try it.
- **#600 and #515** were written separately; Oathburn adds a small test fix so
  they work together.

## Deferred

| PR | Author | Change | Why deferred |
| :- | :----- | :----- | :----------- |
| [#559](https://github.com/p-e-w/heretic/pull/559) | Cursor Agent | Load GGUF checkpoints by dequantizing them | Large change to model loading with a new dependency; needs testing on real GGUF models |
| [#384](https://github.com/p-e-w/heretic/pull/384) | Petre | Capture residuals with forward hooks instead of `output_hidden_states` | Changes which hidden state is used for the last layer (before or after the final norm) on many models, which changes results |
| [#503](https://github.com/p-e-w/heretic/pull/503) | strangecreator | Streaming activation refresh for ARA | Conflicts with the current ARA code |
| [#451](https://github.com/p-e-w/heretic/pull/451) | AlisinaDevelo | Response logger plugins | Conflicts with the plugin system as merged |
| [#447](https://github.com/p-e-w/heretic/pull/447) | hpnyagman | Check saved and uploaded tensors against the source checkpoint | Conflicts with current export code |
| [#435](https://github.com/p-e-w/heretic/pull/435), [#434](https://github.com/p-e-w/heretic/pull/434) | ming | Better dtype fallback errors, no retries for unrecoverable dtype errors | Conflicts with current model loading; small enough to redo |
| [#433](https://github.com/p-e-w/heretic/pull/433) | Abdullah Mansour | Reproduce local datasets from a Hub source | Conflicts with current reproduction code |
| [#390](https://github.com/p-e-w/heretic/pull/390) | Petre | Adaptive per-method batch sizes instead of the startup benchmark | Conflicts; needs GPU benchmarking |
| [#388](https://github.com/p-e-w/heretic/pull/388) | umran666 | Write a model card when saving locally | Conflicts with current export code |
| [#182](https://github.com/p-e-w/heretic/pull/182) | shifusen329 | Handle FP8 weights in LoRA adapters and merging | Conflicts; relevant for FP8 checkpoints of large MoE models |
| [#166](https://github.com/p-e-w/heretic/pull/166) | cpagac | NemotronH support and multi-GPU memory calibration | Conflicts with the current model code |
| [#154](https://github.com/p-e-w/heretic/pull/154) | Spiky Moth | Detect and ignore massive activations | Conflicts with the current model code |
| [#151](https://github.com/p-e-w/heretic/pull/151) | cpagac | Evaluator division by zero; merging pre-quantized models | Conflicts; the division fix may still apply |
| [#138](https://github.com/p-e-w/heretic/pull/138) | Spiky Moth | Configurable parameter ranges | Conflicts with the modifier plugin system |
| [#378](https://github.com/p-e-w/heretic/pull/378) | Anurag Kanade | Diffusion LLM support (DiffusionGemma) | Conflicts; a large new feature |

## Not merged

| PR | Author | Change | Reason |
| :- | :----- | :----- | :----- |
| [#419](https://github.com/p-e-w/heretic/pull/419) | mad-cat-lon | LLM judge scorer | Sends harmful prompts and the modified model's answers to a third-party API, with a judge prompt that presents the task as safety training, which can break that provider's terms. It also adds a required dependency for every user. A judge running on a local or self-hosted model would be welcome. |
| [#410](https://github.com/p-e-w/heretic/pull/410), [#421](https://github.com/p-e-w/heretic/pull/421) | Philipp Emanuel Weidmann, umran666 | Earlier ARA module I/O branches | Superseded by the ARA implementation that was merged upstream |
| [#366](https://github.com/p-e-w/heretic/pull/366), [#148](https://github.com/p-e-w/heretic/pull/148) | umran666, mad-cat-lon | Keep the Hugging Face token between uploads | Superseded by #492 |
| [#314](https://github.com/p-e-w/heretic/pull/314) | Andrew Patrikalakis | Re-enable LoRA export | LoRA export is already available |
| [#257](https://github.com/p-e-w/heretic/pull/257) | Vitali Avagyan | Code graph badge | Out of scope for the fork |
