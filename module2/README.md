# Module 2 - Evaluation, comparison, merging and serving (Group 2)

Module 2 starts where Module 1 stops: it takes the **finished run folders** Module 1 writes
(`module1/runs*/<variant>_<model>_lr<lr>_seed<seed>/`), checks them, evaluates each adapter
on the held-out GSM8K test set, compares LoRA / DoRA / PiSSA, merges the selected adapter and
serves the merged model. It does **not** build datasets, prompts, PEFT configs or train anything -
that is all Module 1. Module 1's folders are read-only inputs; everything Module 2 writes goes
to `module2/results/` and `module2/exports/`.

```
module2/
  configs/benchmark.yaml   paths + evaluation/merge settings (one place)
  src/
    m1_bridge.py   imports Module 1's make_prompt + tokenize_example (single source of truth)
    handover.py    reads/validates a Module 1 run folder; fairness check across runs
    gsm8k.py       GSM8K loading, answer extraction, accuracy, bootstrap CIs
    modeling.py    model + adapter loading, greedy generation, answer-token NLL
    eval_run.py    evaluates one adapter / the base model -> results/<run_id>/
    report.py      comparison table + method selection (reads results only)
    benchmark.py   runner: validate -> evaluate each run (failures isolated) -> report
    merge.py       merge + parity gate + export + reload check
    serve.py       generate()/health() service, optional HTTP endpoint
  tests/test_module2.py   CPU tests; fixtures are built with Module 1's own code
```

## Run (Colab T4, `module1/` and `module2/` side by side)

```bash
pip install -r requirements.txt
python tests/test_module2.py                        # CPU, no downloads
python src/benchmark.py --n_gsm 50                  # quick first pass on 50 GSM8K questions
python src/benchmark.py                             # full: 1,319 questions
python src/merge.py --from_selection                # merge the run chosen in results/selection.json
python src/serve.py --model_dir exports/<run_id>    # GET /health, POST /generate
```
Useful flags: `--runs <dir> ...` (specific runs), `--methods lora dora`, `--precision 4bit`,
`--no_base`, `--force`. Results are cached per adapter + settings, so a Colab disconnect only
costs the run in progress. If Module 1 is somewhere else, set `m1_root` in the config or `MODULE1_ROOT`.

## What it checks before evaluating a run (src/handover.py)

`config.yaml` present and the method supported (lora/dora/pissa); `metrics.json` present
(Module 1 writes it last, so no file = unfinished run); `adapter_config.json` agrees with
`config.yaml` (base model, target modules, rank, alpha, dropout, DoRA flag); the safetensors
tensors have the right shapes and cover exactly the target modules (a parameter count that disagrees
with Module 1's `trainable_params` is reported as a warning). A bad run is recorded in `results/<run_id>/FAILED.json` and the
others continue.

**PiSSA:** Module 1 saves the *converted* adapter, and PEFT then doubles `r` and `lora_alpha`
(8 -> 16, 16 -> 32) and writes `init_lora_weights=True` (it does so on every save, so that field
cannot identify a raw adapter). Module 2 therefore expects `2*r` for PiSSA and refuses an adapter
whose `r` still equals the training `r`. The converted adapter's file is about 2x a LoRA file; the
table reports the training-time parameter count and explains the size difference.

## What it measures

- **GSM8K accuracy** - greedy decoding, Module 1's exact prompt, same questions/settings for every method.
  *Flexible* (marker `The answer is:` if present, else last number) is the primary metric; *strict*
  (marker required) and the share of outputs that use the marker are also reported. Outputs without a number are wrong, not dropped.
- **Validation perplexity** - answer tokens only, on Module 1's held-out validation split.
  Module 1 uses that split for early stopping/best-checkpoint choice, so treat it as a diagnostic;
  GSM8K is the clean test.
- **Efficiency** - adapter size/params (measured here); training time, steps, peak GPU memory
  (copied from Module 1's `metrics.json`, not re-measured).
- **Baseline** - the untouched base model on the same test, so "did fine-tuning help" is answered.

Evaluation runs every method in the same precision (default fp16, which is also the precision of the
merged model); `--precision 4bit` evaluates as QLoRA trained.

## Selection rule

Highest GSM8K accuracy. Two methods count as **tied** if the 95% paired-bootstrap interval of their
accuracy difference (same questions) contains 0 (with several seeds: means closer than the seed std).
A tie is reported as a tie; the lowest training memory only decides which one is carried to merging.
With several seeds per method, the representative run is picked on validation loss, never on GSM8K.

## Merge gate

fp16 (fp32 on CPU) base, never 4-bit. Unmerged vs merged on the same fixed sample: relative perplexity
change must be <= 1% in fp16 (0.1% in fp32) and >= 98% of answer-token argmaxes unchanged. Max log-prob
difference and greedy-generation agreement are recorded. On failure nothing is exported and
`exports/<run_id>/MERGE_FLAGGED.json` is written. On success the folder holds `model.safetensors`,
tokenizer, and `merge_meta.json` (base model + revision, adapter sha256, parity numbers, versions, git commits,
prompt template); the export is reloaded and re-checked before `merge_meta.json` is written.

## Known limits

- GPU paths (fp16 on CUDA, 4-bit loading) have **not** been run - the tests ran on CPU with a tiny random Qwen3.
  Run `--n_gsm 50` first and lower `gen_batch_size` if the T4 runs out of memory. Full-run time is not yet measured.
- Module 1 does not record the base-model revision; Module 2 records the revision at evaluation time and says so.
- One seed per method means no seed-to-seed variance; the report states this.
- Training time per step = total wall time / steps (includes evaluation/checkpointing; only the last session if a run was resumed).
- See `docs/REVISION_NOTES.md` for issues to raise with Group 1.
