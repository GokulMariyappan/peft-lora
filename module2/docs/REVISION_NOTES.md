# Module 2 revision notes - after Module 1 was implemented

## 1. What was removed, and why

The first Module 2 code was written before Module 1 existed, so it rebuilt Module 1's job.
It is replaced, not patched.

| Old Module 2 | Why it went |
|---|---|
| `train_short.py`, `registry.py` (LoRA/DoRA/rsLoRA/PiSSA training + PEFT configs + param counts) | Module 1 trains and builds the configs (`adapter.py`, `train.py`). Module 2 only validates what Module 1 saved. |
| Own dataset builder (5,000/500 split, `data/*.jsonl`) in `common.py` | Module 1 owns the data (`data_prep.py`, 95/5 split, GSM8K overlap removed). Module 2 reads Module 1's validation split. |
| Own prompt (`...end with 'The answer is: <number>'`) | Training used a different prompt. Evaluating with another one would invalidate results. Now imported from Module 1. |
| `Qwen3-0.6B-Base`, `rsLoRA`, r=16 | Module 1 uses `Qwen/Qwen3-0.6B` (the post-trained model), r=8, and only lora/dora/pissa. |
| Expected `run_config.yaml`, `manifest.json`, `base_precision`, `pissa_converted` | Module 1 writes `config.yaml` and `metrics.json` only. Everything is now derived from those plus `adapter_config.json`. |
| Wrote `eval.json` etc. inside the run folder | Module 1's folders are now read-only; outputs go to `module2/results/`. |
| PiSSA 4-bit -> fp16 fallback | Training is Module 1's; see issue A below. |

Kept and improved: evaluation, merge with parity check, results table, artifact audit idea (now covered by `handover.py`).
Added from the design doc and missing before: failure isolation per run (N3), baseline row, comparison + selection with a declared rule,
efficiency and reproducibility metadata (N1), inference service (F7).

## 2. Mismatches between the Module 2 design PDF and what Module 1 really does

| Design PDF says | Module 1 reality | Handled by |
|---|---|---|
| Prompt ends `### Response:` | `### Answer:` | prompt imported from Module 1 |
| LoRA example r=16 | r=8, alpha 16 | read from each run's files |
| `run_config.yaml` or `config.yaml` (to agree) | `config.yaml` | `handover.load_run` |
| Module 2 builds the method's PEFT config (F1) | Module 1 does (`create_configs`) | Module 2 validates instead |
| PiSSA "check whether converted" | converted adapter has **r and alpha doubled** | explicit check in `handover.py` |
| Perplexity metric undefined data | Module 1 validation split, answer tokens | `eval_run.py` |
| Time/step "use Group-1 logs" | `metrics.json` has `time_s` and `steps` | s/step = time_s / steps |

## 3. Issues to raise with Group 1 (found while bridging)

**A. PiSSA cannot start with Module 1's default config (high).** Both YAMLs default to `precision: 4bit`.
PEFT's `pissa_init` raises `TypeError` unless the base weight is fp32/fp16/bf16 (checked in PEFT 0.22's source, `tuners/lora/layer.py`; not executed on a
4-bit model here). The Week 7 checklist expects a PiSSA run to start, so their earlier benchmark probably used 16-bit.
Decide one of: run PiSSA with `precision: 16bit`, or run all three methods in 16-bit. Mixing precisions is allowed
but makes training memory/time non-comparable; Module 2 warns about it automatically.

**B. Base-model revision is not recorded (medium).** The design requires it. Suggest adding the resolved commit hash (`huggingface_hub.model_info(name).sha`) to `metrics.json`.

**C. `time_s` after a resume (low).** It covers only the final session, and includes eval/checkpoint time. Fine for ranking only if no run was resumed.

**D. Validation split is used for early stopping (note).** Validation perplexity is therefore a diagnostic; GSM8K accuracy is the clean metric.

**E. "Base" is the post-trained Qwen3-0.6B.** The no-fine-tuning row measures that model, not a raw pre-trained one.

## 4. Verified vs not verified

Verified on CPU (15 checks in `tests/test_module2.py`), with fixtures made by Module 1's own `build_adapter` and save calls:
handover accepts real lora/dora/pissa output and rejects unfinished, unknown-method, raw-PiSSA, wrong-base, wrong-rank and missing-weights runs;
a converted PiSSA adapter on the original base reproduces the trained PiSSA model; answer-only perplexity matches HF's masked loss;
benchmark isolates a failing run and caches; merge parity passes for all three methods, **fails when the merge is sabotaged**, and withholds export;
the service loads an export and refuses one without passed parity.

Not verified: anything on a GPU (fp16 CUDA, 4-bit loading, generation speed and memory), real GSM8K/Qwen3 results, wall-clock time of a full benchmark.
