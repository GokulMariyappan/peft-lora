# Module 1 - Data pipeline and LoRA/QLoRA training (Group 1)

Trains LoRA, DoRA or PiSSA adapters on MetaMathQA for Qwen3-0.6B
(or Gemma-3-1B-IT). Needs a CUDA GPU (Colab T4) for training.
The CPU tests need no GPU.

## Run (Colab T4)
    pip install -r requirements.txt
    python src/data_prep.py --config configs/short_test.yaml
    wandb login                      # or set tracking.backend: mlflow
    python src/train.py --config configs/short_test.yaml   # 25-step check
    python src/train.py --config configs/full.yaml         # full run

Change `adapter.variant` (lora | dora | pissa) or `base_model` in the YAML.
Gemma needs `HF_TOKEN` in the environment. Never commit tokens.

## CPU tests (laptop, from this folder)
    python tests/test_module1.py

## Output
`<output_root>/<variant>_<model>_lr<lr>_seed<seed>/` with config.yaml,
adapter/, adapter_init/ (PiSSA), checkpoints/, logs/train_log.jsonl,
metrics.json (includes git_commit).
Short tests write to `runs/`, full runs to `runs_full/`. A run only
resumes if its saved config.yaml is identical to the current one.

## Status
Code written from the Week 7 design. Not yet validated on a GPU.
Results go in results/ only after real runs.

## Who did what
(fill in)
