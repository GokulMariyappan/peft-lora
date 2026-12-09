import argparse
import json
import os
import subprocess
import time

import torch
import yaml
from datasets import load_from_disk
from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from adapter import build_adapter
from callbacks import LogToJsonl
from data_prep import make_prompt
from model_loader import load_base_model, load_tokenizer

METHODS = ["lora", "dora", "pissa"]


def git_commit():
    """Commit hash of the code used for this run (None if not a git repo)."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=here, text=True).strip()
    except Exception:
        return None


def validate(cfg):
    """Reject bad inputs before any model is loaded."""
    method = cfg["adapter"]["variant"]
    if method not in METHODS:
        raise ValueError("Unknown method '" + str(method) +
                         "'. Use lora, dora or pissa.")
    lr = cfg["training"]["learning_rate"]
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or lr <= 0:
        raise ValueError("Learning rate must be a positive number, got "
                         + str(lr) + ".")


def format_lr(lr):
    s = format(lr, ".0e")
    if float(s) != lr:
        s = str(lr)
    return s.replace("e-0", "e-")


def make_run_id(cfg):
    model = cfg["base_model"].split("/")[-1].lower()
    return "{}_{}_lr{}_seed{}".format(
        cfg["adapter"]["variant"], model,
        format_lr(cfg["training"]["learning_rate"]), cfg["seed"])


def tokenize_example(ex, tokenizer, max_length):
    prompt_ids = tokenizer(make_prompt(ex["query"]))["input_ids"]
    answer_ids = tokenizer(ex["response"],
                           add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]
    input_ids = (prompt_ids + answer_ids)[:max_length]
    # -100 means "ignore in the loss", so only the answer is learned
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels,
            "attention_mask": [1] * len(input_ids)}


def load_data(cfg, tokenizer):
    d = cfg["data"]
    train = load_from_disk(d["train_dir"])
    val = load_from_disk(d["val_dir"])
    n = cfg["training"].get("max_train_samples")
    if n:
        train = train.select(range(min(n, len(train))))

    def prep(ex):
        return tokenize_example(ex, tokenizer, d["max_length"])

    train = train.map(prep, remove_columns=train.column_names)
    val = val.map(prep, remove_columns=val.column_names)
    return {"train": train, "val": val}


def make_trainer(model, tokenizer, data, cfg, run_dir, micro, accum):
    t = cfg["training"]
    args = TrainingArguments(
        output_dir=os.path.join(run_dir, "checkpoints"),
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=accum,
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"],
        warmup_ratio=t["warmup_ratio"],
        num_train_epochs=t["epochs"],
        optim=t["optimizer"],
        fp16=True,
        logging_steps=t["logging_steps"],
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        save_strategy="steps",
        save_steps=t["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg["seed"],
        report_to=cfg["tracking"]["backend"],
        run_name=cfg["run_id"],
    )
    callbacks = [
        LogToJsonl(os.path.join(run_dir, "logs", "train_log.jsonl")),
        EarlyStoppingCallback(
            early_stopping_patience=t["early_stopping_patience"]),
    ]
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True,
                                      label_pad_token_id=-100)
    return Trainer(model=model, args=args, train_dataset=data["train"],
                   eval_dataset=data["val"], data_collator=collator,
                   callbacks=callbacks)


def main(cfg_path):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    cfg["run_id"] = make_run_id(cfg)
    set_seed(cfg["seed"])
    run_dir = os.path.join(cfg["output_root"], cfg["run_id"])
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)

    # Resume only if the saved config is identical. This stops a full run
    # from silently resuming the checkpoints of a short test.
    saved_cfg = os.path.join(run_dir, "config.yaml")
    new_cfg = yaml.safe_load(yaml.safe_dump(cfg))
    if os.path.exists(saved_cfg):
        with open(saved_cfg) as f:
            old_cfg = yaml.safe_load(f)
        if old_cfg != new_cfg:
            raise SystemExit(
                "Run folder " + run_dir + " already has a different "
                "config. Use another output_root or delete the folder.")
    with open(saved_cfg, "w") as f:
        yaml.safe_dump(cfg, f)

    os.environ["WANDB_PROJECT"] = cfg["tracking"]["project"]

    tokenizer = load_tokenizer(cfg["base_model"])
    data = load_data(cfg, tokenizer)
    model = load_base_model(cfg)
    model = build_adapter(model, cfg)

    # PiSSA changes the base weights, so keep the starting adapter. It is
    # needed later to save the final adapter in a form that works on the
    # original base model.
    is_pissa = cfg["adapter"]["variant"] == "pissa"
    init_dir = os.path.join(run_dir, "adapter_init")
    if is_pissa and not os.path.exists(init_dir):
        model.save_pretrained(init_dir)

    t = cfg["training"]
    micro, accum = t["micro_batch_size"], t["grad_accum_steps"]
    resume = None
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if os.path.isdir(ckpt_dir):
        resume = get_last_checkpoint(ckpt_dir)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    while True:
        trainer = make_trainer(model, tokenizer, data, cfg, run_dir,
                               micro, accum)
        try:
            trainer.train(resume_from_checkpoint=resume)
            break
        except torch.cuda.OutOfMemoryError:
            # halve the micro-batch, double accumulation: same batch size
            if micro == 1:
                raise
            micro, accum = micro // 2, accum * 2
            print("Out of memory. Retrying with micro-batch", micro,
                  "and accumulation", accum)
            torch.cuda.empty_cache()
    time_s = time.time() - start

    adapter_dir = os.path.join(run_dir, "adapter")
    if is_pissa:
        model.save_pretrained(
            adapter_dir, path_initial_model_for_weight_conversion=init_dir)
    else:
        model.save_pretrained(adapter_dir)

    history = trainer.state.log_history
    eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    train_losses = [h["loss"] for h in history if "loss" in h]
    metrics = {
        "run_id": cfg["run_id"],
        "method": cfg["adapter"]["variant"],
        "base_model": cfg["base_model"],
        "lr": t["learning_rate"],
        "n": len(data["train"]),
        "seed": cfg["seed"],
        "time_s": round(time_s, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "final_loss": train_losses[-1] if train_losses else None,
        "best_val_loss": min(eval_losses) if eval_losses else None,
        "steps": trainer.state.global_step,
        "trainable_params": sum(p.numel() for p in model.parameters()
                                if p.requires_grad),
        "micro_batch_size": micro,
        "grad_accum_steps": accum,
        "git_commit": git_commit(),
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    main(parser.parse_args().config)
