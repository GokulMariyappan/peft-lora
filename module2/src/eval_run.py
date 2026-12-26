"""Evaluate one Module 1 adapter (or the untouched base model).

Metrics (design section 6):
  * GSM8K accuracy, greedy decoding, same prompt as training (flexible = primary, strict = format-aware)
  * answer-token perplexity on Module 1's held-out validation split
  * efficiency: adapter size/params, evaluation peak GPU memory, generation speed;
    training time / memory are copied from Module 1's metrics.json, not re-measured.
Everything is written to <results>/<run_id>/ - Module 1's run folder is never touched.
"""
import os
import time
from dataclasses import dataclass

import torch
from datasets import load_from_disk

import gsm8k
import modeling
from handover import RunRecord
from utils import (env_versions, git_commit, get_revision, resolve, sha256_file,
                   sha256_text, write_csv, write_json)


@dataclass
class EvalData:
    val_rows: list          # tokenised with Module 1's tokenize_example
    val_sha: str
    gsm: list               # [{id, question, gold}]
    gsm_sha: str
    prompts: list
    prompt_template: str
    max_length: int


def prepare_eval_data(m1, tok, run_cfg, ev):
    """Held-out data, identical for every method."""
    d = run_cfg["data"]
    val_dir = resolve(d["val_dir"], m1.root)
    if not os.path.isdir(val_dir):
        raise FileNotFoundError("Module 1 validation split not found: %s "
                                "(run data_prep.py in Module 1 first)" % val_dir)
    val = load_from_disk(val_dir)
    if ev.get("val_n"):
        val = val.select(range(min(ev["val_n"], len(val))))
    max_len = d["max_length"]
    val_rows = [m1.tokenize_example(ex, tok, max_len) for ex in val]
    val_sha = sha256_text(q + "\n" + r for q, r in zip(val["query"], val["response"]))

    gsm = gsm8k.load_gsm8k(ev.get("gsm8k_n"), ev.get("gsm8k_file"))
    gsm_sha = sha256_text("%s\n%s" % (g["question"], g["gold"]) for g in gsm)
    prompts = [m1.make_prompt(g["question"]) for g in gsm]
    return EvalData(val_rows, val_sha, gsm, gsm_sha, prompts, m1.prompt_template, max_len)


def settings_key(ev, data, precision, adapter_sha):
    return sha256_text([str(adapter_sha), precision, str(len(data.gsm)), str(len(data.val_rows)),
                        str(ev["max_new_tokens"]), data.val_sha, data.gsm_sha,
                        data.prompt_template])


def evaluate_model(model, tok, data, ev):
    """Run both metrics on an already-loaded model. Returns (summary, per_question)."""
    t0 = time.time()
    stats = modeling.answer_stats(model, data.val_rows, tok.pad_token_id, ev.get("ppl_batch_size", 4))
    ppl_s = time.time() - t0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    texts, new_tokens = modeling.generate(model, tok, data.prompts, ev["max_new_tokens"],
                                          ev.get("gen_batch_size", 16))
    gen_s = time.time() - t0
    peak = (round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
            if torch.cuda.is_available() else None)

    per_q, flex, strict, marker = [], [], [], []
    for g, text in zip(data.gsm, texts):
        pred_flex, pred_strict = gsm8k.extract_answer(text)
        c_flex = gsm8k.is_correct(pred_flex, g["gold"])
        c_strict = gsm8k.is_correct(pred_strict, g["gold"])
        flex.append(int(c_flex))
        strict.append(int(c_strict))
        marker.append(int(pred_strict is not None))
        per_q.append({"id": g["id"], "gold": g["gold"], "pred": pred_flex, "pred_strict": pred_strict,
                      "correct": c_flex, "correct_strict": c_strict, "question": g["question"],
                      "generation": text})
    summary = {
        "gsm8k": {
            "n": len(per_q),
            "accuracy": round(gsm8k.accuracy(flex), 2),            # flexible = primary
            "accuracy_ci95": gsm8k.bootstrap_ci(flex),
            "accuracy_strict": round(gsm8k.accuracy(strict), 2),
            "marker_rate": round(gsm8k.accuracy(marker), 2),       # % outputs ending 'The answer is:'
            "correct_flags": flex,                                  # for paired comparison later
        },
        "val_perplexity": round(stats["ppl"], 4),
        "n_val": len(data.val_rows),
        "n_val_answer_tokens": stats["n_tokens"],
        "eval_peak_gpu_gb": peak,
        "gen_tokens_per_s": round(new_tokens / gen_s, 1) if gen_s > 0 else None,
        "eval_seconds": {"perplexity": round(ppl_s, 1), "generation": round(gen_s, 1)},
    }
    return summary, per_q


def _write_outputs(out_dir, summary, per_q, n_samples):
    write_json(os.path.join(out_dir, "eval.json"), summary)
    write_json(os.path.join(out_dir, "predictions.json"), per_q)
    # Same first questions for every method -> comparable qualitative review.
    write_csv(os.path.join(out_dir, "samples.csv"), per_q[:n_samples])


def _common(ev, data, precision, base_model, revision):
    return {
        "base_model": base_model,
        "base_model_revision_at_eval": revision,
        "eval_precision": precision,
        "decoding": {"do_sample": False, "max_new_tokens": ev["max_new_tokens"],
                     "gen_batch_size": ev.get("gen_batch_size", 16)},
        "primary_metric": "gsm8k.accuracy (flexible extraction)",
        "data": {"gsm8k_sha256": data.gsm_sha, "val_sha256": data.val_sha,
                 "n_gsm8k": len(data.gsm), "n_val": len(data.val_rows),
                 "val_split": "Module 1 held-out validation split",
                 "prompt_template": data.prompt_template, "max_length": data.max_length},
        "env": env_versions(),
        "module2_git_commit": git_commit(),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def evaluate_run(rec: RunRecord, tok, data, ev, results_dir, base_override=None, revision=None, force=False):
    """Evaluate one validated Module 1 run. Returns the eval.json dict."""
    precision = ev["precision"]
    out_dir = os.path.join(results_dir, rec.run_id)
    adapter_sha = sha256_file(rec.weights_path)
    key = settings_key(ev, data, precision, adapter_sha)
    eval_path = os.path.join(out_dir, "eval.json")
    if os.path.isfile(eval_path) and not force:
        from utils import read_json
        old = read_json(eval_path)
        if old.get("settings_key") == key:
            print("  cached result reused (same adapter and settings)")
            return old

    base = base_override or rec.base_model
    model = modeling.load_model(base, precision, revision, rec.adapter_dir,
                                quant=rec.cfg.get("quantization"))
    try:
        base_total, lora_params = modeling.count_params(model)
        summary, per_q = evaluate_model(model, tok, data, ev)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    m = rec.metrics
    trained = m.get("trainable_params")
    summary.update(_common(ev, data, precision, rec.base_model, revision))
    summary.update({
        "kind": "adapter",
        "run_id": rec.run_id,
        "method": rec.method,
        "settings_key": key,
        "adapter_sha256": adapter_sha,
        "warnings": rec.warnings,
        "efficiency": {
            "trainable_params_training": trained,                     # Module 1 measurement
            "trainable_pct_of_base": round(100.0 * trained / base_total, 4) if trained and base_total else None,
            "adapter_params_file": rec.adapter_params_file,           # x2 for converted PiSSA
            "adapter_size_bytes": os.path.getsize(rec.weights_path),
            "base_params": base_total,
            "train_time_s": m.get("time_s"),                          # Module 1 measurement
            "train_steps": m.get("steps"),
            "train_s_per_step": round(m["time_s"] / m["steps"], 3) if m.get("time_s") and m.get("steps") else None,
            "train_peak_gpu_gb": m.get("peak_gpu_gb"),                # Module 1 measurement
            "train_precision": rec.cfg.get("quantization", {}).get("precision"),
        },
        "training": {"seed": rec.cfg.get("seed"), "lr": m.get("lr"), "n_train": m.get("n"),
                     "final_loss": m.get("final_loss"), "best_val_loss": m.get("best_val_loss"),
                     "micro_batch_size": m.get("micro_batch_size"),
                     "grad_accum_steps": m.get("grad_accum_steps"),
                     "module1_git_commit": m.get("git_commit"),
                     "adapter": {"r": rec.adapter_cfg["r"], "alpha": rec.adapter_cfg["lora_alpha"],
                                 "pissa_converted": rec.pissa_converted}},
    })
    _write_outputs(out_dir, summary, per_q, ev.get("n_samples", 20))
    g = summary["gsm8k"]
    print("  GSM8K %.2f%% (strict %.2f%%, marker %.0f%%)  val ppl %.3f  [%s]" % (
        g["accuracy"], g["accuracy_strict"], g["marker_rate"], summary["val_perplexity"], precision))
    return summary


def evaluate_base(base_model, tok, data, ev, results_dir, revision=None, quant=None, force=False):
    """The untouched base model, same prompt and decoding: the 'does fine-tuning help' reference."""
    precision = ev["precision"]
    run_id = "base_" + base_model.rstrip("/").split("/")[-1].lower()
    out_dir = os.path.join(results_dir, run_id)
    key = settings_key(ev, data, precision, "base:" + base_model)
    eval_path = os.path.join(out_dir, "eval.json")
    if os.path.isfile(eval_path) and not force:
        from utils import read_json
        old = read_json(eval_path)
        if old.get("settings_key") == key:
            print("  cached result reused")
            return old
    model = modeling.load_model(base_model, precision, revision, None, quant=quant)
    try:
        base_total, _ = modeling.count_params(model)
        summary, per_q = evaluate_model(model, tok, data, ev)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary.update(_common(ev, data, precision, base_model, revision))
    summary.update({"kind": "base", "run_id": run_id, "method": "base", "settings_key": key,
                    "efficiency": {"base_params": base_total}})
    _write_outputs(out_dir, summary, per_q, ev.get("n_samples", 20))
    g = summary["gsm8k"]
    print("  GSM8K %.2f%% (strict %.2f%%)  val ppl %.3f" % (g["accuracy"], g["accuracy_strict"], summary["val_perplexity"]))
    return summary
