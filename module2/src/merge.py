"""Merge a validated adapter into the unquantised base, check parity, export.

    python src/merge.py --from_selection            # the winner chosen by benchmark.py
    python src/merge.py --run_dir ../module1/runs/lora_qwen3-0.6b_lr2e-4_seed42

Procedure (design section 7):
  1. validate the Module 1 run; a raw PiSSA adapter is refused
  2. load the base in fp16 (fp32 on CPU) - never 4-bit, even for QLoRA adapters
  3. measure base+adapter (unmerged) on a fixed parity sample
  4. merge_and_unload(), measure again on the same sample
  5. export only if parity holds; otherwise keep the adapter and write MERGE_FLAGGED.json
  6. re-load the exported folder and confirm it reproduces the verified numbers
"""
import argparse
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_run
import gsm8k
import handover
import modeling
from m1_bridge import load_m1
from utils import (ROOT, env_versions, get_revision, git_commit, read_json, resolve,
                   sha256_file, sha256_text, write_json)

PROCEDURE = ("load base unquantised -> PeftModel.from_pretrained -> measure -> "
             "merge_and_unload -> measure -> compare -> save_pretrained(safetensors) -> reload check")


def measure(model, tok, rows, prompts, max_new, bs=4):
    st = modeling.answer_stats(model, rows, tok.pad_token_id, bs, keep_tokens=True)
    texts, _ = modeling.generate(model, tok, prompts, max_new, max(1, len(prompts)))
    return st, texts


def compare(before, after, texts_before, texts_after, tol, top1_min):
    ppl_rel = abs(after["ppl"] - before["ppl"]) / before["ppl"]
    lp = (after["gold_logprob"] - before["gold_logprob"]).abs()
    top1 = float((after["top1"] == before["top1"]).float().mean())
    ans_same = [gsm8k.extract_answer(a)[0] == gsm8k.extract_answer(b)[0]
                for a, b in zip(texts_before, texts_after)]
    passed = ppl_rel <= tol and top1 >= top1_min
    return {
        "passed": bool(passed),
        "ppl_unmerged": round(before["ppl"], 5), "ppl_merged": round(after["ppl"], 5),
        "ppl_rel_delta": round(ppl_rel, 6), "ppl_rel_tolerance": tol,
        "top1_agreement": round(top1, 5), "top1_agreement_min": top1_min,
        "max_abs_logprob_diff": round(float(lp.max()), 5),
        "mean_abs_logprob_diff": round(float(lp.mean()), 6),
        "generations_identical": sum(a == b for a, b in zip(texts_before, texts_after)),
        "generated_answers_identical": sum(ans_same),
        "n_generations": len(texts_before),
        "n_answer_tokens": int(before["n_tokens"]),
    }


def run_merge(rec, tok, rows, prompts, m1, mcfg, export_root, base_override=None,
              revision=None, max_new=96, device=None):
    """Returns (parity dict, export_dir or None)."""
    device = device or modeling.default_device()
    precision = "fp16"
    dtype_name = "float16" if device == "cuda" else "float32"
    tol = mcfg["ppl_rel_tol_fp16"] if device == "cuda" else mcfg["ppl_rel_tol_fp32"]
    out_dir = os.path.join(export_root, rec.run_id)

    base = modeling.load_model(base_override or rec.base_model, precision, revision, rec.adapter_dir,
                               device=device)
    before, texts_before = measure(base, tok, rows, prompts, max_new)
    merged = base.merge_and_unload().eval()
    after, texts_after = measure(merged, tok, rows, prompts, max_new)
    parity = compare(before, after, texts_before, texts_after, tol, mcfg["top1_agreement_min"])
    parity["comparison_dtype"] = dtype_name
    print(parity)

    if os.path.isdir(out_dir):   # never leave an old export beside a new verdict
        shutil.rmtree(out_dir)
    if not parity["passed"]:
        write_json(os.path.join(out_dir, "MERGE_FLAGGED.json"),
                   {"run_id": rec.run_id, "parity": parity,
                    "action": "merged model NOT exported; keep using the separate adapter"})
        del base, merged
        return parity, None

    os.makedirs(out_dir)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    # Reload the exported folder and confirm it reproduces what was verified.
    del base, merged
    reloaded = modeling.load_model(out_dir, precision, device=device)
    again = modeling.answer_stats(reloaded, rows, tok.pad_token_id, 4)
    roundtrip = abs(again["ppl"] - after["ppl"]) / after["ppl"]
    del reloaded
    parity["export_roundtrip_ppl_rel_delta"] = round(roundtrip, 8)
    if roundtrip > 1e-3:
        shutil.rmtree(out_dir)
        parity["passed"] = False
        write_json(os.path.join(out_dir, "MERGE_FLAGGED.json"),
                   {"run_id": rec.run_id, "parity": parity,
                    "action": "exported weights did not reproduce the verified model"})
        return parity, None

    meta = {
        "run_id": rec.run_id, "method": rec.method,
        "base_model": rec.base_model, "base_model_revision_at_merge": revision,
        "source_adapter": rec.adapter_dir, "adapter_sha256": sha256_file(rec.weights_path),
        "pissa_converted_adapter": rec.pissa_converted,
        "merge_procedure": PROCEDURE, "merge_dtype": dtype_name,
        "parity_sample_id": sha256_text([m for m in prompts] + [str(len(rows))] + [str(r["input_ids"]) for r in rows]),
        "parity": parity,
        "prompt_template": m1.prompt_template,        # lets serving work without Module 1
        "answer_marker": gsm8k.MARKER,
        "training": {"seed": rec.cfg.get("seed"), "lr": rec.metrics.get("lr"),
                     "module1_git_commit": rec.metrics.get("git_commit")},
        "versions": env_versions(), "module2_git_commit": git_commit(),
    }
    write_json(os.path.join(out_dir, "merge_meta.json"), meta)
    return parity, out_dir


def find_run_dir(run_id, roots):
    for d in handover.discover_runs(roots):
        if os.path.basename(d) == run_id:
            return d
    raise SystemExit("Run '%s' not found under %s" % (run_id, roots))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "benchmark.yaml"))
    ap.add_argument("--run_dir")
    ap.add_argument("--from_selection", action="store_true", help="merge the run in results/selection.json")
    ap.add_argument("--base_model", help="load this model instead of the config's base_model")
    ap.add_argument("--max_new", type=int, default=96)
    args = ap.parse_args(argv)
    if bool(args.run_dir) == bool(args.from_selection):
        raise SystemExit("Choose exactly one of --run_dir or --from_selection")

    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    results_dir = resolve(cfg.get("results_dir", "results"), ROOT)
    export_root = resolve(cfg.get("export_dir", "exports"), ROOT)
    roots = [resolve(r, ROOT) for r in cfg.get("runs_roots", [])]

    run_dir = args.run_dir
    if args.from_selection:
        sel_path = os.path.join(results_dir, "selection.json")
        if not os.path.isfile(sel_path):
            raise SystemExit("No selection.json - run benchmark.py first.")
        sel = read_json(sel_path)
        if not sel.get("winner_run_id"):
            raise SystemExit("Selection has no winner (status: %s)." % sel["status"])
        print("Selection status: %s -> %s" % (sel["status"], sel["winner_run_id"]))
        for n in sel.get("notes", []):
            print("  note:", n)
        run_dir = find_run_dir(sel["winner_run_id"], roots)

    try:
        rec = handover.load_run(run_dir)
    except handover.RawPissaError as exc:
        raise SystemExit("REFUSED: %s" % exc)
    except handover.HandoverError as exc:
        raise SystemExit("Cannot merge: %s" % exc)

    m1 = load_m1(resolve(cfg.get("m1_root", "../module1"), ROOT))
    ev, mc = dict(cfg["evaluation"]), cfg["merge"]
    base_model = args.base_model or rec.base_model
    revision = cfg.get("base_revision") or get_revision(base_model)
    tok = modeling.load_tokenizer(base_model, revision)
    ev_small = {**ev, "val_n": mc["parity_val_n"], "gsm8k_n": mc["parity_gen_n"]}
    data = eval_run.prepare_eval_data(m1, tok, rec.cfg, ev_small)

    parity, out = run_merge(rec, tok, data.val_rows, data.prompts, m1, mc, export_root,
                            args.base_model, revision, args.max_new)
    if out is None:
        raise SystemExit("Parity FAILED - merged model not exported; adapter stays separate.")
    print("Exported verified merged model ->", out)


if __name__ == "__main__":
    main()
