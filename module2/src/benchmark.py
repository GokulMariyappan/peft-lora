"""Benchmark runner: evaluate every finished Module 1 run, compare, select.

    python src/benchmark.py --config configs/benchmark.yaml
    python src/benchmark.py --runs ../module1/runs/lora_qwen3-0.6b_lr2e-4_seed42 ...

A run that fails validation or evaluation is recorded in FAILED.json and the
benchmark continues with the other runs (N3).
"""
import argparse
import os
import sys
import traceback

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_run
import handover
import modeling
import report
from m1_bridge import load_m1
from utils import ROOT, get_revision, resolve, write_json


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def record_failure(results_dir, run_id, stage, exc):
    print("  FAILED (%s): %s: %s" % (stage, type(exc).__name__, exc))
    write_json(os.path.join(results_dir, run_id, "FAILED.json"),
               {"run_id": run_id, "stage": stage, "error_type": type(exc).__name__,
                "message": str(exc), "trace_tail": traceback.format_exc().splitlines()[-6:]})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "benchmark.yaml"))
    ap.add_argument("--runs", nargs="*", help="explicit Module 1 run folders (default: scan runs_roots)")
    ap.add_argument("--methods", nargs="*", help="only these methods")
    ap.add_argument("--base_model", help="load this model instead of the config's base_model "
                                         "(e.g. a local copy); the adapter metadata check still uses config.yaml")
    ap.add_argument("--n_gsm", type=int, help="evaluate only the first N GSM8K questions (quick check)")
    ap.add_argument("--precision", choices=["fp16", "4bit"])
    ap.add_argument("--no_base", action="store_true", help="skip the untouched-base reference")
    ap.add_argument("--force", action="store_true", help="ignore cached results")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ev = dict(cfg["evaluation"])
    if args.n_gsm:
        ev["gsm8k_n"] = args.n_gsm
    if args.precision:
        ev["precision"] = args.precision
    m1 = load_m1(resolve(cfg.get("m1_root", "../module1"), ROOT))
    results_dir = resolve(cfg.get("results_dir", "results"), ROOT)
    os.makedirs(results_dir, exist_ok=True)

    roots = [resolve(r, ROOT) for r in cfg.get("runs_roots", [])]
    run_dirs = args.runs if args.runs else handover.discover_runs(roots)
    if not run_dirs:
        raise SystemExit("No Module 1 runs found in %s. Train something with Module 1 first." % roots)

    # ---- 1. load and validate (cheap, no GPU)
    print("Found %d run folder(s)" % len(run_dirs))
    recs = []
    for d in run_dirs:
        run_id = os.path.basename(os.path.normpath(d))
        try:
            rec = handover.load_run(d)
            if args.methods and rec.method not in args.methods:
                continue
            for w in rec.warnings:
                print("  warning [%s]: %s" % (run_id, w))
            recs.append(rec)
            print("  ok       %s" % run_id)
        except handover.HandoverError as exc:
            print("  rejected %s" % run_id)
            record_failure(results_dir, run_id, "validation", exc)
    if not recs:
        report.write_report(results_dir, {})
        raise SystemExit("No valid runs to evaluate (see FAILED.json files in %s)." % results_dir)

    bases = sorted({r.base_model for r in recs})
    if len(bases) > 1:
        raise SystemExit("Runs use different base models %s. Compare one base model at a time "
                         "(--runs or --methods to narrow down)." % bases)
    warnings = handover.comparability_warnings(recs)
    for w in warnings:
        print("FAIRNESS WARNING:", w)
    write_json(os.path.join(results_dir, "benchmark_meta.json"),
               {"comparability_warnings": warnings, "runs": [r.run_id for r in recs]})

    # ---- 2. shared data, evaluated once per method / run
    base_model = args.base_model or bases[0]
    revision = cfg.get("base_revision") or get_revision(base_model)
    tok = modeling.load_tokenizer(base_model, revision)
    data = eval_run.prepare_eval_data(m1, tok, recs[0].cfg, ev)
    print("Eval data: %d GSM8K questions, %d validation examples, precision %s"
          % (len(data.gsm), len(data.val_rows), ev["precision"]))

    if not args.no_base:
        print("[base] %s" % base_model)
        try:
            eval_run.evaluate_base(base_model, tok, data, ev, results_dir, revision,
                                   recs[0].cfg.get("quantization"), args.force)
        except Exception as exc:  # the reference is optional; never stop the benchmark for it
            record_failure(results_dir, "base_" + base_model.split("/")[-1].lower(), "evaluation", exc)

    for rec in recs:
        print("[%s]" % rec.run_id)
        try:
            eval_run.evaluate_run(rec, tok, data, ev, results_dir, args.base_model, revision, args.force)
            failed = os.path.join(results_dir, rec.run_id, "FAILED.json")
            if os.path.isfile(failed):
                os.remove(failed)   # stale failure from an earlier attempt
        except Exception as exc:
            record_failure(results_dir, rec.run_id, "evaluation", exc)

    # ---- 3. compare and select
    md, sel = report.write_report(results_dir, {"comparability_warnings": warnings})
    print("\n" + md)
    print("Selection status: %s -> %s" % (sel["status"], sel.get("winner_run_id")))
    print("Written to", results_dir)


if __name__ == "__main__":
    main()
