"""Comparison table and method selection, built only from measured results.

Nothing here runs a model: it reads <results>/<run_id>/eval.json (written by
eval_run.py) and FAILED.json. A cell without a measurement stays empty (N4).
"""
import os
import statistics

import gsm8k
from utils import human_bytes, read_json, write_csv, write_json

METHOD_ORDER = ["lora", "dora", "pissa"]


def load_results(results_dir):
    base, adapters, failures = None, [], []
    if not os.path.isdir(results_dir):
        return base, adapters, failures
    for name in sorted(os.listdir(results_dir)):
        d = os.path.join(results_dir, name)
        if os.path.isfile(os.path.join(d, "eval.json")):
            ev = read_json(os.path.join(d, "eval.json"))
            if ev.get("kind") == "base":
                base = ev
            else:
                adapters.append(ev)
        elif os.path.isfile(os.path.join(d, "FAILED.json")):
            failures.append(read_json(os.path.join(d, "FAILED.json")))
    return base, adapters, failures


def _order(m):
    return METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER)


def group_by_method(adapters):
    groups = {}
    for ev in adapters:
        groups.setdefault(ev["method"], []).append(ev)
    return dict(sorted(groups.items(), key=lambda kv: _order(kv[0])))


def representative(runs):
    """The run that stands for a method when it has several seeds.

    Chosen on VALIDATION data (Module 1's best_val_loss, else our val perplexity),
    never on GSM8K, so the test set is not used to pick a seed.
    """
    def key(ev):
        t = ev.get("training", {})
        return (t.get("best_val_loss") if t.get("best_val_loss") is not None else float("inf"),
                ev["val_perplexity"])
    return min(runs, key=key)


def _stats(runs):
    accs = [r["gsm8k"]["accuracy"] for r in runs]
    return {"n": len(accs), "mean": statistics.mean(accs),
            "std": statistics.stdev(accs) if len(accs) > 1 else None}


def select_best(adapters):
    """Declared criterion: highest GSM8K accuracy; ties -> lowest training peak GPU memory.

    Two methods are tied when
      * every method has one run: the paired-bootstrap 95% interval of the accuracy
        difference (same questions) contains 0;
      * some method has several seeds: the means differ by less than the larger seed std.
    A tie is reported as a tie; memory only decides which one is carried to merging.
    """
    groups = group_by_method(adapters)
    out = {"criterion": "highest GSM8K accuracy (flexible); ties broken by lowest training peak GPU memory",
           "methods": {}, "notes": []}
    if not groups:
        out.update(status="no_candidates", winner_run_id=None, winner_method=None)
        return out

    stats = {m: _stats(rs) for m, rs in groups.items()}
    reps = {m: representative(rs) for m, rs in groups.items()}
    for m, rs in groups.items():
        out["methods"][m] = {**stats[m], "runs": [r["run_id"] for r in rs], "representative": reps[m]["run_id"]}

    leader = max(stats, key=lambda m: stats[m]["mean"])
    tied = [leader]
    single = all(s["n"] == 1 for s in stats.values())
    for m in groups:
        if m == leader:
            continue
        if single:
            ci = gsm8k.paired_diff_ci(reps[leader]["gsm8k"]["correct_flags"], reps[m]["gsm8k"]["correct_flags"])
            out["methods"][m]["diff_vs_leader_ci95"] = [-ci[1] + 0.0, -ci[0] + 0.0]   # acc(m) - acc(leader)
            if ci[0] <= 0 <= ci[1]:
                tied.append(m)
        else:
            sd = max([s["std"] for s in stats.values() if s["std"] is not None] or [0.0])
            if stats[leader]["mean"] - stats[m]["mean"] <= sd:
                tied.append(m)
    out["leader"] = leader

    if len(tied) == 1:
        out.update(status="winner" if len(groups) > 1 else "single_candidate",
                   winner_method=leader, winner_run_id=reps[leader]["run_id"])
        if len(groups) == 1:
            out["notes"].append("Only one method has results; nothing to compare against.")
    else:
        out["tied_methods"] = tied
        mem = {m: reps[m].get("efficiency", {}).get("train_peak_gpu_gb") for m in tied}
        precs = {reps[m].get("efficiency", {}).get("train_precision") for m in tied}
        if all(v is not None for v in mem.values()):
            pick = min(tied, key=lambda m: mem[m])
            if len(precs) > 1:
                out["notes"].append("Tied methods were trained at different precisions, so their "
                                    "memory numbers are not comparable; the tie-break is weak.")
        else:
            pick = leader
            out["notes"].append("No training memory recorded for every tied method; "
                                "the highest-accuracy method is used as the tie-break.")
        out.update(status="tie", winner_method=pick, winner_run_id=reps[pick]["run_id"])
        out["notes"].append("Methods %s are statistically tied on this test set; %s is carried "
                            "forward by the memory tie-break, not because it is better."
                            % (", ".join(tied), pick))
    if any(s["n"] == 1 for s in stats.values()):
        out["notes"].append("Methods with a single seed have no seed-to-seed variance estimate.")
    return out


# ------------------------------------------------------------ rendering
def _fmt(v, nd=2):
    return "" if v is None else (("%." + str(nd) + "f") % v if isinstance(v, float) else str(v))


def _acc_cell(runs):
    if len(runs) == 1:
        a = runs[0]["gsm8k"]
        return "%.2f [%.1f-%.1f]" % (a["accuracy"], *a["accuracy_ci95"])
    s = _stats(runs)
    return "%.2f +/- %.2f (n=%d)" % (s["mean"], s["std"], s["n"])


def build_rows(base, adapters):
    groups = group_by_method(adapters)
    lora_acc = _stats(groups["lora"])["mean"] if "lora" in groups else None
    rows = []
    if base:
        rows.append({"method": "base (no fine-tuning)", "seeds": "-",
                     "gsm8k_acc": "%.2f [%.1f-%.1f]" % (base["gsm8k"]["accuracy"], *base["gsm8k"]["accuracy_ci95"]),
                     "gsm8k_strict": _fmt(base["gsm8k"]["accuracy_strict"]),
                     "marker_pct": _fmt(base["gsm8k"]["marker_rate"], 1),
                     "val_ppl": _fmt(base["val_perplexity"], 3)})
    for m, runs in groups.items():
        rep = representative(runs)
        eff = rep["efficiency"]
        mean_acc = _stats(runs)["mean"]
        rows.append({
            "method": m,
            "seeds": len(runs),
            "gsm8k_acc": _acc_cell(runs),
            "gsm8k_strict": _fmt(rep["gsm8k"]["accuracy_strict"]),
            "marker_pct": _fmt(rep["gsm8k"]["marker_rate"], 1),
            "val_ppl": _fmt(rep["val_perplexity"], 3),
            "delta_vs_lora_pts": _fmt(mean_acc - lora_acc) if lora_acc is not None and m != "lora" else "",
            "trainable_params": "%s (%s%%)" % (f"{eff['trainable_params_training']:,}", _fmt(eff["trainable_pct_of_base"], 3))
                                if eff.get("trainable_params_training") else "",
            "train_peak_gpu_gb": _fmt(eff.get("train_peak_gpu_gb")),
            "train_s_per_step": _fmt(eff.get("train_s_per_step"), 3),
            "adapter_size": human_bytes(eff["adapter_size_bytes"]),
            "train_precision": eff.get("train_precision") or "",
            "run_id": rep["run_id"],
        })
    return rows


COLS = [("method", "Method"), ("seeds", "Seeds"), ("gsm8k_acc", "GSM8K acc % [95% CI]"),
        ("gsm8k_strict", "Strict acc %"), ("marker_pct", "Uses 'The answer is:' %"),
        ("val_ppl", "Val PPL"), ("delta_vs_lora_pts", "Δ vs LoRA (pts)"),
        ("trainable_params", "Trainable params (% of base)"), ("train_peak_gpu_gb", "Train peak GPU (GB)"),
        ("train_s_per_step", "Train s/step"), ("adapter_size", "Adapter size"),
        ("train_precision", "Train precision")]


def render_markdown(base, adapters, failures, selection, meta):
    rows = build_rows(base, adapters)
    lines = ["# Module 2 comparison report", ""]
    lines += ["| " + " | ".join(h for _, h in COLS) + " |", "|" + "---|" * len(COLS)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k, _ in COLS) + " |")
    lines += ["", "## Selection", "",
              "- Criterion: " + selection["criterion"],
              "- Status: **%s**" % selection["status"]]
    if selection.get("winner_run_id"):
        lines.append("- Carried forward to merging: `%s`" % selection["winner_run_id"])
    if selection.get("tied_methods"):
        lines.append("- Tied: " + ", ".join(selection["tied_methods"]))
    for m, d in selection["methods"].items():
        if d.get("diff_vs_leader_ci95"):
            lines.append("- %s vs %s: accuracy difference 95%% CI %s pts (paired bootstrap)"
                         % (m, selection["leader"], d["diff_vs_leader_ci95"]))
    for n in selection["notes"]:
        lines.append("- Note: " + n)

    if meta.get("comparability_warnings"):
        lines += ["", "## Fairness warnings (Module 1 runs differ)", ""]
        lines += ["- " + w for w in meta["comparability_warnings"]]
    if failures:
        lines += ["", "## Runs that could not be evaluated", ""]
        for f in failures:
            lines.append("- `%s`: %s - %s" % (f["run_id"], f["error_type"], f["message"]))

    ref = adapters[0] if adapters else base
    if ref:
        d = ref["data"]
        lines += ["", "## Run metadata", "",
                  "- Base model: `%s`, revision at evaluation time: `%s` (Module 1 did not record the training revision)"
                  % (ref["base_model"], ref.get("base_model_revision_at_eval")),
                  "- Evaluation precision: %s; decoding: %s" % (ref["eval_precision"], ref["decoding"]),
                  "- GSM8K test questions: %d (sha256 `%s`)" % (d["n_gsm8k"], d["gsm8k_sha256"][:16]),
                  "- Perplexity data: %d examples of the %s (sha256 `%s`)" % (d["n_val"], d["val_split"], d["val_sha256"][:16]),
                  "- Env: %s" % ref["env"],
                  "- Module 2 git commit: %s" % ref.get("module2_git_commit")]
        for ev in adapters:
            t = ev["training"]
            lines.append("- `%s`: seed %s, lr %s, n_train %s, adapter r=%s alpha=%s%s, Module 1 commit %s"
                         % (ev["run_id"], t["seed"], t["lr"], t["n_train"], t["adapter"]["r"], t["adapter"]["alpha"],
                            " (converted PiSSA: r and alpha doubled by PEFT)" if t["adapter"]["pissa_converted"] else "",
                            t.get("module1_git_commit")))
    lines += ["", "Notes: training time, steps and memory are Module 1's measurements. s/step is total training wall time / steps "
              "(it includes periodic evaluation and checkpointing, and covers only the last session if a run was resumed). "
              "Methods trained at different precisions have non-comparable memory and time. "
              "A converted PiSSA adapter file is about twice the size of a LoRA one because PEFT doubles the rank "
              "when it converts it to work on the original base; the trainable-parameter column is the training-time count."]
    return "\n".join(lines) + "\n", rows


def write_report(results_dir, meta=None):
    base, adapters, failures = load_results(results_dir)
    meta = meta or (read_json(os.path.join(results_dir, "benchmark_meta.json"))
                    if os.path.isfile(os.path.join(results_dir, "benchmark_meta.json")) else {})
    selection = select_best(adapters)
    md, rows = render_markdown(base, adapters, failures, selection, meta)
    with open(os.path.join(results_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md)
    if rows:
        write_csv(os.path.join(results_dir, "comparison.csv"), rows)
    write_json(os.path.join(results_dir, "selection.json"), selection)
    return md, selection
