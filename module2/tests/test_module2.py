"""CPU tests for Module 2 (no GPU, no downloads).

Run from the module2 folder:   python tests/test_module2.py      (or: pytest tests)

The fixtures are built with MODULE 1's own code (adapter.build_adapter and the same
save_pretrained calls as train.py, including the PiSSA conversion), so these tests
check the real Module 1 -> Module 2 handover, on a tiny random Qwen3 model.
Module 1 is found next to module2/ or via the MODULE1_ROOT environment variable.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.request

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from m1_bridge import Module1NotFound, load_m1

try:
    M1 = load_m1()
except Module1NotFound as e:
    raise SystemExit("Cannot run Module 2 tests: %s" % e)

import adapter as m1_adapter                      # Module 1's adapter.py
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config

import benchmark
import eval_run
import gsm8k
import handover
import merge
import modeling
import report
import serve

QA = [("What is 2 + 3?", "2 + 3 = 5. The answer is: 5"),
      ("What is 10 - 4?", "10 - 4 = 6. The answer is: 6"),
      ("Tom has 3 apples and buys 4 more. How many apples?", "3 + 4 = 7. The answer is: 7"),
      ("What is 6 * 7?", "6 * 7 = 42. The answer is: 42"),
      ("A box has 12 eggs. How many in 3 boxes?", "12 * 3 = 36. The answer is: 36"),
      ("What is 100 / 4?", "100 / 4 = 25. The answer is: 25")] * 2
_FX = {}


def fixture():
    """Build once: tiny tokenizer + base model + val split + gsm8k file."""
    if _FX:
        return _FX
    tmp = tempfile.mkdtemp(prefix="m2test_")
    base = os.path.join(tmp, "tiny-base")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    corpus = [M1.make_prompt(q) + a for q, a in QA] + ["Below is a math problem. Solve it step by step."]
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=320, special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.save_pretrained(base)
    torch.manual_seed(0)
    mc = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                     tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    AutoModelForCausalLM.from_config(mc).save_pretrained(base)

    val_dir = os.path.join(tmp, "val")
    Dataset.from_dict({"query": [q for q, _ in QA], "response": [a for _, a in QA],
                       "text": [M1.make_prompt(q) + a for q, a in QA]}).save_to_disk(val_dir)
    gsm_file = os.path.join(tmp, "gsm.jsonl")
    with open(gsm_file, "w") as f:
        for q, a in QA[:6]:
            f.write(json.dumps({"question": q, "answer": "work\n#### " + a.split(": ")[-1]}) + "\n")
    _FX.update(tmp=tmp, base=base, val_dir=val_dir, gsm_file=gsm_file, tok=tok)
    return _FX


def make_run(root, method, lr=2e-4, seed=42, finished=True):
    """A run folder produced the way Module 1's train.py produces it."""
    fx = fixture()
    with open(os.path.join(M1.root, "configs", "short_test.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg.update(base_model=fx["base"], seed=seed)
    cfg["adapter"]["variant"] = method
    cfg["training"]["learning_rate"] = lr
    cfg["data"].update(val_dir=fx["val_dir"], max_length=256)
    cfg["run_id"] = "%s_tiny_lr%g_seed%d" % (method, lr, seed)
    run_dir = os.path.join(root, cfg["run_id"])
    os.makedirs(run_dir, exist_ok=True)

    torch.manual_seed(1)
    model = m1_adapter.build_adapter(AutoModelForCausalLM.from_pretrained(fx["base"]), cfg)
    init_dir = os.path.join(run_dir, "adapter_init")
    if method == "pissa":
        model.save_pretrained(init_dir)
    for p in model.parameters():                 # stand-in for training: make the adapter non-trivial
        if p.requires_grad:
            p.data += 0.05 * torch.randn_like(p)
    adapter_dir = os.path.join(run_dir, "adapter")
    if method == "pissa":
        model.save_pretrained(adapter_dir, path_initial_model_for_weight_conversion=init_dir)
    else:
        model.save_pretrained(adapter_dir)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    if finished:
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump({"run_id": cfg["run_id"], "method": method, "base_model": fx["base"], "lr": lr, "n": 200,
                       "seed": seed, "time_s": 100.0, "peak_gpu_gb": 6.9, "final_loss": 0.33,
                       "best_val_loss": 0.30 + 0.01 * len(method), "steps": 25,
                       "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "micro_batch_size": 8, "grad_accum_steps": 1, "git_commit": "abc123"}, f)
    return run_dir, model


def expect(exc, fn):
    try:
        fn()
    except exc:
        return
    except Exception as e:
        raise AssertionError("expected %s, got %s: %s" % (exc.__name__, type(e).__name__, e))
    raise AssertionError("expected %s, nothing raised" % exc.__name__)


# ------------------------------------------------------------------ pure Python
def test_gsm8k_extraction():
    ex = gsm8k.extract_answer
    assert ex("so 3+4=7. The answer is: 7") == (7.0, 7.0)
    assert ex("The answer is: $1,234.50") == (1234.5, 1234.5)
    assert ex("The answer is: 18.") == (18.0, 18.0)
    assert ex("The answer is: -5") == (-5.0, -5.0)
    assert ex("It costs 12 then 15 dollars") == (15.0, None)            # flexible fallback, strict None
    assert ex("no numbers here") == (None, None)                        # unparseable -> wrong, not dropped
    assert ex("The answer is: banana") == (None, None)
    # hallucinated follow-up prompt must be ignored
    assert ex("The answer is: 4\n\n### Question:\nWhat is 9?\nThe answer is: 9")[0] == 4.0
    assert ex("The answer is: 4 Below is a math problem. The answer is: 9")[0] == 4.0
    assert gsm8k.gold_value("step\n#### 1,200") == 1200.0
    assert gsm8k.is_correct(7.0, 7.0) and not gsm8k.is_correct(None, 7.0) and not gsm8k.is_correct(7.1, 7.0)
    print("gsm8k extraction: pass")


def test_gsm8k_statistics():
    flags = [1] * 60 + [0] * 40
    lo, hi = gsm8k.bootstrap_ci(flags)
    assert lo < 60 < hi and hi - lo < 25
    a = [1] * 70 + [0] * 30
    ci = gsm8k.paired_diff_ci(a, a)
    assert ci == [0.0, 0.0]
    ci = gsm8k.paired_diff_ci([1] * 80 + [0] * 20, [0] * 80 + [1] * 20)
    assert ci[0] > 0
    print("gsm8k statistics: pass")


def test_selection_logic():
    def ev(method, correct, mem, vloss=0.3, seed=1, prec="4bit"):
        n = 100
        flags = [1] * correct + [0] * (n - correct)
        return {"run_id": "%s_s%d" % (method, seed), "method": method,
                "gsm8k": {"accuracy": float(correct), "accuracy_ci95": [0, 0], "correct_flags": flags,
                          "accuracy_strict": 0.0, "marker_rate": 0.0},
                "val_perplexity": 1.5, "training": {"best_val_loss": vloss},
                "efficiency": {"train_peak_gpu_gb": mem, "train_precision": prec}}
    s = report.select_best([ev("lora", 40, 6.9), ev("dora", 70, 7.5), ev("pissa", 41, 6.8)])
    assert s["status"] == "winner" and s["winner_method"] == "dora", s
    # near-identical results are a tie; memory only picks which to carry forward
    s = report.select_best([ev("lora", 50, 6.9), ev("dora", 51, 7.5), ev("pissa", 50, 6.5)])
    assert s["status"] == "tie" and set(s["tied_methods"]) == {"lora", "dora", "pissa"}, s
    assert s["winner_method"] == "pissa" and any("not because it is better" in n for n in s["notes"])
    # a single method is not a "winner"
    assert report.select_best([ev("lora", 50, 6.9)])["status"] == "single_candidate"
    assert report.select_best([])["status"] == "no_candidates"
    # several seeds: representative is chosen on validation loss, not on GSM8K
    s = report.select_best([ev("lora", 60, 6.9, vloss=0.5, seed=1), ev("lora", 64, 6.9, vloss=0.2, seed=2),
                            ev("dora", 30, 7.0, seed=1), ev("dora", 32, 7.0, seed=2)])
    assert s["winner_method"] == "lora" and s["winner_run_id"] == "lora_s2", s
    print("selection logic: pass")


def test_prompt_contract_with_module1():
    p = M1.make_prompt("Q?")
    assert p.endswith("### Answer:\n"), "design doc said '### Response:' - Module 1 uses '### Answer:'"
    assert M1.prompt_template.replace("{question}", "Q?") == p
    tok = fixture()["tok"]
    out = M1.tokenize_example({"query": "Q?", "response": "The answer is: 1"}, tok, 256)
    n_prompt = len(tok(p)["input_ids"])
    assert out["labels"][:n_prompt] == [-100] * n_prompt
    assert all(x != -100 for x in out["labels"][n_prompt:]) and out["labels"][-1] == tok.eos_token_id
    print("prompt/masking contract: pass")


# ------------------------------------------------------------------ handover
def test_handover_accepts_real_module1_output():
    root = tempfile.mkdtemp(dir=fixture()["tmp"])
    for m in ("lora", "dora", "pissa"):
        d, model = make_run(root, m)
        rec = handover.load_run(d)
        assert rec.method == m and rec.warnings == [], (m, rec.warnings)
        if m == "pissa":
            # PEFT doubles r and alpha on conversion; the file holds 2x the trained parameters
            assert rec.pissa_converted and rec.adapter_cfg["r"] == 16 and rec.adapter_cfg["lora_alpha"] == 32
            assert rec.adapter_params_file == 2 * rec.metrics["trainable_params"]
        else:
            assert rec.adapter_params_file == rec.metrics["trainable_params"]
    assert len(handover.discover_runs([root])) == 3
    print("handover accepts lora/dora/pissa from Module 1: pass")


def test_handover_rejects_bad_runs():
    root = tempfile.mkdtemp(dir=fixture()["tmp"])
    # unfinished training (no metrics.json)
    d, _ = make_run(root, "lora", finished=False)
    expect(handover.LoadError, lambda: handover.load_run(d))
    # unknown method
    d, _ = make_run(root, "dora")
    cfg = yaml.safe_load(open(os.path.join(d, "config.yaml")))
    cfg["adapter"]["variant"] = "abc"
    yaml.safe_dump(cfg, open(os.path.join(d, "config.yaml"), "w"))
    expect(handover.UnknownMethodError, lambda: handover.load_run(d))
    # raw PiSSA adapter (the starting adapter has init_lora_weights='pissa')
    d, _ = make_run(root, "pissa")
    shutil.rmtree(os.path.join(d, "adapter"))
    shutil.copytree(os.path.join(d, "adapter_init"), os.path.join(d, "adapter"))
    expect(handover.RawPissaError, lambda: handover.load_run(d))
    # adapter saved for another base model
    d, _ = make_run(root, "lora", lr=1e-4)
    p = os.path.join(d, "adapter", "adapter_config.json")
    a = json.load(open(p)); a["base_model_name_or_path"] = "other/model"; json.dump(a, open(p, "w"))
    expect(handover.ConfigError, lambda: handover.load_run(d))
    # rank in adapter_config disagrees with the weights / config.yaml
    d, _ = make_run(root, "lora", lr=3e-4)
    p = os.path.join(d, "adapter", "adapter_config.json")
    a = json.load(open(p)); a["r"] = 4; json.dump(a, open(p, "w"))
    expect(handover.ConfigError, lambda: handover.load_run(d))
    # missing weights
    d, _ = make_run(root, "lora", lr=5e-4)
    os.remove(os.path.join(d, "adapter", "adapter_model.safetensors"))
    expect(handover.LoadError, lambda: handover.load_run(d))
    print("handover rejects unfinished / unknown / raw-PiSSA / mismatched runs: pass")


def test_comparability_warnings():
    root = tempfile.mkdtemp(dir=fixture()["tmp"])
    same = [handover.load_run(make_run(root, m)[0]) for m in ("lora", "dora")]
    assert handover.comparability_warnings(same) == []
    diff = same + [handover.load_run(make_run(root, "pissa", lr=1e-4)[0])]
    w = handover.comparability_warnings(diff)
    assert any(x.startswith("learning_rate differs") for x in w), w
    print("comparability warnings: pass")


# ------------------------------------------------------------------ model-level
def test_pissa_conversion_equals_trained_model():
    """The converted adapter on the ORIGINAL base must equal the PiSSA model Module 1 trained."""
    root = tempfile.mkdtemp(dir=fixture()["tmp"])
    d, trained = make_run(root, "pissa")
    tok = fixture()["tok"]
    ids = tok("Below is a math problem. 2 + 3", return_tensors="pt")["input_ids"]
    trained.eval()
    with torch.no_grad():
        want = trained(input_ids=ids).logits
    on_original = modeling.load_model(fixture()["base"], "fp16", adapter_dir=os.path.join(d, "adapter"))
    with torch.no_grad():
        got = on_original(input_ids=ids).logits
    assert torch.allclose(want, got, atol=1e-4), float((want - got).abs().max())
    print("converted PiSSA adapter reproduces the trained model on the original base: pass")


def test_perplexity_uses_answer_tokens_only():
    fx = fixture()
    tok = fx["tok"]
    model = modeling.load_model(fx["base"], "fp16")
    rows = [M1.tokenize_example({"query": q, "response": a}, tok, 256) for q, a in QA[:4]]
    st = modeling.answer_stats(model, rows, tok.pad_token_id, batch_size=3)
    total, n = 0.0, 0
    for r in rows:   # HF's own loss with the same -100 masking, one example at a time
        ids = torch.tensor([r["input_ids"]]); lab = torch.tensor([r["labels"]])
        k = sum(1 for x in r["labels"][1:] if x != -100)
        with torch.no_grad():
            total += float(model(input_ids=ids, labels=lab).loss) * k
        n += k
    assert st["n_tokens"] == n and abs(st["nll_sum"] - total) < 1e-3, (st["nll_sum"], total)
    assert abs(st["ppl"] - torch.exp(torch.tensor(total / n)).item()) < 1e-3
    print("perplexity counts answer tokens only: pass")


# ------------------------------------------------------------------ pipeline
def write_config(tmp, runs_root):
    fx = fixture()
    cfg = {"m1_root": M1.root, "runs_roots": [runs_root], "results_dir": os.path.join(tmp, "results"),
           "export_dir": os.path.join(tmp, "exports"), "base_revision": None,
           "evaluation": {"precision": "fp16", "gsm8k_n": None, "gsm8k_file": fx["gsm_file"],
                          "max_new_tokens": 12, "gen_batch_size": 4, "val_n": None, "ppl_batch_size": 4,
                          "n_samples": 20},
           "merge": {"parity_val_n": 8, "parity_gen_n": 3, "ppl_rel_tol_fp16": 0.01,
                     "ppl_rel_tol_fp32": 0.001, "top1_agreement_min": 0.98}}
    path = os.path.join(tmp, "benchmark.yaml")
    yaml.safe_dump(cfg, open(path, "w"))
    return path, cfg


def test_benchmark_end_to_end_with_failure_isolation():
    tmp = tempfile.mkdtemp(dir=fixture()["tmp"])
    runs = os.path.join(tmp, "runs")
    for m in ("lora", "dora", "pissa"):
        make_run(runs, m)
    bad, _ = make_run(runs, "pissa", lr=1e-4)                 # a broken run: raw PiSSA
    shutil.rmtree(os.path.join(bad, "adapter"))
    shutil.copytree(os.path.join(bad, "adapter_init"), os.path.join(bad, "adapter"))
    cfg_path, cfg = write_config(tmp, runs)

    benchmark.main(["--config", cfg_path])
    res = cfg["results_dir"]
    for rid in ("lora_tiny_lr0.0002_seed42", "dora_tiny_lr0.0002_seed42", "pissa_tiny_lr0.0002_seed42"):
        ev = json.load(open(os.path.join(res, rid, "eval.json")))
        assert ev["gsm8k"]["n"] == 6 and 0 <= ev["gsm8k"]["accuracy"] <= 100
        assert ev["val_perplexity"] > 0 and ev["efficiency"]["adapter_size_bytes"] > 0
        assert "{question}" in ev["data"]["prompt_template"] and ev["data"]["prompt_template"].endswith("### Answer:\n")
        assert os.path.isfile(os.path.join(res, rid, "samples.csv"))
        assert len(json.load(open(os.path.join(res, rid, "predictions.json")))) == 6
    assert os.path.isfile(os.path.join(res, "base_tiny-base", "eval.json"))
    failed = json.load(open(os.path.join(res, "pissa_tiny_lr0.0001_seed42", "FAILED.json")))
    assert failed["error_type"] == "RawPissaError"            # recorded, did not stop the others
    md = open(os.path.join(res, "comparison.md")).read()
    assert "RawPissaError" in md and "base (no fine-tuning)" in md and "Fairness warnings" not in md
    sel = json.load(open(os.path.join(res, "selection.json")))
    assert sel["status"] in ("winner", "tie") and sel["winner_run_id"]

    # second pass reuses cached evaluations
    before = os.path.getmtime(os.path.join(res, "lora_tiny_lr0.0002_seed42", "eval.json"))
    benchmark.main(["--config", cfg_path])
    assert os.path.getmtime(os.path.join(res, "lora_tiny_lr0.0002_seed42", "eval.json")) == before
    print("benchmark end-to-end, failure isolation, caching: pass")


def test_merge_export_and_serve():
    fx = fixture()
    tmp = tempfile.mkdtemp(dir=fx["tmp"])
    runs = os.path.join(tmp, "runs")
    cfg_path, cfg = write_config(tmp, runs)
    tok = modeling.load_tokenizer(fx["base"])
    ev = {**cfg["evaluation"], "val_n": 8, "gsm8k_n": 3}
    for m in ("lora", "dora", "pissa"):
        d, _ = make_run(runs, m)
        rec = handover.load_run(d)
        data = eval_run.prepare_eval_data(M1, tok, rec.cfg, ev)
        parity, out = merge.run_merge(rec, tok, data.val_rows, data.prompts, M1, cfg["merge"],
                                      cfg["export_dir"], max_new=8)
        assert parity["passed"] and out, (m, parity)
        assert parity["comparison_dtype"] == "float32" and parity["ppl_rel_delta"] < 1e-3
        assert os.path.isfile(os.path.join(out, "model.safetensors"))
        meta = json.load(open(os.path.join(out, "merge_meta.json")))
        assert meta["adapter_sha256"] and meta["parity"]["passed"] and "{question}" in meta["prompt_template"]
        assert meta["pissa_converted_adapter"] == (m == "pissa")
    print("merge parity + export for lora/dora/pissa: pass")

    # parity failure withholds the export and removes any stale one
    d = os.path.join(runs, "lora_tiny_lr0.0002_seed42")
    rec = handover.load_run(d)
    strict = {**cfg["merge"], "ppl_rel_tol_fp32": -1.0}
    parity, out = merge.run_merge(rec, tok, data.val_rows, data.prompts, M1, strict, cfg["export_dir"], max_new=8)
    flagged = os.path.join(cfg["export_dir"], rec.run_id)
    assert not parity["passed"] and out is None
    assert os.listdir(flagged) == ["MERGE_FLAGGED.json"]
    print("failed parity withholds export: pass")

    # the gate must catch a merge that silently drops the adapter (unload() instead of merge)
    orig_load = modeling.load_model

    def sabotaged(*a, **k):
        m = orig_load(*a, **k)
        if hasattr(m, "unload"):
            m.merge_and_unload = m.unload
        return m
    modeling.load_model = sabotaged
    try:
        parity, out = merge.run_merge(rec, tok, data.val_rows, data.prompts, M1, cfg["merge"],
                                      cfg["export_dir"], max_new=8)
    finally:
        modeling.load_model = orig_load
    assert not parity["passed"] and out is None and parity["ppl_rel_delta"] > 0.01, parity
    print("parity gate catches a bad merge: pass")

    # refuse a raw PiSSA adapter at the CLI
    bad, _ = make_run(runs, "pissa", lr=1e-4)
    shutil.rmtree(os.path.join(bad, "adapter"))
    shutil.copytree(os.path.join(bad, "adapter_init"), os.path.join(bad, "adapter"))
    try:
        merge.main(["--config", cfg_path, "--run_dir", bad])
        raise AssertionError("raw PiSSA was not refused")
    except SystemExit as e:
        assert "REFUSED" in str(e)
    print("raw PiSSA merge refused: pass")

    # serve the verified export
    out = os.path.join(cfg["export_dir"], "dora_tiny_lr0.0002_seed42")
    svc = serve.InferenceService(out)
    h = svc.health()
    assert h["status"] == "ok" and h["method"] == "dora" and "tmp" not in json.dumps(h)
    r = svc.generate("What is 2 + 3?", max_new_tokens=8)
    assert r["new_tokens"] >= 1 and "text" in r
    expect(ValueError, lambda: svc.generate("  "))
    expect(ValueError, lambda: svc.generate("x", max_new_tokens=100000))
    srv = serve.serve(svc, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % srv.server_address[1]
    assert json.load(urllib.request.urlopen(base + "/health"))["status"] == "ok"
    req = urllib.request.Request(base + "/generate", data=json.dumps({"question": "What is 6 * 7?",
                                 "max_new_tokens": 6}).encode(), method="POST")
    assert "latency_s" in json.load(urllib.request.urlopen(req))
    try:
        urllib.request.urlopen(urllib.request.Request(base + "/generate", data=b'{"question": ""}', method="POST"))
        raise AssertionError("empty question accepted")
    except urllib.error.HTTPError as e:
        assert e.code == 400
    srv.shutdown()
    # a folder without a passed parity record is not served
    shutil.copytree(out, out + "_x")
    m = json.load(open(os.path.join(out + "_x", "merge_meta.json"))); m["parity"]["passed"] = False
    json.dump(m, open(os.path.join(out + "_x", "merge_meta.json"), "w"))
    expect(ValueError, lambda: serve.InferenceService(out + "_x"))
    print("inference service: pass")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    order = ["test_gsm8k_extraction", "test_gsm8k_statistics", "test_selection_logic",
             "test_prompt_contract_with_module1", "test_handover_accepts_real_module1_output",
             "test_handover_rejects_bad_runs", "test_comparability_warnings",
             "test_pissa_conversion_equals_trained_model", "test_perplexity_uses_answer_tokens_only",
             "test_benchmark_end_to_end_with_failure_isolation", "test_merge_export_and_serve"]
    for name in order:
        globals()[name]()
    shutil.rmtree(fixture()["tmp"], ignore_errors=True)
    print("all tests passed")
