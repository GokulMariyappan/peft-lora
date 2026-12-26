"""GSM8K loading, answer extraction and scoring. Pure Python, no torch.

Module 1 trains on MetaMathQA, whose answers end with 'The answer is: <number>'.
Two accuracies are reported so the format and the maths can be told apart:

* strict   - correct only if the model wrote the marker and the number after it
             is right. Outputs without the marker count as wrong.
* flexible - the marker if present, otherwise the last number in the output.
             This is the primary metric (declared in configs/benchmark.yaml).

Outputs with no number at all are counted as wrong, never dropped.
"""
import json
import random
import re

MARKER = "The answer is:"
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Text after these is the model inventing the next prompt, not part of its answer.
_CUT_MARKERS = ("###", "Below is a math problem")


def to_number(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except (ValueError, AttributeError):
        return None


def _numbers(text):
    return [to_number(m) for m in _NUM.findall(text.replace("$", ""))]


def extract_answer(text):
    """Return (flexible_value, strict_value). Either may be None."""
    for m in _CUT_MARKERS:
        i = text.find(m)
        if i != -1:
            text = text[:i]
    strict = None
    if MARKER in text:
        nums = _numbers(text.split(MARKER, 1)[1])
        strict = nums[0] if nums else None
        if strict is not None:
            return strict, strict
    nums = [n for n in _numbers(text) if n is not None]
    return (nums[-1] if nums else None), strict


def is_correct(pred, gold, tol=1e-6):
    return pred is not None and gold is not None and abs(pred - gold) < tol


def gold_value(answer_field):
    """GSM8K reference answers end with '#### <number>'."""
    return to_number(answer_field.split("####")[-1].strip())


def load_gsm8k(n=None, path=None):
    """List of dicts {id, question, gold}. `path` = local jsonl (offline use / tests)."""
    if path:
        with open(path, encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()]
    else:
        from datasets import load_dataset
        raw = load_dataset("openai/gsm8k", "main", split="test")
    rows = [{"id": i, "question": r["question"], "gold": gold_value(r["answer"])}
            for i, r in enumerate(raw)]
    return rows[:n] if n else rows


def accuracy(flags):
    return 100.0 * sum(flags) / len(flags) if flags else None


def bootstrap_ci(flags, samples=2000, seed=0):
    """95% percentile bootstrap interval of the accuracy (in %)."""
    rng = random.Random(seed)
    n = len(flags)
    vals = sorted(100.0 * sum(flags[rng.randrange(n)] for _ in range(n)) / n
                  for _ in range(samples))
    return [round(vals[int(0.025 * samples)], 2), round(vals[int(0.975 * samples) - 1], 2)]


def paired_diff_ci(a, b, samples=2000, seed=0):
    """95% bootstrap interval of acc(a) - acc(b), resampling the SAME questions."""
    if len(a) != len(b):
        raise ValueError("paired comparison needs the same questions")
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(100.0 * sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return [round(diffs[int(0.025 * samples)], 2), round(diffs[int(0.975 * samples) - 1], 2)]
