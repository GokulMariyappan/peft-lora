"""Small helpers shared by Module 2 (no torch import at module level)."""
import csv
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # module2/


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(parts):
    """Hash an iterable of strings in order (used for dataset fingerprints)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty CSV: " + path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = []
    for r in rows:  # union of keys, first-seen order
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def resolve(path, base):
    """Absolute paths stay as they are; relative ones are taken from `base`."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def git_commit(cwd=None):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd or ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def env_versions():
    import peft
    import torch
    import transformers
    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "gpu": gpu}


def get_revision(model_id):
    """Commit hash of the base model on the Hub, or None (local path / offline).

    Module 1 does not record the revision it trained on, so this is the revision
    *at evaluation time*. It is recorded with that caveat.
    """
    if os.path.isdir(model_id):
        return None
    try:
        from huggingface_hub import model_info
        return model_info(model_id).sha
    except Exception as exc:  # offline, gated, renamed ...
        print("WARNING: could not resolve revision of", model_id, "-", exc)
        return None


def human_bytes(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
