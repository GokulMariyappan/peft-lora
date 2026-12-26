"""Read and validate Module 1 run folders (the Module 1 -> Module 2 handover).

A Module 1 run folder (see Module 1 report, section 6) looks like

    <runs_root>/<variant>_<model>_lr<lr>_seed<seed>/
        config.yaml              resolved training config  (source of truth for training)
        adapter/                 adapter_config.json + adapter_model.safetensors
        adapter_init/            PiSSA only
        checkpoints/  logs/train_log.jsonl
        metrics.json             written only when training finished

Module 2 never writes into these folders. No torch is needed here: the adapter
weights are checked by reading the safetensors header.
"""
import json
import os
import re
import struct
from dataclasses import dataclass, field

import yaml

from utils import read_json

SUPPORTED_METHODS = ("lora", "dora", "pissa")
WEIGHT_FILES = ("adapter_model.safetensors",)  # Module 1 uses PEFT's default save


class HandoverError(Exception):
    """Base class for problems with a Module 1 run."""


class UnknownMethodError(HandoverError):
    pass


class LoadError(HandoverError):
    """Files missing or run unfinished."""


class ConfigError(HandoverError):
    """Files exist but disagree with each other."""


class RawPissaError(ConfigError):
    """Adapter is a raw PiSSA adapter: only valid on the modified residual base."""


@dataclass
class RunRecord:
    run_dir: str
    run_id: str
    cfg: dict
    metrics: dict
    adapter_cfg: dict
    adapter_dir: str
    weights_path: str
    method: str
    base_model: str
    pissa_converted: bool = False
    adapter_params_file: int = 0
    warnings: list = field(default_factory=list)


# ------------------------------------------------------------ safetensors
def safetensors_header(path):
    """Tensor names -> {dtype, shape}, read without torch."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 1024 * 1024:
            raise LoadError("Implausible safetensors header in " + path)
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


_MODULE_RE = re.compile(r"\.(\w+)\.lora_[AB]\.weight$")


def inspect_weights(path, r, use_dora):
    """Check LoRA tensor shapes against rank r. Returns (n_params, module_names)."""
    header = safetensors_header(path)
    n_params, modules = 0, set()
    for name, t in header.items():
        size = 1
        for d in t["shape"]:
            size *= d
        if "lora_A" in name or "lora_B" in name:
            n_params += size
            m = _MODULE_RE.search(name)
            if m:
                modules.add(m.group(1))
            if "lora_A" in name and t["shape"][0] != r:
                raise ConfigError("%s has rank %d, adapter_config says r=%d" % (name, t["shape"][0], r))
            if "lora_B" in name and t["shape"][1] != r:
                raise ConfigError("%s has rank %d, adapter_config says r=%d" % (name, t["shape"][1], r))
        elif "lora_magnitude_vector" in name:
            n_params += size
        else:
            raise ConfigError("Unexpected tensor in adapter file: " + name)
    if not modules:
        raise LoadError("No LoRA tensors found in " + path)
    has_mag = any("lora_magnitude_vector" in k for k in header)
    if use_dora and not has_mag:
        raise ConfigError("adapter_config says DoRA but the file has no magnitude vectors")
    if not use_dora and has_mag:
        raise ConfigError("File has DoRA magnitude vectors but adapter_config says use_dora=False")
    return n_params, modules


# ------------------------------------------------------------ one run
def load_run(run_dir):
    """Load one run folder and validate it. Raises HandoverError subclasses."""
    run_dir = os.path.normpath(run_dir)
    run_id = os.path.basename(run_dir)

    cfg_path = os.path.join(run_dir, "config.yaml")
    if not os.path.isfile(cfg_path):
        raise LoadError("%s: config.yaml missing" % run_id)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        method = cfg["adapter"]["variant"]
        base_model = cfg["base_model"]
        for key in ("r", "lora_alpha", "dropout", "target_modules"):
            cfg["adapter"][key]
    except (KeyError, TypeError) as exc:
        raise ConfigError("%s: config.yaml is missing %s" % (run_id, exc))
    if method not in SUPPORTED_METHODS:
        raise UnknownMethodError("%s: unknown method '%s' (supported: %s)"
                                 % (run_id, method, ", ".join(SUPPORTED_METHODS)))

    # metrics.json is the last file Module 1 writes: no file = training did not finish.
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.isfile(metrics_path):
        raise LoadError("%s: metrics.json missing - training did not finish" % run_id)
    metrics = read_json(metrics_path)

    adapter_dir = os.path.join(run_dir, "adapter")
    acfg_path = os.path.join(adapter_dir, "adapter_config.json")
    weights = next((os.path.join(adapter_dir, w) for w in WEIGHT_FILES
                    if os.path.isfile(os.path.join(adapter_dir, w))), None)
    if not os.path.isfile(acfg_path) or weights is None:
        raise LoadError("%s: adapter/adapter_config.json or adapter_model.safetensors missing" % run_id)
    acfg = read_json(acfg_path)

    rec = RunRecord(run_dir=run_dir, run_id=run_id, cfg=cfg, metrics=metrics,
                    adapter_cfg=acfg, adapter_dir=adapter_dir, weights_path=weights,
                    method=method, base_model=base_model)
    _check_consistency(rec)
    return rec


def _check_consistency(rec):
    a, ac, run_id = rec.cfg["adapter"], rec.adapter_cfg, rec.run_id

    if ac.get("base_model_name_or_path") != rec.base_model:
        raise ConfigError("%s: adapter was saved for base model '%s' but config.yaml says '%s'"
                          % (run_id, ac.get("base_model_name_or_path"), rec.base_model))
    if set(ac.get("target_modules") or []) != set(a["target_modules"]):
        raise ConfigError("%s: target_modules differ between adapter_config.json and config.yaml" % run_id)

    # PiSSA: the saved adapter must be the converted one. PEFT resets init_lora_weights to
    # True on every save, so that field cannot tell raw from converted. The conversion
    # (save_pretrained(..., path_initial_model_for_weight_conversion=...)) doubles r and
    # lora_alpha, so an adapter whose r still equals the training r was never converted.
    expected_r, expected_alpha = a["r"], a["lora_alpha"]
    if rec.method == "pissa":
        if ac.get("r") == a["r"]:
            raise RawPissaError(
                "%s: PiSSA adapter has r=%s, the same as in config.yaml, so it was not converted "
                "(conversion doubles r). A raw PiSSA adapter only works on PiSSA's modified residual "
                "base, not on the original model. Module 1 must save it with "
                "path_initial_model_for_weight_conversion." % (run_id, ac.get("r")))
        expected_r, expected_alpha = 2 * a["r"], 2 * a["lora_alpha"]
        rec.pissa_converted = True
        if not os.path.isdir(os.path.join(rec.run_dir, "adapter_init")):
            rec.warnings.append("adapter_init/ missing (not needed for the converted adapter)")
    init = ac.get("init_lora_weights")
    if init is not True:
        rec.warnings.append("init_lora_weights=%r in adapter_config.json (expected True)" % (init,))

    if ac.get("r") != expected_r:
        raise ConfigError("%s: adapter r=%s, expected %s from config.yaml%s" % (
            run_id, ac.get("r"), expected_r, " (PiSSA conversion doubles r)" if rec.pissa_converted else ""))
    if abs(float(ac.get("lora_alpha", -1)) - float(expected_alpha)) > 1e-6:
        raise ConfigError("%s: adapter lora_alpha=%s, expected %s" % (run_id, ac.get("lora_alpha"), expected_alpha))
    if abs(float(ac.get("lora_dropout", -1)) - float(a["dropout"])) > 1e-9:
        raise ConfigError("%s: lora_dropout differs from config.yaml" % run_id)
    want_dora = rec.method == "dora"
    if bool(ac.get("use_dora")) != want_dora:
        raise ConfigError("%s: use_dora=%s but method is %s" % (run_id, ac.get("use_dora"), rec.method))
    if ac.get("use_rslora"):
        raise ConfigError("%s: rsLoRA is not part of the Module 1 handover" % run_id)

    n_params, modules = inspect_weights(rec.weights_path, ac["r"], want_dora)
    rec.adapter_params_file = n_params
    if modules != set(a["target_modules"]):
        raise ConfigError("%s: adapter weights cover %s, config.yaml targets %s"
                          % (run_id, sorted(modules), sorted(a["target_modules"])))

    # Cross-check with the trainable-parameter count Module 1 measured.
    trained = rec.metrics.get("trainable_params")
    want = trained * 2 if rec.pissa_converted and trained else trained
    if trained and want != n_params:
        rec.warnings.append("adapter file has %s params but metrics.json trainable_params=%s%s"
                            % (f"{n_params:,}", f"{trained:,}",
                               " (x2 expected for converted PiSSA)" if rec.pissa_converted else ""))
    if rec.metrics.get("run_id") not in (None, run_id):
        rec.warnings.append("metrics.json run_id '%s' differs from folder name" % rec.metrics["run_id"])


# ------------------------------------------------------------ many runs
def discover_runs(roots):
    """Folders under each root that look like Module 1 runs (have config.yaml)."""
    found = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if os.path.isfile(os.path.join(d, "config.yaml")):
                found.append(d)
    return found


_COMPARE = [  # (label, getter) - everything except the method itself should match
    ("base_model", lambda r: r.cfg["base_model"]),
    ("rank", lambda r: r.cfg["adapter"]["r"]),
    ("alpha", lambda r: r.cfg["adapter"]["lora_alpha"]),
    ("dropout", lambda r: r.cfg["adapter"]["dropout"]),
    ("target_modules", lambda r: tuple(sorted(r.cfg["adapter"]["target_modules"]))),
    ("learning_rate", lambda r: r.cfg["training"]["learning_rate"]),
    ("lr_scheduler", lambda r: r.cfg["training"].get("lr_scheduler")),
    ("epochs", lambda r: r.cfg["training"].get("epochs")),
    ("max_train_samples", lambda r: r.cfg["training"].get("max_train_samples")),
    ("effective_batch", lambda r: r.metrics.get("micro_batch_size", 0) * r.metrics.get("grad_accum_steps", 0)),
    ("train_precision", lambda r: r.cfg.get("quantization", {}).get("precision")),
    ("max_length", lambda r: r.cfg.get("data", {}).get("max_length")),
    ("val_dir", lambda r: r.cfg.get("data", {}).get("val_dir")),
    ("data_num_samples", lambda r: r.cfg.get("data", {}).get("num_samples")),
    ("steps_run", lambda r: r.metrics.get("steps")),
]


def comparability_warnings(recs):
    """Differences between runs that would make a method comparison unfair.

    Different seeds of the same method are expected and are not reported.
    """
    out = []
    for label, get in _COMPARE:
        vals = {}
        for r in recs:
            vals.setdefault(get(r), []).append("%s/s%s" % (r.method, r.cfg.get("seed")))
        if len(vals) > 1:
            detail = "; ".join("%s: %s" % (v, ", ".join(who)) for v, who in vals.items())
            out.append("%s differs between runs - %s" % (label, detail))
    return out
