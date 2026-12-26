"""Model loading, generation and answer-token likelihood (torch)."""
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(base_model, revision=None):
    """Same tokenizer set-up as Module 1 (pad = eos if missing), padded on the left
    because it is only used here for batched generation."""
    tok = AutoTokenizer.from_pretrained(base_model, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(base_model, precision="fp16", revision=None, adapter_dir=None,
               quant=None, device=None):
    """Load the base model (+ adapter) for evaluation, in eval mode.

    precision: 'fp16' (fp32 on CPU) or '4bit' (NF4, as Module 1 trained QLoRA).
    quant: the `quantization` section of a Module 1 config.yaml (4bit only).
    """
    device = device or default_device()
    kw = {}
    if revision:
        kw["revision"] = revision
    if precision == "4bit":
        if device != "cuda":
            raise ValueError("4-bit loading needs a CUDA GPU")
        q = quant or {}
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q.get("quant_type", "nf4"),
            bnb_4bit_use_double_quant=q.get("double_quant", True),
            bnb_4bit_compute_dtype=getattr(torch, q.get("compute_dtype", "float16")))
        kw["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
    elif precision == "fp16":
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, **kw)
        except TypeError:  # transformers < 4.56
            model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, **kw)
        model.to(device)
    else:
        raise ValueError("precision must be 'fp16' or '4bit', got %r" % precision)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    return model.eval()


def count_params(model):
    """(base_total, lora_params). 4-bit weights are packed two per byte, so the base
    total is an estimate for 4-bit models; evaluation defaults to fp16 where it is exact."""
    base = lora = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            lora += p.numel()
        else:
            base += p.numel() * (2 if p.__class__.__name__ == "Params4bit" else 1)
    return base, lora


# ------------------------------------------------------------ generation
@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=320, batch_size=16):
    """Greedy decoding. Returns (texts in input order, number of generated tokens).

    Prompts are processed longest-first to limit padding. The order is a pure
    function of the prompts, so every method sees identical batches.
    """
    device = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    texts = [None] * len(prompts)
    new_tokens = 0
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        new_tokens += int((gen != tok.pad_token_id).sum().item())
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            texts[i] = t
    return texts, new_tokens


# ------------------------------------------------------------ likelihood
def _collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return ids, att, lab


@torch.no_grad()
def answer_stats(model, rows, pad_id, batch_size=4, keep_tokens=False):
    """Negative log-likelihood of the ANSWER tokens only.

    `rows` come from Module 1's tokenize_example: labels are -100 on prompt tokens,
    so prompt tokens are excluded here exactly as in training.
    Returns dict(nll_sum, n_tokens, ppl) and, if keep_tokens, per-token gold
    log-probs and top-1 ids (used by the merge parity check).
    """
    device = next(model.parameters()).device
    nll, n = 0.0, 0
    gold_lp, top1 = [], []
    for s in range(0, len(rows), batch_size):
        ids, att, lab = _collate(rows[s:s + batch_size], pad_id)
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        shift_lab = lab[:, 1:].to(device)
        mask = shift_lab != -100
        sel = logits[:, :-1][mask].float()           # only answer positions -> small
        tgt = shift_lab[mask]
        lp = F.log_softmax(sel, dim=-1)
        picked = lp.gather(1, tgt[:, None])[:, 0]
        nll += float(-picked.sum().item())
        n += int(mask.sum().item())
        if keep_tokens:
            gold_lp.append(picked.cpu())
            top1.append(sel.argmax(-1).cpu())
        del logits, sel, lp
    if n == 0:
        raise ValueError("no answer tokens in the evaluation rows")
    out = {"nll_sum": nll, "n_tokens": n, "ppl": float(torch.exp(torch.tensor(nll / n)))}
    if keep_tokens:
        out["gold_logprob"] = torch.cat(gold_lp)
        out["top1"] = torch.cat(top1)
    return out


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
