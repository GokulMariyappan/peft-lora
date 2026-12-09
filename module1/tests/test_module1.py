"""CPU tests for Module-1 (no GPU, no downloads).
Run from the module1 folder: python tests/test_module1.py
"""
import sys
import torch
from peft import get_peft_model
from transformers import AutoModelForCausalLM, Qwen3Config

sys.path.insert(0, "src")
import yaml
from adapter import create_configs
from data_prep import clean_text, make_prompt
from train import format_lr, make_run_id, tokenize_example, validate

with open("configs/short_test.yaml") as f:
    cfg = yaml.safe_load(f)


def expect_error(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), str(e)
        print("OK, rejected:", e)
        return
    raise SystemExit("no error for: " + text)


# T2 (boundary): LoRA, DoRA, PiSSA configs with rank 8, alpha 16, dropout 0.05
for name, c in create_configs(cfg).items():
    assert (c.r, c.lora_alpha, c.lora_dropout) == (8, 16, 0.05), name
    assert len(c.target_modules) == 7, name
assert create_configs(cfg)["dora"].use_dora is True
assert create_configs(cfg)["pissa"].init_lora_weights == "pissa"
print("T2 PEFT configs: pass")

# T3 (negative): unknown method and bad learning rate
for bad in ("abc",):
    c = {**cfg, "adapter": {**cfg["adapter"], "variant": bad}}
    expect_error(lambda: validate(c), "Unknown method 'abc'")
for bad in (None, -1, 0, "x"):
    c = {**cfg, "training": {**cfg["training"], "learning_rate": bad}}
    expect_error(lambda: validate(c), "Learning rate must be a positive")
validate(cfg)
print("T3 invalid input: pass")

# data helpers
assert clean_text(" a b  \nc ") == "a b\nc"
assert make_prompt("2+2?").endswith("### Answer:\n")
assert format_lr(2e-4) == "2e-4" and format_lr(1.5e-4) == "0.00015"
assert make_run_id(cfg) == "lora_qwen3-0.6b_lr2e-4_seed42"
print("helpers: pass")

# full config must not reuse the short-test output folder or sample cap
with open("configs/full.yaml") as f:
    full = yaml.safe_load(f)
assert full["output_root"] != cfg["output_root"]
assert "max_train_samples" not in full["training"]
print("full config separate from short test: pass")


# prompt tokens are masked so loss is only on the answer
class FakeTok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(ch) % 50 + 1 for ch in text]}


ex = {"query": "q", "response": "answer"}
out = tokenize_example(ex, FakeTok(), 1000)
n_prompt = len(make_prompt("q"))
assert out["labels"][:n_prompt] == [-100] * n_prompt
assert all(x != -100 for x in out["labels"][n_prompt:])
print("loss masking: pass")


# T4: same seed gives the same loss
def tiny_run(seed):
    torch.manual_seed(seed)
    mc = Qwen3Config(vocab_size=500, hidden_size=64, intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16)
    model = get_peft_model(AutoModelForCausalLM.from_config(mc),
                           create_configs(cfg)["lora"])
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randint(0, 500, (4, 16))
    for _ in range(3):
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    return loss.item()


a, b = tiny_run(42), tiny_run(42)
assert abs(a - b) < 1e-3
print("T4 same seed, same loss:", a, b, "pass")
print("all tests passed")
