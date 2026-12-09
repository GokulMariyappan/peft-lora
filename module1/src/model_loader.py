import os
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)
from peft import prepare_model_for_kbit_training


def hf_login():
    """Gemma is a gated model, so a Hugging Face login is needed first.
    Set the HF_TOKEN environment variable (or run huggingface-cli login)."""
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login
        login(token=token)


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(cfg):
    hf_login()
    q = cfg["quantization"]
    if q["precision"] == "4bit":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q["quant_type"],
            bnb_4bit_use_double_quant=q["double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, q["compute_dtype"]),
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"], quantization_config=bnb, device_map="auto")
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True)
    else:
        # half precision (T4 works better with fp16 than bf16)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"], torch_dtype=torch.float16,
            device_map="auto")
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def find_linear_modules(model):
    """Names of the linear layers, used to choose the target modules."""
    return sorted({name.split(".")[-1]
                   for name, layer in model.named_modules()
                   if isinstance(layer, torch.nn.Linear)})
