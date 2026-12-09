import torch
from peft import LoraConfig, get_peft_model


def create_configs(cfg):
    """One config each for LoRA, DoRA and PiSSA with the same r, alpha,
    dropout and target modules, so the methods can be compared."""
    a = cfg["adapter"]

    def make(**extra):
        return LoraConfig(r=a["r"], lora_alpha=a["lora_alpha"],
                          lora_dropout=a["dropout"],
                          target_modules=a["target_modules"],
                          bias="none", task_type="CAUSAL_LM", **extra)

    return {"lora": make(),
            "dora": make(use_dora=True),
            "pissa": make(init_lora_weights="pissa")}


def print_configs(configs):
    for name, c in configs.items():
        print("\n" + name.upper())
        print("Rank:", c.r)
        print("Alpha:", c.lora_alpha)
        print("Dropout:", c.lora_dropout)
        print("Target modules:", sorted(c.target_modules))
        print("DoRA enabled:", c.use_dora)
        print("Initialization:", c.init_lora_weights)


def build_adapter(model, cfg):
    configs = create_configs(cfg)
    model = get_peft_model(model, configs[cfg["adapter"]["variant"]])
    # keep adapter weights in fp32 so fp16 mixed precision can train them
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model
