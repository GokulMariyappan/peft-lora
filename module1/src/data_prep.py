import argparse
import re
import yaml
from datasets import load_dataset

INTRO = "Below is a math problem. Solve it step by step."


def clean_text(x):
    x = x.strip()
    x = re.sub(r"\s+\n", "\n", x)   # remove trailing spaces before newlines
    x = re.sub(r"[ \t]+", " ", x)   # collapse repeated spaces
    return x


def clean_example(ex):
    ex["query"] = clean_text(ex["query"])
    ex["response"] = clean_text(ex["response"])
    return ex


def make_prompt(question):
    """The prompt up to the answer. Training and evaluation both use it."""
    return INTRO + "\n\n### Question:\n" + question + "\n\n### Answer:\n"


def format_example(ex):
    ex["text"] = make_prompt(ex["query"]) + ex["response"]
    return ex


def prepare_dataset(cfg):
    d = cfg["data"]
    train = load_dataset(d["dataset_name"], split="train")
    train = train.shuffle(seed=cfg["seed"]).select(range(d["num_samples"]))
    test = load_dataset("openai/gsm8k", "main", split="test")
    print("loaded:", len(train), "train,", len(test), "GSM8K test")

    # basic cleaning, then drop empty rows
    train = train.map(clean_example)
    train = train.filter(
        lambda ex: len(ex["query"]) > 0 and len(ex["response"]) > 0)
    print("after basic cleaning:", len(train))

    # remove duplicate questions
    seen = set()
    keep = []
    for i, q in enumerate(train["query"]):
        if q not in seen:
            seen.add(q)
            keep.append(i)
    train = train.select(keep)
    print("after removing duplicates:", len(train))

    # keep only samples that end with a final answer
    train = train.filter(lambda ex: "The answer is:" in ex["response"])
    print("after final-answer check:", len(train))

    # length filter
    def good_length(ex):
        q, r = len(ex["query"]), len(ex["response"])
        return (d["min_query_len"] <= q <= d["max_query_len"]
                and d["min_response_len"] <= r <= d["max_response_len"])
    train = train.filter(good_length)
    print("after length filter:", len(train))

    # remove questions that also appear in the GSM8K test set
    test_questions = set(q.strip().lower() for q in test["question"])
    train = train.filter(
        lambda ex: ex["query"].strip().lower() not in test_questions)
    print("after removing test overlap:", len(train))

    train = train.map(format_example)
    split = train.train_test_split(test_size=d["val_fraction"],
                                   seed=cfg["seed"])
    return split["train"], split["test"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train_ds, val_ds = prepare_dataset(cfg)
    print("train:", len(train_ds), "val:", len(val_ds))
    train_ds.save_to_disk(cfg["data"]["train_dir"])
    val_ds.save_to_disk(cfg["data"]["val_dir"])
