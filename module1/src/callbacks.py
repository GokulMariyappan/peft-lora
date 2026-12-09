import json
from transformers import TrainerCallback


class LogToJsonl(TrainerCallback):
    """Writes one line per logged step to logs/train_log.jsonl."""

    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = {"step": state.global_step}
        row.update(logs)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
