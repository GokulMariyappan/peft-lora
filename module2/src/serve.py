"""Inference service for an exported (merged) model: generate() and health().

    python src/serve.py --model_dir exports/<run_id> --port 8000

    curl -s localhost:8000/health
    curl -s localhost:8000/generate -d '{"question": "What is 12 * 7?"}'

Standard library HTTP only (no extra dependency). Binds to 127.0.0.1 by default.
The prompt template comes from merge_meta.json, so Module 1 code is not needed.
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gsm8k
import modeling
from utils import read_json

MAX_NEW_TOKENS_LIMIT = 512
MAX_BODY_BYTES = 64 * 1024


class InferenceService:
    def __init__(self, model_dir, device=None):
        meta_path = os.path.join(model_dir, "merge_meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError("%s has no merge_meta.json - only verified exports from "
                                    "merge.py can be served" % model_dir)
        self.meta = read_json(meta_path)
        if not self.meta.get("parity", {}).get("passed"):
            raise ValueError("This export does not record a passed parity check")
        self.device = device or modeling.default_device()
        self.tok = modeling.load_tokenizer(model_dir)
        self.model = modeling.load_model(model_dir, "fp16", device=self.device)
        self.template = self.meta["prompt_template"]
        self._lock = threading.Lock()      # one generation at a time on the model

    def generate(self, question, max_new_tokens=256, raw_prompt=False):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("'question' must be a non-empty string")
        max_new_tokens = int(max_new_tokens)
        if not 1 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT:
            raise ValueError("max_new_tokens must be between 1 and %d" % MAX_NEW_TOKENS_LIMIT)
        prompt = question if raw_prompt else self.template.replace("{question}", question)
        t0 = time.time()
        with self._lock:
            texts, n = modeling.generate(self.model, self.tok, [prompt], max_new_tokens, 1)
        text = texts[0]
        for cut in ("###", "Below is a math problem"):   # drop an invented follow-up prompt
            if cut in text:
                text = text[:text.index(cut)]
        value, _ = gsm8k.extract_answer(text)
        return {"text": text.strip(), "answer": value, "new_tokens": n,
                "latency_s": round(time.time() - t0, 3)}

    def health(self):
        # No filesystem paths or secrets in here: a local base-model path is left out.
        base = self.meta.get("base_model")
        if not base or os.path.isabs(base) or os.path.exists(base):
            base = None
        return {"status": "ok", "model_loaded": self.model is not None, "device": self.device,
                "method": self.meta.get("method"), "run_id": self.meta.get("run_id"),
                "base_model": base,
                "parity_passed": self.meta["parity"]["passed"]}


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, service.health())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/generate":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > MAX_BODY_BYTES:
                    return self._send(413, {"error": "request too large"})
                body = json.loads(self.rfile.read(n) or b"{}")
                out = service.generate(body.get("question"), body.get("max_new_tokens", 256),
                                       bool(body.get("raw_prompt", False)))
                self._send(200, out)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception:
                self._send(500, {"error": "generation failed"})   # no internals leaked

        def log_message(self, *a):
            pass
    return Handler


def serve(service, host="127.0.0.1", port=8000):
    return ThreadingHTTPServer((host, port), make_handler(service))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    svc = InferenceService(a.model_dir)
    print("Serving %s on http://%s:%d  (GET /health, POST /generate)" % (svc.meta["run_id"], a.host, a.port))
    serve(svc, a.host, a.port).serve_forever()
