"""Ollama: REST client, ChatML prompt, and locating model files on disk."""
import json
from pathlib import Path

import requests

from . import config

IM_END = "<|im_end|>"


class OllamaClient:
    """REST calls only; the server address is injected."""

    def __init__(self, url: str | None = None):
        self.url = url or config.OLLAMA_URL

    def _post(self, path, payload, timeout=900):
        r = requests.post(self.url + path, json=payload, timeout=timeout)
        if not r.ok:
            raise RuntimeError(f"Ollama {path}: {r.status_code} {r.text[:300]}")
        return r.json()

    def installed_models(self) -> list[str]:
        r = requests.get(self.url + "/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json()["models"]]

    def pull(self, model):
        with requests.post(self.url + "/api/pull", json={"model": model}, stream=True,
                           timeout=None) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    msg = json.loads(line)
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    yield msg

    def generate(self, model, prompt, seed, temperature=0.6, top_p=0.95, top_k=20,
                 max_tokens=128, num_ctx=2048) -> dict:
        return self._post("/api/generate", {
            "model": model, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
            "options": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
                        "num_predict": max_tokens, "num_ctx": num_ctx, "stop": [IM_END]},
        })

    def chat(self, model, content, max_tokens=24) -> str:
        return self._post("/api/chat", {
            "model": model, "stream": False, "think": False,
            "messages": [{"role": "user", "content": content}],
            "options": {"temperature": 0, "num_predict": max_tokens, "seed": 0, "num_ctx": 2048},
        })["message"]["content"]


def chatml_prompt(question, model):
    """Exact prompt string, so the scorer sees what Ollama saw (ChatML / Qwen only)."""
    if not model.split("/")[-1].lower().startswith("qwen"):
        raise ValueError("Only Qwen (ChatML) models are supported: " + model)
    think_off = "<think>\n\n</think>\n\n" if "qwen3" in model.lower() else ""
    return f"<|im_start|>user\n{question}{IM_END}\n<|im_start|>assistant\n{think_off}"


def model_blob(model, root: Path | None = None) -> Path:
    """GGUF file Ollama stores for `model`, read from its manifest."""
    root = root or config.OLLAMA_MODELS
    name, _, tag = model.partition(":")
    parts = name.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", *parts]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    manifest = root / "manifests" / Path(*parts) / (tag or "latest")
    layers = json.loads(manifest.read_text())["layers"]
    digest = next(l["digest"] for l in layers
                  if l["mediaType"] == "application/vnd.ollama.image.model")
    return root / "blobs" / digest.replace(":", "-")
