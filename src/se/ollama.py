"""Minimal Ollama REST client: sampling, judging, locating model files."""
import json
from pathlib import Path

import requests

from . import config

IM_END = "<|im_end|>"


def _post(path, payload, timeout=900):
    r = requests.post(config.OLLAMA_URL + path, json=payload, timeout=timeout)
    if not r.ok:
        raise RuntimeError(f"Ollama {path}: {r.status_code} {r.text[:300]}")
    return r.json()


def installed_models() -> list[str]:
    r = requests.get(config.OLLAMA_URL + "/api/tags", timeout=10)
    r.raise_for_status()
    return [m["name"] for m in r.json()["models"]]


def pull(model):
    with requests.post(config.OLLAMA_URL + "/api/pull", json={"model": model}, stream=True,
                       timeout=None) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                msg = json.loads(line)
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                yield msg


def chatml_prompt(question, model):
    """Exact prompt string, so the scorer sees what Ollama saw (ChatML / Qwen only)."""
    if not model.split("/")[-1].lower().startswith("qwen"):
        raise ValueError("Yalnızca Qwen (ChatML) modelleri destekleniyor: " + model)
    think_off = "<think>\n\n</think>\n\n" if "qwen3" in model.lower() else ""
    return f"<|im_start|>user\n{question}{IM_END}\n<|im_start|>assistant\n{think_off}"


def generate(model, prompt, seed, temperature=0.6, top_p=0.95, top_k=20, max_tokens=128,
             num_ctx=2048) -> dict:
    return _post("/api/generate", {
        "model": model, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
        "options": {"temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
                    "num_predict": max_tokens, "num_ctx": num_ctx, "stop": [IM_END]},
    })


def chat(model, content, max_tokens=24) -> str:
    return _post("/api/chat", {
        "model": model, "stream": False, "think": False,
        "messages": [{"role": "user", "content": content}],
        "options": {"temperature": 0, "num_predict": max_tokens, "seed": 0, "num_ctx": 2048},
    })["message"]["content"]


def unload(model):
    _post("/api/generate", {"model": model, "keep_alive": 0})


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
