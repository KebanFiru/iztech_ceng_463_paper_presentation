"""Raw logits for Ollama's samples, from the same GGUF file via llama.cpp.

Ollama only returns log-probabilities, and logits cannot be recovered from them,
so each sampled answer is teacher-forced through llama-cpp-python.
"""
import os

import numpy as np

from . import ollama


def log_softmax_at(row, token, temperature=1.0):
    z = row.astype(np.float64) / temperature
    m = z.max()
    return float(z[token] - m - np.log(np.exp(z - m).sum()))


class LogitScorer:
    def __init__(self, model, model_path=None, n_ctx=1024, n_threads=None, n_gpu_layers=0):
        from llama_cpp import Llama

        self.model = model
        self.llm = Llama(
            model_path=str(model_path or ollama.model_blob(model)), n_ctx=n_ctx, logits_all=True,
            n_threads=n_threads or int(os.getenv("SE_THREADS", "0")) or None,
            n_gpu_layers=n_gpu_layers, verbose=False,
        )
        self.eos = self.llm.tokenize(ollama.IM_END.encode(), add_bos=False, special=True)

    def _tok(self, text, special):
        return self.llm.tokenize(text, add_bos=False, special=special)

    def score(self, prompt: str, answer: bytes, add_eos: bool, temperature: float) -> dict:
        """Per-token raw logit and log-probabilities (T=1 and sampling T) of `answer`."""
        head = self._tok(prompt.encode(), True)
        body = self._tok(answer, False) + (self.eos if add_eos else [])
        if not body:
            raise ValueError("empty answer")
        tokens = head + body
        if len(tokens) > self.llm.n_ctx():
            raise ValueError(f"{len(tokens)} token > n_ctx={self.llm.n_ctx()}")
        self.llm.reset()
        self.llm.eval(tokens)
        logits, lp1, lpt, pieces = [], [], [], []
        for i, token in enumerate(body):
            row = np.asarray(self.llm.scores[len(head) + i - 1])  # predicts body[i]
            logits.append(float(row[token]))
            lp1.append(log_softmax_at(row, token))
            lpt.append(log_softmax_at(row, token, temperature))
            pieces.append(self.llm.detokenize([token], special=True).decode("utf-8", "replace"))
        return {"tokens": pieces, "logits": logits, "logprobs_t1": lp1, "logprobs_t": lpt}
