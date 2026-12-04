"""Live experiment: sample (generator) -> logits (scorer) -> cluster and judge (verifier).

Each stage depends on a small injected object, so the pipeline can be tested without a model.
"""
import math
from dataclasses import dataclass
from statistics import mean

from . import cluster, ollama


@dataclass(frozen=True)
class SamplingSettings:
    n: int = 10
    seed: int = 1
    temperature: float = 0.6
    max_tokens: int = 128


class Sampler:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    def sample(self, question, settings: SamplingSettings):
        prompt = ollama.chatml_prompt(question, self.model)
        out = []
        for k in range(settings.n):
            r = self.client.generate(self.model, prompt, settings.seed + k,
                                     temperature=settings.temperature,
                                     max_tokens=settings.max_tokens)
            lps = r.get("logprobs") or []
            # token bytes keep multi-byte characters that split across tokens intact
            raw = b"".join(bytes(t["bytes"]) if t.get("bytes") else t["token"].encode() for t in lps)
            if raw.endswith(ollama.IM_END.encode()):
                raw = raw[: -len(ollama.IM_END)]
            out.append({"text": r["response"], "raw": raw or r["response"].encode(),
                        "stopped": r.get("done_reason") == "stop",
                        "ollama_logprobs": [t["logprob"] for t in lps]})
        return prompt, out


def score_samples(scorer, prompt, samples, temperature):
    results = []
    for s in samples:
        d = scorer.score(prompt, s["raw"], s["stopped"], temperature)
        # sanity check that both engines agree: compare T=1 log-probs token by token
        a, b = d["logprobs_t1"], s["ollama_logprobs"]
        k = min(len(a), len(b))
        results.append({
            "text": s["text"], "correct": None,
            "mean_logit": mean(d["logits"]), "logprob": sum(d["logprobs_t"]),
            "n_tokens": len(d["logits"]), "tokens": d["tokens"], "logits": d["logits"],
            "probs": [math.exp(v) for v in d["logprobs_t"]],
            "check_mae": mean(abs(x - y) for x, y in zip(a[:k], b[:k])) if k else None,
        })
    return results


class Pipeline:
    def __init__(self, sampler, logit_scorer, verifier):
        self.sampler = sampler
        self.logit_scorer = logit_scorer
        self.verifier = verifier

    def label(self, qid, question, truth, samples):
        """Cluster the answers and, if a ground truth is known, judge each one."""
        texts = [s["text"] for s in samples]
        clusters = cluster.greedy_clusters(question, texts, self.verifier)
        if truth:
            for s in samples:
                s["correct"] = self.verifier(question, truth, s["text"])
        return {"id": qid, "question": question, "truth": truth, "clusters": clusters,
                "samples": samples}

    def run(self, qid, question, truth, settings: SamplingSettings, progress=lambda step: None):
        progress("1/3 Generating answers")
        prompt, raw = self.sampler.sample(question, settings)
        progress("2/3 Computing logits")
        samples = score_samples(self.logit_scorer, prompt, raw, settings.temperature)
        progress("3/3 Semantic clustering and labelling")
        return self.label(qid, question, truth, samples)
