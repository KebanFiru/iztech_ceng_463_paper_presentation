"""Live experiment: sample (Ollama) -> logits (llama.cpp) -> cluster and judge (Ollama)."""
import math
from statistics import mean

from . import cluster, config, ollama
from .logits import LogitScorer


def sample(question, model, n, seed=1, temperature=0.6, max_tokens=128):
    prompt = ollama.chatml_prompt(question, model)
    out = []
    for k in range(n):
        r = ollama.generate(model, prompt, seed + k, temperature=temperature,
                            max_tokens=max_tokens)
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


def finish(qid, question, truth, samples, judge_model):
    """Cluster the answers and, if a ground truth is known, label each one."""
    same = cluster.make_verifier(judge_model)
    texts = [s["text"] for s in samples]
    clusters = cluster.greedy_clusters(question, texts, same)
    if truth:
        for s in samples:
            s["correct"] = same(question, truth, s["text"])
    return {"id": qid, "question": question, "truth": truth, "clusters": clusters,
            "samples": samples}


def run_question(scorer, qid, question, truth, n=10, seed=1, temperature=0.6, max_tokens=128,
                 judge_model=None):
    prompt, raw = sample(question, scorer.model, n, seed, temperature, max_tokens)
    samples = score_samples(scorer, prompt, raw, temperature)
    return finish(qid, question, truth, samples, judge_model or config.JUDGE_MODEL)
