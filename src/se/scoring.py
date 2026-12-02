"""Cluster-level confidence scores (higher score = "predicted correct").

Every method returns (score, representative_sample_index) for one question; the
representative's correctness is the label, as in the authors' notebook.
"""
import math

import numpy as np

METHODS = {
    "energy_notebook": "Semantic Energy (authors' notebook)",
    "entropy": "Semantic Entropy (authors' notebook)",
    "energy_cluster_mean": "Energy, cluster mean",
    "entropy_lennorm": "Entropy, length-normalised",
    "meanlogprob_no_cluster": "Mean log-prob, no clustering (first sample)",
    "cluster_size": "Cluster size only (no logits)",
    "count_entropy": "Entropy from cluster frequency (no probabilities)",
    "energy_no_cluster": "Energy, no clustering (first sample)",
    "entropy_no_cluster": "Probability, no clustering (first sample)",
}


def valid_clusters(clusters, n_samples):
    """Drop indices that have no sample (some cached runs lack the last response file)."""
    kept = [[i for i in c if i < n_samples] for c in clusters]
    return [c for c in kept if c]


def cluster_confidence(mean_logits, clusters):
    """Negative cluster energy: sum over members of the mean token logit.

    The notebook negates twice (cal_boltzmann_logits, then cal_cluster_ce), so its
    score is +sum(mean logit). Eq. 14's constant 1/n does not change any ranking.
    """
    return [sum(mean_logits[i] for i in c) for c in clusters]


def cluster_probs(logprobs, clusters, underflow=True):
    """Cluster mass of the normalised sequence probabilities.

    underflow=True mimics the notebook (plain product of token probabilities);
    False normalises in log space, which is numerically safe for long answers.
    """
    lp = np.asarray(logprobs, dtype=float)
    if underflow:
        p = np.exp(lp)
        total = p.sum()
        p = p / total if total else np.zeros_like(p)
    else:
        p = np.exp(lp - lp.max())
        p = p / p.sum()
    return [float(sum(p[i] for i in c)) for c in clusters]


def entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def score_question(method, mean_logits, logprobs, clusters, underflow=True, n_tokens=None):
    if method == "energy_no_cluster":
        return mean_logits[0], 0
    if method == "entropy_no_cluster":
        return math.exp(logprobs[0]), 0
    if method in ("entropy_lennorm", "meanlogprob_no_cluster"):
        mean_lp = [lp / n for lp, n in zip(logprobs, n_tokens)]
        if method == "meanlogprob_no_cluster":
            return mean_lp[0], 0
        p = cluster_probs(mean_lp, clusters, underflow=False)
        return -round(entropy(p), 10) + 0.0, clusters[int(np.argmax(p))][0]
    if method == "entropy":
        p = cluster_probs(logprobs, clusters, underflow)
        # rounding: a single cluster must give exactly H=0, not float noise
        return -round(entropy(p), 10) + 0.0, clusters[int(np.argmax(p))][0]
    if method in ("cluster_size", "count_entropy"):
        sizes = [len(c) for c in clusters]
        k = int(np.argmax(sizes))
        if method == "cluster_size":
            return sizes[k] / sum(sizes), clusters[k][0]
        return -round(entropy(np.array(sizes) / sum(sizes)), 10) + 0.0, clusters[k][0]
    if method == "energy_notebook":
        s = cluster_confidence(mean_logits, clusters)
    elif method == "energy_cluster_mean":
        s = [v / len(c) for v, c in zip(cluster_confidence(mean_logits, clusters), clusters)]
    else:
        raise ValueError(f"unknown method: {method}")
    k = int(np.argmax(s))
    return s[k], clusters[k][0]


def evaluate_arrays(records, method, single_cluster_only=False, underflow=True):
    """Return (labels, scores, question_ids) for all questions that can be scored."""
    labels, scores, ids = [], [], []
    for r in records:
        samples = r["samples"]
        clusters = valid_clusters(r["clusters"], len(samples))
        if not clusters or (single_cluster_only and len(clusters) != 1):
            continue
        score, rep = score_question(
            method,
            [s["mean_logit"] for s in samples],
            [s["logprob"] for s in samples],
            clusters,
            underflow,
            [x.get("n_tokens", 1) for x in samples],
        )
        if samples[rep]["correct"] is None:
            continue
        labels.append(int(samples[rep]["correct"]))
        scores.append(score)
        ids.append(r["id"])
    return np.array(labels), np.array(scores, dtype=float), ids
