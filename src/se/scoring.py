"""Confidence scoring strategies (higher score = "predicted correct").

A `Scorer` maps one question to (score, representative_sample_index). New methods are added by
registering a scorer; evaluation code never changes. A `LabelRule` decides which sample's
correctness a question is judged by.
"""
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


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


@dataclass(frozen=True)
class QuestionView:
    """The per-question data scorers are allowed to see (no labels)."""
    mean_logits: list
    logprobs: list
    clusters: list
    n_tokens: list | None = None

    @classmethod
    def from_record(cls, record):
        samples = record["samples"]
        return cls([s["mean_logit"] for s in samples], [s["logprob"] for s in samples],
                   valid_clusters(record["clusters"], len(samples)),
                   [s.get("n_tokens", 1) for s in samples])

    def mean_logprobs(self):
        return [lp / n for lp, n in zip(self.logprobs, self.n_tokens)]


class Scorer(ABC):
    label: str

    @abstractmethod
    def score(self, q: QuestionView) -> tuple[float, int]:
        """Return (confidence, index of the sample that represents the answer)."""


class ClusterScorer(Scorer):
    """Pick the cluster with the highest value; its value is the confidence."""

    @abstractmethod
    def values(self, q): ...

    def score(self, q):
        values = self.values(q)
        k = int(np.argmax(values))
        return values[k], q.clusters[k][0]


class SummedEnergy(ClusterScorer):
    label = "Semantic Energy (authors' notebook)"

    def values(self, q):
        return cluster_confidence(q.mean_logits, q.clusters)


class ClusterMeanEnergy(ClusterScorer):
    label = "Energy, cluster mean"

    def values(self, q):
        return [v / len(c) for v, c in zip(cluster_confidence(q.mean_logits, q.clusters), q.clusters)]


class ClusterSize(ClusterScorer):
    label = "Cluster size only (no logits)"

    def values(self, q):
        total = sum(len(c) for c in q.clusters)
        return [len(c) / total for c in q.clusters]


class EntropyScorer(Scorer):
    """Confidence is the negative entropy of a distribution over clusters."""

    @abstractmethod
    def distribution(self, q): ...

    def score(self, q):
        p = self.distribution(q)
        # rounding: a single cluster must give exactly H=0, not float noise
        return -round(entropy(p), 10) + 0.0, q.clusters[int(np.argmax(p))][0]


class ProbabilityEntropy(EntropyScorer):
    label = "Semantic Entropy (authors' notebook)"

    def __init__(self, underflow=True):
        self.underflow = underflow

    def distribution(self, q):
        return cluster_probs(q.logprobs, q.clusters, self.underflow)


class LengthNormalisedEntropy(EntropyScorer):
    label = "Entropy, length-normalised"

    def distribution(self, q):
        return cluster_probs(q.mean_logprobs(), q.clusters, underflow=False)


class FrequencyEntropy(EntropyScorer):
    label = "Entropy from cluster frequency (no probabilities)"

    def distribution(self, q):
        sizes = [len(c) for c in q.clusters]
        return np.array(sizes) / sum(sizes)


class FirstSample(Scorer):
    """No clustering: score the first answer alone."""

    def __init__(self, label, value):
        self.label = label
        self.value = value

    def score(self, q):
        return self.value(q), 0


REGISTRY: dict[str, Scorer] = {
    "energy_notebook": SummedEnergy(),
    "entropy": ProbabilityEntropy(),
    "energy_cluster_mean": ClusterMeanEnergy(),
    "entropy_lennorm": LengthNormalisedEntropy(),
    "meanlogprob_no_cluster": FirstSample("Mean log-prob, no clustering (first sample)",
                                          lambda q: q.logprobs[0] / q.n_tokens[0]),
    "cluster_size": ClusterSize(),
    "count_entropy": FrequencyEntropy(),
    "energy_no_cluster": FirstSample("Energy, no clustering (first sample)",
                                     lambda q: q.mean_logits[0]),
    "entropy_no_cluster": FirstSample("Probability, no clustering (first sample)",
                                      lambda q: math.exp(q.logprobs[0])),
}
METHODS = {key: scorer.label for key, scorer in REGISTRY.items()}


def get_scorer(method, underflow=True) -> Scorer:
    if isinstance(method, Scorer):
        return method
    if method == "entropy" and not underflow:
        return ProbabilityEntropy(underflow=False)
    try:
        return REGISTRY[method]
    except KeyError:
        raise ValueError(f"unknown method: {method}") from None


def score_question(method, mean_logits, logprobs, clusters, underflow=True, n_tokens=None):
    view = QuestionView(mean_logits, logprobs, clusters, n_tokens)
    return get_scorer(method, underflow).score(view)


# Label rules: (clusters, representative index) -> index of the sample whose correctness counts.
def chosen_answer(clusters, representative):
    """The authors' protocol: each method is judged on the answer it picks."""
    return representative


def first_sample(clusters, representative):
    """The same random draw for every method."""
    return 0


def largest_cluster(clusters, representative):
    """The same majority answer for every method."""
    return max(clusters, key=len)[0]


def evaluate_arrays(records, method, single_cluster_only=False, underflow=True,
                    label_rule=chosen_answer):
    """Return (labels, scores, question_ids) for all questions that can be scored."""
    scorer = get_scorer(method, underflow)
    labels, scores, ids = [], [], []
    for r in records:
        view = QuestionView.from_record(r)
        if not view.clusters or (single_cluster_only and len(view.clusters) != 1):
            continue
        score, representative = scorer.score(view)
        correct = r["samples"][label_rule(view.clusters, representative)]["correct"]
        if correct is None:
            continue
        labels.append(int(correct))
        scores.append(score)
        ids.append(r["id"])
    return np.array(labels), np.array(scores, dtype=float), ids
