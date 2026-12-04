"""2. Reduce the dependence on cluster size: a tuned mixture and a two-stage rule."""
import numpy as np
import pandas as pd

from ..scoring import ClusterScorer, evaluate_arrays
from ..stats import paired_bootstrap
from . import plots
from .base import NAMES, Experiment, Result, percent

DEV_SHARE = 0.2
LAMBDAS = np.linspace(0, 1, 21)


def cluster_means(q):
    return [sum(q.mean_logits[i] for i in c) / len(c) for c in q.clusters]


def shares(q):
    total = sum(len(c) for c in q.clusters)
    return [len(c) / total for c in q.clusters]


class Mixture(ClusterScorer):
    """lambda * cluster share + (1 - lambda) * min-max scaled mean logit."""
    label = "Mixture of share and mean logit"

    def __init__(self, weight, low, high):
        self.weight, self.low, self.high = weight, low, high

    def values(self, q):
        return [self.weight * s + (1 - self.weight) * (m - self.low) / (self.high - self.low)
                for s, m in zip(shares(q), cluster_means(q))]


class TwoStage(ClusterScorer):
    """Largest share first; the mean logit only breaks ties (incl. single-cluster questions)."""
    label = "Two-stage: agreement, then mean logit"

    def values(self, q):
        # logits are < 1e3 and distinct shares differ by > 0.01, so this is lexicographic
        return [s + 1e-5 * m for s, m in zip(shares(q), cluster_means(q))]


def split(records, seed=0):
    order = np.random.default_rng(seed).permutation(len(records))
    cut = int(DEV_SHARE * len(records))
    return [records[i] for i in order[:cut]], [records[i] for i in order[cut:]]


def fit_mixture(dev):
    """Scaling range and lambda are chosen on the dev part only."""
    means = [s["mean_logit"] for r in dev for s in r["samples"]]
    low, high = min(means), max(means)
    aurocs = [percent(*evaluate_arrays(dev, Mixture(w, low, high))[:2])["auroc"] for w in LAMBDAS]
    best = float(LAMBDAS[int(np.argmax(aurocs))])
    return Mixture(best, low, high), aurocs


class CombinedScores(Experiment):
    name = "combined_scores"

    def run(self, data):
        rows, cis, sweep = [], [], []
        for key, records in data.items():
            dev, test = split(records)
            mixture, aurocs = fit_mixture(dev)
            sweep += [{"data": NAMES[key], "lambda": round(float(w), 2), "dev AUROC": a, "split": "dev"}
                      for w, a in zip(LAMBDAS, aurocs)]
            methods = {"Energy (notebook sum)": "energy_notebook", "Cluster size only": "cluster_size",
                       "Entropy, length-normalised": "entropy_lennorm",
                       "Mixture": mixture, "Two-stage": TwoStage()}
            got = {name: evaluate_arrays(test, m) for name, m in methods.items()}
            for name, (labels, scores, _) in got.items():
                rows.append({"data": NAMES[key], "method": name,
                             "lambda": round(mixture.weight, 2) if name == "Mixture" else "",
                             **percent(labels, scores)})
            la_base, sa_base, ids = got["Energy (notebook sum)"]
            for name in ("Mixture", "Two-stage"):
                labels, scores, other_ids = got[name]
                assert ids == other_ids
                for metric in ("auroc", "fpr95"):
                    low, high = paired_bootstrap(labels, scores, la_base, sa_base, metric)
                    cis.append({"data": NAMES[key], "comparison": f"{name} − Energy", "metric": metric,
                                "diff": round(percent(labels, scores)[metric]
                                              - percent(la_base, sa_base)[metric], 1),
                                "ci_low": round(100 * low, 1), "ci_high": round(100 * high, 1)})
        rows, cis, sweep = pd.DataFrame(rows), pd.DataFrame(cis), pd.DataFrame(sweep)
        figures = {
            f"combined_{metric}": plots.grouped_bars(
                rows, "data", "method", metric, f"Test split ({100 * (1 - DEV_SHARE):.0f}%): {metric.upper()}",
                f"{metric.upper()} (%)", (0, 105))
            for metric in ("auroc", "fpr95")}
        figures["combined_lambda"] = plots.lines(
            sweep, "lambda", "dev AUROC", "split", "data", "Choosing lambda on the dev split",
            "lambda (weight of cluster share)", "AUROC (%)")
        return Result({"combined_scores": rows, "combined_scores_ci": cis}, figures)
