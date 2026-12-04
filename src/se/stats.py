"""Paired bootstrap over questions."""
import numpy as np

from .metrics import compute_metrics


def paired_bootstrap(labels_a, scores_a, labels_b, scores_b, metric="auroc", resamples=1000, seed=0):
    """95% interval of metric(a) - metric(b), resampling the same questions for both."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(resamples):
        k = rng.integers(0, len(labels_a), len(labels_a))
        diffs.append(compute_metrics(labels_a[k], scores_a[k])[metric]
                     - compute_metrics(labels_b[k], scores_b[k])[metric])
    return tuple(float(v) for v in np.percentile(diffs, [2.5, 97.5]))
