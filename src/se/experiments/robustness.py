"""4. Robustness: adding a constant to all logits, and pooling two models.

Adding c to every logit leaves the softmax (the model) unchanged, yet the summed cluster score
becomes sum(mean logit) + c * cluster size.
"""
import numpy as np
import pandas as pd

from ..scoring import evaluate_arrays
from . import plots
from .base import NAMES, Experiment, Result, percent

SHIFTS = (-60, -40, -20, -10, 0, 10, 20, 40, 80, 160, 1000)


def transform(records, fn):
    return [{**r, "samples": [{**s, "mean_logit": fn(s["mean_logit"])} for s in r["samples"]]}
            for r in records]


def zscore(records):
    values = np.array([s["mean_logit"] for r in records for s in r["samples"]])
    mean, std = float(values.mean()), float(values.std())
    return transform(records, lambda v: (v - mean) / std)


class Robustness(Experiment):
    name = "robustness"

    def run(self, data):
        shift = []
        for key, records in data.items():
            size = percent(*evaluate_arrays(records, "cluster_size")[:2])["auroc"]
            for c in SHIFTS:
                moved = transform(records, lambda v: v + c)
                for method, name in (("energy_notebook", "Energy (sum)"),
                                     ("energy_cluster_mean", "Energy (cluster mean)")):
                    shift.append({"data": NAMES[key], "shift": c, "method": name,
                                  **percent(*evaluate_arrays(moved, method)[:2])})
                shift.append({"data": NAMES[key], "shift": c, "method": "Cluster size only",
                              "auroc": size})
        pooled = []
        for dataset in ("csqa", "triviaqa"):
            parts = [data[("qwen", dataset)], data[("ernie", dataset)]]
            for scaling, prepared in (("raw logits", parts), ("z-scored per model", [zscore(p) for p in parts])):
                for method, name in (("energy_notebook", "Energy (sum)"),
                                     ("energy_cluster_mean", "Energy (cluster mean)")):
                    got = [evaluate_arrays(p, method) for p in prepared]
                    labels = np.concatenate([g[0] for g in got])
                    scores = np.concatenate([g[1] for g in got])
                    pooled.append({"dataset": dataset, "scaling": scaling, "method": name,
                                   **percent(labels, scores)})
        shift, pooled = pd.DataFrame(shift), pd.DataFrame(pooled)
        pooled["series"] = pooled["method"] + " · " + pooled["scaling"]
        figures = {
            "robustness_shift": plots.lines(
                shift, "shift", "auroc", "method", "data", "Adding a constant c to every logit",
                "c", "AUROC (%)"),
            "robustness_pooled": plots.grouped_bars(
                pooled, "dataset", "series", "auroc", "One ranking over both models' answers",
                "AUROC (%)", (0, 100))}
        return Result({"robustness_shift": shift, "robustness_pooled": pooled.drop(columns="series")},
                      figures)
