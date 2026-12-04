"""3. Adaptive sampling: stop after 3 answers if they agree, otherwise use all."""
import numpy as np
import pandas as pd

from ..scoring import evaluate_arrays, valid_clusters
from . import plots
from .base import NAMES, Experiment, Result, percent

FIRST = 3


def adapt(record):
    """-> (record restricted to what adaptive sampling would have seen, stopped early?)

    The cached clusters (built on all samples) are restricted to the first 3, which only
    approximates clustering those 3 on their own.
    """
    head = valid_clusters(record["clusters"], FIRST)
    if len(head) == 1 and len(record["samples"]) >= FIRST:
        return {**record, "samples": record["samples"][:FIRST], "clusters": head}, True
    return record, False



class AdaptiveSampling(Experiment):
    name = "adaptive_sampling"

    def run(self, data):
        rows = []
        for key, records in data.items():
            adapted = [adapt(r) for r in records]
            variant = [r for r, _ in adapted]
            stopped = [i for i, (_, s) in enumerate(adapted) if s]
            false_stop = np.mean([len(valid_clusters(records[i]["clusters"],
                                                     len(records[i]["samples"]))) > 1
                                  for i in stopped])
            for policy, recs in (("all samples", records), ("adaptive", variant)):
                used = {r["id"]: len(r["samples"]) for r in recs}
                common = {"data": NAMES[key], "policy": policy,
                          "mean samples": round(float(np.mean(list(used.values()))), 2),
                          "early stop %": round(100 * len(stopped) / len(records), 1)
                          if policy == "adaptive" else 0.0,
                          "false early stop %": round(100 * float(false_stop), 1)
                          if policy == "adaptive" else 0.0}
                for method, name, per_sample in (
                        ("energy_notebook", "Energy (sum)", False),
                        ("energy_notebook", "Energy (sum / samples used)", True),
                        ("entropy_lennorm", "Entropy, length-normalised", False)):
                    labels, scores, ids = evaluate_arrays(recs, method)
                    if per_sample:  # Eq. 14's 1/n matters once n differs between questions
                        scores = scores / np.array([used[i] for i in ids])
                    rows.append({**common, "method": name, **percent(labels, scores)})
        rows = pd.DataFrame(rows)
        rows["series"] = rows["method"] + " · " + rows["policy"]
        figures = {f"adaptive_{m}": plots.grouped_bars(
            rows, "data", "series", m, f"Adaptive sampling: {m.upper()}", f"{m.upper()} (%)", (0, 105))
            for m in ("auroc", "fpr95")}
        cost = rows.drop_duplicates(["data", "policy"])
        figures["adaptive_cost"] = plots.grouped_bars(
            cost, "data", "policy", "mean samples", "Cost: answers generated per question", "samples")
        return Result({"adaptive_sampling": rows.drop(columns="series")}, figures)
