"""1. One fixed answer/label per question for all methods, with paired intervals."""
import pandas as pd

from ..scoring import METHODS, chosen_answer, evaluate_arrays, first_sample, largest_cluster
from ..stats import paired_bootstrap
from . import plots
from .base import NAMES, Experiment, Result, percent

RULES = {"own pick (paper)": chosen_answer, "first sample": first_sample,
         "largest cluster": largest_cluster}
COMPARED = ("energy_notebook", "entropy", "entropy_lennorm", "cluster_size")


class FairLabels(Experiment):
    name = "fair_labels"

    def run(self, data):
        rows, cis = [], []
        for key, records in data.items():
            for rule_name, rule in RULES.items():
                got = {m: evaluate_arrays(records, m, label_rule=rule) for m in COMPARED}
                for m, (labels, scores, _) in got.items():
                    rows.append({"data": NAMES[key], "label rule": rule_name, "method": METHODS[m],
                                 **percent(labels, scores)})
                la, sa, ia = got["energy_notebook"]
                for other in ("entropy", "entropy_lennorm"):
                    lb, sb, ib = got[other]
                    assert ia == ib
                    for metric in ("auroc", "fpr95"):
                        low, high = paired_bootstrap(la, sa, lb, sb, metric)
                        mid = percent(la, sa)[metric] - percent(lb, sb)[metric]
                        cis.append({"data": NAMES[key], "label rule": rule_name,
                                    "comparison": f"Energy − {METHODS[other]}", "metric": metric,
                                    "diff": round(mid, 1), "ci_low": round(100 * low, 1),
                                    "ci_high": round(100 * high, 1)})
        rows, cis = pd.DataFrame(rows), pd.DataFrame(cis)
        figures = {}
        for metric, better in (("auroc", "positive favours Energy"), ("fpr95", "negative favours Energy")):
            part = cis[(cis.metric == metric) & cis.comparison.str.contains("length")].copy()
            part["label"] = part["data"] + " · " + part["label rule"]
            figures[f"fair_ci_{metric}"] = plots.intervals(
                part.reset_index(drop=True), "label", "diff", "ci_low", "ci_high",
                f"Energy − length-normalised Entropy, {metric.upper()} (95% CI)", better)
        fixed = rows[rows["label rule"] == "first sample"]
        figures["fair_first_sample_auroc"] = plots.grouped_bars(
            fixed, "data", "method", "auroc", "Same label for all methods (first sample)",
            "AUROC (%)", (0, 100))
        return Result({"fair_labels": rows, "fair_labels_ci": cis}, figures)
