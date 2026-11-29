"""Evidence behind docs/OZET.md: controls the paper's comparison does not include."""
import numpy as np

from se import authors, paper
from se.metrics import compute_metrics
from se.scoring import METHODS, evaluate_arrays

RESAMPLES = 1000


def main():
    for key in paper.TABLE1:
        recs = authors.load(*key, *authors.DEFAULTS[key[0]])
        probs_one = np.mean([s["logprob"] == 0 for r in recs for s in r["samples"]])
        print(f"\n=== {key[0]} / {key[1]}  (tüm olasılıkları 1.0 olan cevap oranı: {100 * probs_one:.1f}%)")
        for single in (False, True):
            print(" tek küme" if single else " tüm sorular")
            got = {}
            for method in METHODS:
                labels, scores, ids = evaluate_arrays(recs, method, single_cluster_only=single)
                got[method] = (labels, scores, ids)
                m = compute_metrics(labels, scores)
                print(f"   {method:20} " + " ".join(f"{100 * m[k]:5.1f}" for k in ("auroc", "aupr", "fpr95")))
            # paired bootstrap over questions: AUROC(energy) - AUROC(other)
            la, sa, ia = got["energy_notebook"]
            for other in ("entropy", "cluster_size"):
                lb, sb, ib = got[other]
                assert ia == ib
                rng = np.random.default_rng(0)
                diff = []
                for _ in range(RESAMPLES):
                    k = rng.integers(0, len(la), len(la))
                    diff.append(compute_metrics(la[k], sa[k])["auroc"] - compute_metrics(lb[k], sb[k])["auroc"])
                lo, hi = np.percentile(diff, [2.5, 97.5])
                print(f"   energy - {other}: %95 GA [{100 * lo:+.1f}, {100 * hi:+.1f}]  "
                      f"etiket farklı soru: {100 * np.mean(la != lb):.1f}%")


if __name__ == "__main__":
    main()
