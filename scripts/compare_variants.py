"""Which preprocessing reproduces the paper's tables? Prints every variant."""
from se import authors, paper
from se.metrics import evaluate

for key in paper.TABLE1:
    for align in ("id", "position") if key[0] == "qwen" else ("id",):
        for how in authors.TRUNCATIONS:
            recs = authors.load(*key, how, align)
            for table, single in ((paper.TABLE1, False), (paper.TABLE2, True)):
                for method in ("energy_notebook", "entropy", "energy_cluster_mean"):
                    ref = table[key]["entropy" if method == "entropy" else "energy"]
                    m = evaluate(recs, method, single_cluster_only=single)
                    got = [100 * m[k] for k in ("auroc", "aupr", "fpr95")]
                    print(f"{key[0]:5} {key[1]:8} {align:8} {how:10} T{2 if single else 1} {method:20} n={m['n']:5} "
                          + " ".join(f"{g:5.1f}" for g in got) + "  paper " + " ".join(f"{r:5.1f}" for r in ref))
