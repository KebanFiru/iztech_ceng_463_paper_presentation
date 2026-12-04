"""Write result tables and plots. Usage: export_results.py original|local"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from se import authors, config, paper
from se.metrics import compute_metrics, curves
from se.records import read_records
from se.scoring import METHODS, evaluate_arrays

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a0a0a0"
TITLE = "Semantic Energy: Detecting LLM Hallucination Beyond Entropy"
NAMES = {("qwen", "csqa"): "Qwen3-8B / Chinese SimpleQA", ("qwen", "triviaqa"): "Qwen3-8B / TriviaQA",
         ("ernie", "csqa"): "ERNIE-21B-A3B / Chinese SimpleQA", ("ernie", "triviaqa"): "ERNIE-21B-A3B / TriviaQA"}
SOURCE_NOTE = ("> **Source of the data:** the questions and correct answers in this folder are taken from "
               f"the data released by the authors of the paper **{TITLE}** (Ma et al., arXiv:2508.14496, "
               "https://github.com/MaHuanAAA/SemanticEnergy); the questions come from their TriviaQA set. "
               "The model answers, logits, labels and metrics are from our own run.")
PAIR = (("entropy", "Semantic Entropy", ORANGE), ("energy_notebook", "Semantic Energy", BLUE))


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def original(out):
    recs = {k: authors.load(*k, *authors.DEFAULTS[k[0]]) for k in paper.TABLE1}
    rows, controls = [], []
    for number, table, single in ((1, paper.TABLE1, False), (2, paper.TABLE2, True)):
        for key in table:
            for method in METHODS:
                m = compute_metrics(*evaluate_arrays(recs[key], method, single_cluster_only=single)[:2])
                row = {"table": number, "model_dataset": NAMES[key], "method": method, "n": m["n"]}
                row.update({k: round(100 * m[k], 1) for k in ("auroc", "aupr", "fpr95")})
                controls.append(row)
                short = {"entropy": "entropy", "energy_notebook": "energy"}.get(method)
                if short:
                    ref = dict(zip(("paper_auroc", "paper_aupr", "paper_fpr95"), table[key][short]))
                    rows.append({**row, **ref})
    rows = pd.DataFrame(rows)
    rows.to_csv(out / "tables_1_2.csv", index=False)
    pd.DataFrame(controls).to_csv(out / "all_methods.csv", index=False)
    for number in (1, 2):
        for metric in ("auroc", "aupr", "fpr95"):
            fig, ax = plt.subplots(figsize=(11, 4.5))
            x = np.arange(len(paper.TABLE1))
            offset = -1.5
            for method, label, color in PAIR:
                d = rows[(rows.table == number) & (rows.method == method)]
                for column, name, hatch in ((f"paper_{metric}", "paper", "//"), (metric, "reproduced", "")):
                    bars = ax.bar(x + offset * 0.2, d[column], 0.19, color=color, hatch=hatch,
                                  edgecolor="white", label=f"{label} ({name})")
                    ax.bar_label(bars, fmt="%.1f", fontsize=7)
                    offset += 1
            ax.set_xticks(x, [NAMES[k].replace(" / ", "\n") for k in paper.TABLE1])
            ax.set_ylim(0, 112)
            ax.set_title(f"Table {number}: {metric.upper()} (%)")
            ax.legend(ncol=4, fontsize=8, loc="upper center")
            save(fig, out / f"table{number}_{metric}.png")
    for key, r in recs.items():
        stem = "_".join(key)
        data = {m: evaluate_arrays(r, m)[:2] for m, _, _ in PAIR}
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for i, (method, label, color) in enumerate(PAIR):
            labels, scores = data[method]
            c = curves(labels, scores)
            axes[0, 0].plot(c["fpr"], c["tpr"], color=color, label=label)
            axes[0, 1].plot(c["recall"], c["precision"], color=color, label=label)
            ax = axes[1, i]
            bins = np.linspace(scores.min(), scores.max(), 31)
            for value, name, col in ((1, "correct", BLUE), (0, "wrong", ORANGE)):
                ax.hist(scores[labels == value], bins=bins, density=True, alpha=0.6, color=col, label=name)
            ax.set_title(f"{label}: confidence score")
            ax.legend()
        axes[0, 0].plot([0, 1], [0, 1], "--", color=GRAY)
        axes[0, 0].set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
        axes[0, 1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
        axes[0, 0].legend()
        axes[0, 1].legend()
        fig.suptitle(NAMES[key])
        save(fig, out / f"curves_{stem}.png")
    t1 = rows[rows.table == 1]
    lines = ["| Model / dataset | Method | AUROC (paper → ours) | AUPR | FPR@95 |", "|---|---|---|---|---|"]
    for r in t1.itertuples():
        lines.append(f"| {r.model_dataset} | {r.method} | {r.paper_auroc} → {r.auroc} | "
                     f"{r.paper_aupr} → {r.aupr} | {r.paper_fpr95} → {r.fpr95} |")
    (out / "README.md").write_text(f"""# Results of the original paper (replication)

Paper: **{TITLE}**, Ma et al., [arXiv:2508.14496](https://arxiv.org/abs/2508.14496).
Authors' repository: <https://github.com/MaHuanAAA/SemanticEnergy>

This folder belongs to the **original paper**: the data are the intermediate outputs published by
its authors (`cache_data.tar.gz`: answers, logits, labels, clusters). The plots and CSV files were
**recomputed from that data with our code**; they are not figures copied from the paper.
The `paper_*` columns and the "paper" bars are the values reported in the paper.

## Table 1

{chr(10).join(lines)}

![AUROC](table1_auroc.png)

![Single-cluster questions](table2_auroc.png)

## Files

- `tables_1_2.csv`: Tables 1 and 2, paper and replication
- `all_methods.csv`: all methods, including the control scores we added
- `table*_*.png`: comparison charts
- `curves_*.png`: ROC, Precision-Recall and score distributions

Discussion and limitations: [../docs/SUMMARY.md](../docs/SUMMARY.md)

To regenerate: `scripts/finish.sh`
""", encoding="utf-8")


def local(out):
    files = sorted(p for p in config.RUNS.glob("*.jsonl") if p.name.startswith("qwen"))
    lines = []
    for f in files:
        records = read_records(f)
        shutil.copyfile(f, out / f.name)
        samples = [s for r in records for s in r["samples"]]
        lines += [f"## {f.stem}", "", f"{len(records)} questions, {len(samples)} answers; "
                  f"{100 * np.mean([bool(s['correct']) for s in samples]):.1f}% correct", "",
                  "| Method | n | AUROC | AUPR | FPR@95 |", "|---|---|---|---|---|"]
        for method in METHODS:
            m = compute_metrics(*evaluate_arrays(records, method, underflow=False)[:2])
            lines.append(f"| {METHODS[method]} | {m['n']} | " + " | ".join(
                f"{100 * m[k]:.1f}" for k in ("auroc", "aupr", "fpr95")) + " |")
        lines.append("")
    (out / "README.md").write_text(
        f"# Local experiment results (our own run)\n\n{SOURCE_NOTE}\n\n"
        f"The method of **{TITLE}** with a local 4-bit "
        "qwen3:8b (Ollama + llama.cpp). These are **not** the paper's results. There are far too few "
        "questions to draw conclusions about the methods, and the labels come from a local judge model.\n\n"
        + "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    target = Path("/app") / f"{sys.argv[1]}_results"
    {"original": original, "local": local}[sys.argv[1]](target)
    print("written:", target)
