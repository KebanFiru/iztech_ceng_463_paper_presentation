# Results of the original paper (replication)

Paper: **Semantic Energy: Detecting LLM Hallucination Beyond Entropy**, Ma et al., [arXiv:2508.14496](https://arxiv.org/abs/2508.14496).
Authors' repository: <https://github.com/MaHuanAAA/SemanticEnergy>

This folder belongs to the **original paper**: the data are the intermediate outputs published by
its authors (`cache_data.tar.gz`: answers, logits, labels, clusters). The plots and CSV files were
**recomputed from that data with our code**; they are not figures copied from the paper.
The `paper_*` columns and the "paper" bars are the values reported in the paper.

## Table 1

| Model / dataset | Method | AUROC (paper → ours) | AUPR | FPR@95 |
|---|---|---|---|---|
| Qwen3-8B / Chinese SimpleQA | energy_notebook | 76.1 → 75.7 | 61.4 → 60.6 | 74.6 → 74.0 |
| Qwen3-8B / Chinese SimpleQA | entropy | 71.6 → 70.7 | 53.6 → 51.6 | 77.0 → 80.2 |
| Qwen3-8B / TriviaQA | energy_notebook | 74.8 → 79.0 | 79.2 → 83.1 | 74.7 → 69.5 |
| Qwen3-8B / TriviaQA | entropy | 69.6 → 71.2 | 73.5 → 74.6 | 79.1 → 76.0 |
| ERNIE-21B-A3B / Chinese SimpleQA | energy_notebook | 80.2 → 80.2 | 77.5 → 77.5 | 65.0 → 65.0 |
| ERNIE-21B-A3B / Chinese SimpleQA | entropy | 77.4 → 77.3 | 73.2 → 73.1 | 70.9 → 70.9 |
| ERNIE-21B-A3B / TriviaQA | energy_notebook | 81.0 → 81.0 | 89.9 → 89.9 | 63.7 → 63.7 |
| ERNIE-21B-A3B / TriviaQA | entropy | 75.1 → 75.2 | 85.0 → 85.1 | 69.9 → 69.9 |

![AUROC](table1_auroc.png)

![Single-cluster questions](table2_auroc.png)

## Files

- `tables_1_2.csv`: Tables 1 and 2, paper and replication
- `all_methods.csv`: all methods, including the control scores we added
- `table*_*.png`: comparison charts
- `curves_*.png`: ROC, Precision-Recall and score distributions

Discussion and limitations: [../docs/SUMMARY.md](../docs/SUMMARY.md)

To regenerate: `scripts/finish.sh`
