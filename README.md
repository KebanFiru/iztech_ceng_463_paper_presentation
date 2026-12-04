# Semantic Energy demo

Replication and demo environment for Ma et al., *Semantic Energy: Detecting LLM Hallucination
Beyond Entropy* ([arXiv:2508.14496](https://arxiv.org/abs/2508.14496),
[authors' repository](https://github.com/MaHuanAAA/SemanticEnergy)).

## Where the data comes from

The paper's authors (Ma et al., arXiv:2508.14496) released their data in
[MaHuanAAA/SemanticEnergy](https://github.com/MaHuanAAA/SemanticEnergy).

| In this repository | Taken from the authors | Ours |
|---|---|---|
| [local_results/](local_results/README.md) | Questions and correct answers (their TriviaQA set) | Model answers, logits, labels, metrics |
| [docs/results/human_check_sheet.csv](docs/results/human_check_sheet.csv) | Questions, correct answers, model answers, judge labels | Row selection; the empty `human_label` column |
| [original_results/](original_results/README.md) | The underlying cached model outputs | Recomputed tables and plots |
| [docs/results/](docs/results/), [docs/figures/](docs/figures/) (other files) | The underlying cached model outputs | Follow-up experiments |
| `src/se/paper.py` | The numbers reported in the paper | – |

## Goal

Build a replication of the paper and **compare the strengths and weaknesses** of the method.
Detailed summary and evidence: **[docs/SUMMARY.md](docs/SUMMARY.md)**.

| Strengths | Weaknesses / open points |
|---|---|
| Energy beats Entropy in all four model/dataset combinations | The score over all questions relies largely on cluster size |
| ERNIE Energy results replicate exactly | A frequency-only entropy beats the notebook's Entropy: the baseline may be weak |
| 8.9–17.7 points better on single-cluster questions, where Entropy is blind | Absolute performance on that subset is moderate (AUROC 59–68) |
| Almost no extra cost on an existing pipeline | Sampling and clustering costs remain; Qwen results do not match exactly |

**Length control:** against a length-normalised Entropy the AUROC gap shrinks to 0.8–6.2 points (across label rules) and
the FPR@95 advantage disappears.

## Follow-up experiments

Details, tables and figures: **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**.

| Experiment | Finding |
|---|---|
| Same label for all methods | Energy keeps its AUROC lead |
| Mixture / two-stage score | No improvement |
| Adaptive sampling (3, then all) | 33–52% fewer samples, −1.5 to −3.0 AUROC (needs `1/n`) |
| Constant added to logits | Summed score depends on the logit zero point |
| Pooling two models | Raw energies are not comparable across models |
| SNNE, quantization, general-verifier, 200 questions, top-k/p | Not tried |
| Human check of labels | Sheet prepared, not annotated |

![Robustness to a logit shift](docs/figures/robustness_shift.png)

Code structure: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Results: [original_results/](original_results/README.md) (replication from the paper's data),
[local_results/](local_results/README.md) (our local run). To produce everything: `scripts/finish.sh`.
Large data files are not committed; `se.cli download` fetches them.

## Setup

Requirements: Docker + Compose; for the GPU, NVIDIA Container Toolkit (CDI).
Without a GPU delete the `devices` lines in `docker-compose.yml`.

```bash
cp .env.example .env                      # optional
docker compose up -d --build
docker compose run --rm app python -m se.cli download    # authors' data, 131 MB (~650 MB unpacked)
docker compose run --rm app python -m se.cli pull        # qwen3:8b, ~5.2 GB (local experiments only)
```

Dashboard: <http://localhost:8501> · stop with `docker compose down`.
Downloaded data and run files live in the `data` Docker volume.

## Usage

| Command (`docker compose run --rm app …`) | Purpose |
|---|---|
| `python -m se.cli reproduce` | Compute Tables 1 and 2 in the terminal (no GPU needed) |
| `python -m se.cli run --n 20` | Run 20 TriviaQA questions with the local model |
| `python -m se.cli run --n 20 --dataset csqa --name csqa20` | Chinese dataset |
| `python scripts/analysis.py` | Control experiments and confidence intervals |
| `python scripts/experiments.py` | Follow-up experiments into `docs/` (mount `./docs`) |
| `python scripts/compare_variants.py` | Compare all preprocessing options |
| `python -m pytest` | Tests |

`run` writes to `data/runs/<name>.jsonl` after every question; rerun the same command to resume.
New runs appear in the sidebar after a page reload.

Dashboard tabs: paper vs replication, ROC/PR and score distributions, clustering and scoring
options, question and token inspector, single-question live demo.

## How it works

```
question ──► Ollama (n samples) ──► llama-cpp-python (same GGUF, raw logits, CPU)
                   │                              │
                   └──► Ollama: clustering + correct/wrong ──► scores ──► AUROC / AUPR / FPR@95
```

The Ollama API only returns log-probabilities, while Semantic Energy needs raw logits, so every
answer is re-scored with the same model file. The `check_mae` field stores the log-probability gap
between the two engines (0.01–0.07 on average in first trials).

- **Semantic Energy score:** sum of the mean token logits of the answers in a cluster; the highest
  scoring cluster is chosen (high = low energy = reliable).
- **Semantic Entropy score:** negative entropy of the cluster probabilities.
- The label is the correctness of the chosen cluster's first answer (as in the authors' notebook).

## Replication notes

`reproduce` output, AUROC (%):

| Model / dataset | Energy: paper → ours | Entropy: paper → ours |
|---|---|---|
| ERNIE / CSQA | 80.2 → 80.2 | 77.4 → 77.3 |
| ERNIE / TriviaQA | 81.0 → 81.0 | 75.1 → 75.2 |
| Qwen3 / CSQA | 76.1 → 75.7 | 71.6 → 70.7 |
| Qwen3 / TriviaQA | 74.8 → 79.0 | 69.6 → 71.2 |

- **ERNIE:** with the notebook's token truncation (at the first id `23` after the first two tokens)
  Energy values are identical in Tables 1 and 2.
- **Qwen3:** not exact. The archive holds 9 of the 10 samples and the cluster files contain repeated
  rows. The notebook reads cluster rows by position; we match them by question id (the `position`
  option gets closer to the paper on TriviaQA but breaks CSQA). The cause is not certain.
- **Single-cluster Entropy FPR@95:** all scores are equal, so we get 100 where the paper says 95.
- **The cluster sum matters:** using the cluster *mean* instead drops Qwen3/CSQA AUROC from 75.7 to
  58.9, so part of the advantage over all questions comes from cluster size. On single-cluster
  questions the two are identical.

## How local experiments differ from the paper

Local numbers are not directly comparable with the paper:

- The model is Ollama's 4-bit (Q4_K_M) Qwen3-8B.
- Clustering and labelling use `JUDGE_MODEL` (default: the generator itself) instead of
  `TIGER-Lab/general-verifier`.
- Answers are limited to `--max-tokens` (128).
- Entropy probabilities are temperature-scaled, without top-k/top-p filtering.
- AUROC is very noisy for small runs (n < 100).
- Only Qwen (ChatML) models; `qwen3:4b` is a "thinking"-only build and is not suitable.

### Reliability of the judge model

`python scripts/judge_check.py` (`--dataset csqa`), `qwen3:8b` as judge, 60 examples each from the
authors' Qwen data, balanced between classes:

| Dataset | Correct/wrong agreement | Same/different cluster agreement |
|---|---|---|
| TriviaQA | 59/60 | 51/60 |
| CSQA | 48/60 | 38/60 |

On TriviaQA the labels are close to the authors'; clustering is noisier. On CSQA (especially
clustering) agreement is weak, so do not trust local CSQA results.

**Memory:** do not use the "Live demo" tab while `run` is going in a terminal; llama.cpp would load
a second copy of the model (~5 GB).

The authors' repository had no license file. The full downloaded data is not added to git; the
excerpts that are included are listed under "Where the data comes from".
