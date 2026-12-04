# Follow-up experiments

These go beyond the paper. All of them re-analyse the authors' cached outputs; **no model was run**.
Full tables are in [results/](results/), figures in [figures/](figures/). To regenerate:

```bash
docker compose run --rm -v ./docs:/app/docs:z app python scripts/experiments.py
```

(about 40 minutes on a loaded laptop, mostly bootstrap). CI = paired bootstrap over questions,
1000 resamples, 95%. Order of the four data columns: Qwen3/CSQA, Qwen3/TriviaQA, ERNIE/CSQA,
ERNIE/TriviaQA. CSQA is Chinese SimpleQA.

## Status of the proposals

| Proposal | Status |
|---|---|
| 1. One fixed answer/label per question | Done |
| 1. Length-normalised entropy as baseline, with CIs | Done |
| 1. Human check of the judge labels | **Prepared only**: `scripts/experiments.py` writes `results/human_check_sheet.csv` (50 rows, empty `human_label`); not committed because it quotes the authors' data |
| 2a. Mixture of cluster share and mean logit | Done |
| 2b. Two-stage (agreement, then mean logit) | Done (our own formulation) |
| 2c. SNNE-style pairwise similarity + logit | **Not done** (needs a similarity model and the method's exact formula) |
| 3. Adaptive sampling | Done (simulated on cached samples) |
| 4. Constant added to logits; pooling models | Done |
| 4. Quantization comparison | **Not done** (needs model runs) |
| 5. general-verifier judge, 200 questions, top-k/top-p | **Not done** (needs model runs) |

## 1. Fair comparison

**Question.** In the paper's protocol each method is judged on the answer it picks. Does the
conclusion survive when all methods share one label per question? Rules: first sample (a random
draw, not a greedy answer) and the first member of the largest cluster.

**Energy − length-normalised Entropy, AUROC points [95% CI]:**

| Label rule | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| own pick (paper) | 3.0 [2.1, 4.0] | 6.1 [5.2, 6.9] | 1.2 [0.3, 1.9] | 4.8 [3.8, 5.7] |
| first sample | 3.0 [2.3, 3.9] | 6.1 [5.3, 6.9] | 0.9 [0.2, 1.5] | 4.8 [3.9, 5.8] |
| largest cluster | 3.1 [2.3, 3.9] | 6.2 [5.3, 7.0] | 0.8 [0.2, 1.5] | 5.0 [4.0, 5.9] |

**Same difference for FPR@95 (positive = Energy worse):**

| Label rule | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| own pick (paper) | 0.3 [−3.6, 4.7] | 3.2 [0.7, 5.5] | 3.2 [−2.1, 5.9] | 3.1 [0.8, 5.3] |
| first sample | 2.6 [−2.5, 4.8] | 2.4 [−0.2, 4.9] | 1.3 [−1.9, 4.4] | 2.4 [0.1, 3.9] |
| largest cluster | 0.9 [−2.9, 4.4] | 2.5 [0.0, 4.9] | 1.2 [−2.2, 6.4] | 2.3 [0.0, 4.3] |

**Reading.** Energy's AUROC advantage survives both fixed labels and the stronger baseline, but is
under 1.5 points on ERNIE/CSQA. On FPR@95 the normalised Entropy is ahead by point estimate
everywhere, yet the difference is clearly non-zero only on TriviaQA (and borderline for some label
rules). On CSQA neither method is distinguishably better.

![AUROC intervals](figures/fair_ci_auroc.png)
![FPR95 intervals](figures/fair_ci_fpr95.png)

## 2. Combining agreement and logits

**Question.** Can an explicit combination do better than the notebook's summed score?
Mixture: `λ·cluster share + (1−λ)·scaled mean logit`; λ and the scaling range are **chosen on a 20%
dev split** (seed 0) and every number below is from the other 80%. Two-stage: largest share first,
mean logit breaks ties (no fitted parameter).

| AUROC / FPR@95 (test split) | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| Energy (notebook) | 75.3 / 75.4 | 79.3 / 69.8 | 80.0 / 64.8 | 80.6 / 64.7 |
| Mixture (λ) | 75.1 / 76.5 (0.55) | 78.7 / 70.1 (0.50) | 79.1 / 69.2 (0.50) | 80.3 / 63.3 (0.60) |
| Two-stage | 75.3 / 74.5 | 79.2 / 70.5 | 80.1 / 65.0 | 80.6 / 66.2 |

**Reading.** A negative result. The mixture is slightly worse in AUROC (CI below zero on three of
four, borderline on ERNIE/TriviaQA); the two-stage rule is indistinguishable from Energy. This indicates that the notebook's sum
already behaves like "agreement first, logits break ties" (see experiment 4). Neither idea reduces
the dependence on cluster size.

![Combined AUROC](figures/combined_auroc.png)
![Choosing lambda](figures/combined_lambda.png)

## 3. Adaptive sampling

**Rule.** Take the first 3 answers; if they fall in one cluster stop, otherwise use all (9 for Qwen,
7 for ERNIE: the cache does not hold 10).

| | Qwen CSQA | Qwen TriviaQA | ERNIE CSQA | ERNIE TriviaQA |
|---|---|---|---|---|
| Samples per question (all → adaptive) | 9 → 5.40 | 9 → 4.35 | 7 → 4.72 | 7 → 3.79 |
| False early stops (% of early stops) | 24.3 | 12.9 | 20.7 | 9.2 |
| AUROC, all samples | 75.7 | 79.0 | 80.2 | 81.0 |
| AUROC, adaptive, sum | 49.8 | 50.3 | 57.6 | 53.0 |
| AUROC, adaptive, sum / samples used | 73.8 | 77.1 | 78.7 | 78.0 |
| FPR@95, all → adaptive (/ samples) | 74.0 → 73.7 | 69.5 → 70.1 | 65.0 → 64.6 | 63.7 → 65.8 |

**Reading.** Sampling cost drops by 33–52% for a loss of 1.5–3.0 AUROC points, **but only if the
score is divided by the number of samples used**. The notebook's raw sum collapses to near chance,
because a question that stops at 3 gets a smaller sum precisely when the model agreed with itself.
Eq. 14's `1/n`, irrelevant with a fixed n, is essential here. A "false early stop" is a question
whose full set of answers has more than one cluster. Clusters built on all samples were restricted
to the first 3, which only approximates re-clustering. No CIs were computed.

![Adaptive AUROC](figures/adaptive_auroc.png)
![Adaptive cost](figures/adaptive_cost.png)

## 4. Robustness

**Constant shift.** Adding `c` to every logit leaves the softmax, and therefore the model,
unchanged, but turns a cluster's score into `Σ mean logit + c·|cluster|`.

| AUROC of summed Energy | c = −60 | c = −40 | c = 0 | c = 1000 |
|---|---|---|---|---|
| Qwen CSQA | 64.5 | 75.4 | 75.7 | 75.6 |
| Qwen TriviaQA | 72.9 | 78.6 | 79.0 | 78.9 |
| ERNIE CSQA | 21.3 | 64.4 | 80.2 | 80.3 |
| ERNIE TriviaQA | 28.4 | 69.9 | 81.0 | 81.0 |

**Reading.** The score depends on the logits' arbitrary zero point. It works because logits happen
to be large and positive, so that more members always means a bigger sum; large positive shifts
change nothing, while negative shifts penalise agreement and can push AUROC far below chance. The
cluster-mean variant is invariant to `c` but is much weaker (57.5–66.1). As `c` grows the sum tends
to "cluster size first, summed logits break ties", essentially the two-stage rule of experiment 2,
which is why the two score alike.

![Shift](figures/robustness_shift.png)

**Pooling two models** (one ranking over Qwen and ERNIE answers):

| AUROC / FPR@95 | CSQA | TriviaQA |
|---|---|---|
| Sum, raw logits | 63.9 / 76.3 | 64.6 / 73.7 |
| Sum, z-scored per model | 61.3 / 94.1 | 63.6 / 91.8 |
| Cluster mean, raw logits | 46.7 / 93.4 | 51.2 / 89.8 |
| Cluster mean, z-scored per model | 58.1 / 89.3 | 65.8 / 85.5 |

**Reading.** Raw energies are not comparable across models. Per-model z-scoring fixes this for the
shift-invariant cluster mean: the pooled 58.1 / 65.8 matches its within-model values (57.5–58.9 on
CSQA, 65.7–66.1 on TriviaQA). The z-scored *sum* row does not measure calibration: z-scoring centres
the logits at zero, which is the harmful shift above, and its within-model AUROC already falls to
61.1–64.3. Models also differ in sample count (9 vs 7), which affects the raw sum. No CIs were
computed.

![Pooled](figures/robustness_pooled.png)

## Caveats common to all

- One set of cached samples per model; labels and clusters come from the authors' verifier model
  and have not been checked by a human.
- Qwen results already differ from the paper (see the README).
- Many comparisons were made without multiplicity correction; treat borderline intervals as such.
