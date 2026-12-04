# Architecture

The code is organised around the SOLID principles. The refactor was checked to be
number-preserving: 144 metric records (every dataset × method × subset × underflow setting) and the
output of `scripts/analysis.py` were identical before and after.

## Modules

| Module | Responsibility |
|---|---|
| `se/records.py` | The record format and its file I/O |
| `se/download.py`, `se/authors.py` | Fetching the authors' archive; converting it to records |
| `se/scoring.py` | Scoring strategies, label rules, evaluation over questions |
| `se/metrics.py`, `se/stats.py` | AUROC / AUPR / FPR@95; paired bootstrap |
| `se/ollama.py` | Ollama REST client, prompt, model file lookup |
| `se/logits.py` | Raw logits through llama.cpp |
| `se/cluster.py` | Verifier and greedy semantic clustering |
| `se/pipeline.py`, `se/runner.py` | One question end to end; a resumable run over many |
| `se/experiments/` | One module per follow-up experiment |
| `se/cli.py` | Argument parsing and printing |
| `app/` | `dashboard.py` (layout), `sources.py` (data access), `tabs/` (one module per tab) |

## How the principles show up

- **Single responsibility:** download, run loop, statistics and each dashboard tab have their own
  module instead of living in the CLI or one large script.
- **Open/closed:** a new score is a new `Scorer` class registered in `scoring.REGISTRY`; a new
  experiment is a new `Experiment` subclass listed in `experiments.ALL`. Evaluation code is unchanged.
- **Liskov substitution:** every `Scorer` returns `(confidence, representative index)`, so any of them,
  including the fitted `Mixture`, works with `evaluate_arrays`.
- **Interface segregation:** scorers only see a `QuestionView` (no labels); label rules only see
  clusters and the chosen index; a dashboard tab only receives a small `Context`.
- **Dependency inversion:** `Pipeline`, `Sampler` and `Verifier` receive their client, logit scorer and
  verifier as arguments, so the live path is tested with fakes and no model.

## Limits

`se/authors.py` still handles the quirks of the authors' files in one module, and configuration is a
module of constants rather than an injected object. The project is small enough that further
abstraction would add more code than it removes.
