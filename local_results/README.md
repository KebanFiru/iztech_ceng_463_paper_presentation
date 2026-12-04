# Local experiment results (our own run)

> **Source of the data:** the questions and correct answers in this folder are taken from the data released by the authors of the paper **Semantic Energy: Detecting LLM Hallucination Beyond Entropy** (Ma et al., arXiv:2508.14496, https://github.com/MaHuanAAA/SemanticEnergy); the questions come from their TriviaQA set. The model answers, logits, labels and metrics are from our own run.

The method of **Semantic Energy: Detecting LLM Hallucination Beyond Entropy** with a local 4-bit qwen3:8b (Ollama + llama.cpp). These are **not** the paper's results. There are far too few questions to draw conclusions about the methods, and the labels come from a local judge model.

## qwen3-8b_triviaqa_20

20 questions, 200 answers; 49.0% correct

| Method | n | AUROC | AUPR | FPR@95 |
|---|---|---|---|---|
| Semantic Energy (authors' notebook) | 20 | 81.8 | 87.4 | 55.6 |
| Semantic Entropy (authors' notebook) | 20 | 79.8 | 89.3 | 88.9 |
| Energy, cluster mean | 20 | 66.7 | 66.6 | 77.8 |
| Entropy, length-normalised | 20 | 78.8 | 86.3 | 66.7 |
| Mean log-prob, no clustering (first sample) | 20 | 78.0 | 84.6 | 70.0 |
| Cluster size only (no logits) | 20 | 81.3 | 86.3 | 66.7 |
| Entropy from cluster frequency (no probabilities) | 20 | 77.8 | 84.6 | 66.7 |
| Energy, no clustering (first sample) | 20 | 86.0 | 87.0 | 40.0 |
| Probability, no clustering (first sample) | 20 | 86.0 | 83.8 | 40.0 |
