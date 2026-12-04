import json

import numpy as np

from se import authors, cluster, ollama
from se.pipeline import Pipeline, Sampler, SamplingSettings
from se.metrics import compute_metrics
from se.records import read_records, write_records
from se.scoring import (METHODS, REGISTRY, evaluate_arrays, largest_cluster, score_question,
                        valid_clusters)


def test_energy_prefers_cluster_with_largest_summed_logit():
    score, rep = score_question("energy_notebook", [10, 11, 30], [0, 0, 0], [[0, 1], [2]])
    assert (score, rep) == (30, 2)
    score, rep = score_question("energy_cluster_mean", [10, 11, 30], [0, 0, 0], [[2], [0, 1]])
    assert (score, rep) == (30, 2)


def test_single_cluster_entropy_is_exactly_zero_but_energy_varies():
    a = score_question("entropy", [10, 11, 12], [-1.3, -2.7, -0.4], [[0, 1, 2]])[0]
    b = score_question("energy_notebook", [10, 11, 12], [-1, -2, -3], [[0, 1, 2]])[0]
    assert a == 0 and b == 33


def test_log_space_entropy_survives_underflow():
    clusters = [[0], [1]]
    assert score_question("entropy", [0, 0], [-2000, -2001], clusters, underflow=False)[1] == 0
    assert score_question("entropy", [0, 0], [-2000, -2001], clusters, underflow=False)[0] < 0


def test_missing_samples_are_dropped_and_unlabelled_skipped():
    assert valid_clusters([[0, 9], [9]], 9) == [[0]]
    record = {"id": 1, "clusters": [[0]], "samples": [{"mean_logit": 1, "logprob": 0, "correct": None}]}
    assert len(evaluate_arrays([record], "energy_notebook")[0]) == 0


def test_metrics_perfect_separation():
    m = compute_metrics(np.array([0, 0, 1, 1]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert (m["auroc"], m["aupr"], m["fpr95"]) == (1.0, 1.0, 0.0)


def test_truncation():
    assert authors.cut([23, 5, 23, 2], "ernie", "notebook") == 2
    assert authors.cut([5, 7, 2], "ernie", "before_eos") == 2
    assert authors.cut([5, 7, 2], "ernie", "full") == 3


def test_greedy_clustering_and_decision():
    same = lambda q, a, b: a[0] == b[0]
    assert cluster.greedy_clusters("q", ["a1", "b1", "a2"], same) == [[0, 2], [1]]
    assert cluster.parse_decision("Final Decision: Yes")
    assert not cluster.parse_decision("Final Decision: No")


def test_records_keep_unicode_line_separator(tmp_path):
    rows = [{"text": "a b"}]
    write_records(tmp_path / "x.jsonl", rows)
    assert read_records(tmp_path / "x.jsonl") == rows


def test_model_blob(tmp_path):
    manifest = tmp_path / "manifests/registry.ollama.ai/library/qwen3/8b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:abc"}]}))
    assert ollama.model_blob("qwen3:8b", tmp_path) == tmp_path / "blobs/sha256-abc"


class FakeClient:
    def generate(self, model, prompt, seed, **kw):
        return {"response": f"a{seed % 2}", "done_reason": "stop",
                "logprobs": [{"token": f"a{seed % 2}", "logprob": -0.5}]}


class FakeLogits:
    def score(self, prompt, answer, add_eos, temperature):
        return {"tokens": ["a"], "logits": [3.0], "logprobs_t1": [-0.5], "logprobs_t": [-0.4]}


def test_pipeline_runs_with_injected_fakes():
    pipeline = Pipeline(Sampler(FakeClient(), "qwen3:8b"), FakeLogits(),
                        lambda q, truth, answer: truth == answer)
    record = pipeline.run(7, "q", "a1", SamplingSettings(n=4, seed=1))
    assert record["clusters"] == [[0, 2], [1, 3]]
    assert [s["correct"] for s in record["samples"]] == [True, False, True, False]
    assert record["samples"][0]["check_mae"] == 0


def test_label_rules_and_registry_extension():
    record = {"id": 1, "clusters": [[0], [1, 2]], "samples": [
        {"mean_logit": v, "logprob": -1, "correct": c} for v, c in ((9, True), (1, False), (1, True))]}
    assert evaluate_arrays([record], "energy_notebook")[0][0] == 1
    assert evaluate_arrays([record], "energy_notebook", label_rule=largest_cluster)[0][0] == 0
    assert set(METHODS) == set(REGISTRY)
