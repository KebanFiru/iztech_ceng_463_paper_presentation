"""Turn the authors' cached model outputs into our record format."""
import json
import math
import tarfile
from statistics import mean

from . import config
from .records import read_records, write_records

CLUSTER_FILES = {
    ("ernie", "csqa"): "semantic_clusters.jsonl",
    ("ernie", "triviaqa"): "semantic_clusters.jsonl",
    ("qwen", "csqa"): "semantic_clusters_csqa.jsonl",
    ("qwen", "triviaqa"): "semantic_cluster.jsonl",
}
LIMITS = {"csqa": 3000, "triviaqa": 5000}
EOS = {"ernie": 2, "qwen": 151645}
# How token sequences are cut before averaging; see README "Replication notes".
TRUNCATIONS = ("full", "before_eos", "notebook")
# (truncation, cluster alignment) used by default: the notebook's own settings for
# ERNIE (reproduces Energy exactly); full sequences and id alignment for Qwen.
DEFAULTS = {"ernie": ("notebook", "id"), "qwen": ("full", "id")}


def cut(token_ids, model, how):
    if how == "full":
        return len(token_ids)
    if how == "before_eos":
        marker, start = EOS[model], 0
    elif how == "notebook":  # cell 0 of the notebook: first token 23 at position >= 2
        marker, start = 23, 2
    else:
        raise ValueError(how)
    try:
        return max(token_ids.index(marker, start), 1)
    except ValueError:
        return len(token_ids)


def extract():
    """Unpack the downloaded archive (data filter blocks path traversal)."""
    if config.AUTHORS.exists():
        return
    if not config.AUTHORS_RAW.exists():
        raise FileNotFoundError(f"{config.AUTHORS_RAW} is missing; first run: python -m se.cli download")
    with tarfile.open(config.AUTHORS_RAW) as tar:
        tar.extractall(config.AUTHORS.parent, filter="data")


def _jsonl(path):
    return read_records(path)


def build(model, dataset, truncation, align="id") -> list[dict]:
    """align="position" reads cluster line N for question N, as the notebook does.

    That is only equivalent to "id" when the cluster file has no repeated rows
    (true for ERNIE, false for Qwen).
    """
    base = config.AUTHORS / model / dataset
    limit = LIMITS[dataset]
    clusters = {}
    for pos, row in enumerate(_jsonl(base / CLUSTER_FILES[(model, dataset)])):
        key = pos if align == "position" else int(row["question_id"])
        clusters.setdefault(key, row)  # qwen files contain repeats
    files = sorted(base.glob("response_*.json*"), key=lambda p: int(p.stem.split("_")[1]))
    samples = {q: [] for q in range(limit)}
    truth = {}
    for f in files:
        idx = int(f.stem.split("_")[1])
        judged = {int(j["question_idx"]): j for j in
                  json.loads((base / f"judgement_{idx}.json").read_text(encoding="utf-8"))}
        for row in _jsonl(f):
            q = int(row["question_id"])
            if q >= limit:
                continue
            end = cut(row["token_ids"], model, truncation)
            probs = row["probs"][:end]
            j = judged.get(q)
            if j:
                truth[q] = j["truth_label"]
            samples[q].append({
                "text": row["answer"],
                "correct": None if j is None else str(j["correct"]) == "True",
                "mean_logit": mean(row["logits"][:end]),
                # -1e9 stands for log(0); keeps the file strict JSON
                "logprob": sum(math.log(p) if p > 0 else -1e9 for p in probs),
                "n_tokens": end,
                "file": idx,
            })
    return [{"id": q, "question": clusters[q]["question"], "truth": truth.get(q, ""),
             "clusters": clusters[q]["clusters"], "samples": samples[q]}
            for q in range(limit) if q in clusters and samples[q]]


def processed_path(model, dataset, truncation, align="id"):
    return config.PROCESSED / f"{model}_{dataset}_{truncation}_{align}.jsonl.gz"


def load(model, dataset, truncation="notebook", align="id") -> list[dict]:
    path = processed_path(model, dataset, truncation, align)
    if not path.exists():
        extract()
        write_records(path, build(model, dataset, truncation, align))
    return read_records(path)


def token_detail(model, dataset, question_id, file_idx):
    """Raw per-token logits/probs of one cached response (for the inspector)."""
    base = config.AUTHORS / model / dataset
    path = next(base.glob(f"response_{file_idx}.json*"))
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if int(row["question_id"]) == question_id:
                    return row
    return None
