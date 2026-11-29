"""Common on-disk format shared by the authors' cache and our own runs.

One JSON line per question:
  {"id", "question", "truth", "clusters": [[sample_idx, ...], ...],
   "samples": [{"text", "correct": bool|null, "mean_logit", "logprob", ...}]}
"""
import gzip
import json
from pathlib import Path


def _open(path: Path, mode: str):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode + "t", encoding="utf-8")


def read_records(path) -> list[dict]:
    # split on "\n" only (file iteration), never str.splitlines: answers may contain U+2028
    with _open(Path(path), "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_records(path, records) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp-" + path.name)
    with _open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
