"""Resumable local experiment over a set of questions."""
import random
import re
import time

from . import authors, config
from .records import read_records, write_records


def run_path(name):
    if not re.fullmatch(r"[\w.-]+", name):
        raise SystemExit("A run name may only contain letters, digits, '.', '_' and '-'.")
    return config.RUNS / f"{name}.jsonl"


def choose_questions(dataset, n, seed):
    """Questions and ground truths come from the authors' cache, so ids are comparable."""
    source = authors.load("qwen", dataset, *authors.DEFAULTS["qwen"])
    source = [r for r in source if r["truth"]]
    return random.Random(seed).sample(source, min(n, len(source)))


def run_experiment(pipeline, questions, sampling, out, settings, report=print):
    done = read_records(out) if out.exists() else []
    if done and done[0].get("settings") != settings:
        raise SystemExit(f"{out} was produced with different settings; pass a new name with --name.")
    seen = {r["id"] for r in done}
    todo = [q for q in questions if q["id"] not in seen]
    start = time.time()
    for i, q in enumerate(todo, 1):
        rec = pipeline.run(q["id"], q["question"], q["truth"], sampling)
        rec["settings"] = settings
        done.append(rec)
        write_records(out, done)  # resumable after every question
        eta = (time.time() - start) / i * (len(todo) - i)
        mae = [s["check_mae"] for s in rec["samples"] if s["check_mae"] is not None]
        report(f"[{i}/{len(todo)}] clusters={len(rec['clusters'])} "
               f"correct={sum(bool(s['correct']) for s in rec['samples'])}/{sampling.n} "
               f"logprob gap={sum(mae) / max(len(mae), 1):.3f} remaining≈{eta / 60:.1f} min")
    return done
