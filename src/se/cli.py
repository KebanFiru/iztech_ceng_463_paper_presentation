"""Command line: download | reproduce | pull | run."""
import argparse
import hashlib
import random
import re
import time

import requests

from . import authors, config, ollama, paper
from .metrics import evaluate
from .records import read_records, write_records

DRIVE_URL = ("https://drive.usercontent.google.com/download"
             "?id=16ykjWpLV1bY82IRFpvMhzHyKIq9Me02J&export=download&confirm=t")
SHA256 = "78e10b91a1e202e669e0acd2fa1b84b67aa3cd57def33e9e5655f0188691c239"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(_):
    path = config.AUTHORS_RAW
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with requests.get(DRIVE_URL, stream=True, timeout=60) as r, open(part, "wb") as f:
            r.raise_for_status()
            for block in r.iter_content(1 << 20):
                f.write(block)
        part.replace(path)
    if sha256(path) != SHA256:
        raise SystemExit(f"{path}: SHA-256 mismatch; delete the file and download it again.")
    authors.extract()
    print("Authors' data ready:", config.AUTHORS)


def reproduce(_):
    for number, table, single in ((1, paper.TABLE1, False), (2, paper.TABLE2, True)):
        print(f"\nTable {number}  (AUROC / AUPR / FPR95, %)")
        for model, dataset in table:
            recs = authors.load(model, dataset, *authors.DEFAULTS[model])
            for method, key in (("energy_notebook", "energy"), ("entropy", "entropy")):
                m = evaluate(recs, method, single_cluster_only=single)
                ours = " ".join(f"{100 * m[k]:5.1f}" for k in ("auroc", "aupr", "fpr95"))
                ref = " ".join(f"{v:5.1f}" for v in table[(model, dataset)][key])
                print(f"{model:6}{dataset:9}{key:8} n={m['n']:5}  ours {ours}   paper {ref}")


def pull(args):
    last = None
    for msg in ollama.pull(args.model):
        if msg.get("total"):
            line = f"{msg['status']} {100 * msg.get('completed', 0) // msg['total']}%"
        else:
            line = msg["status"]
        if line != last:
            print(line, flush=True)
            last = line


def run_path(name):
    if not re.fullmatch(r"[\w.-]+", name):
        raise SystemExit("A run name may only contain letters, digits, '.', '_' and '-'.")
    return config.RUNS / f"{name}.jsonl"


def run(args):
    from .logits import LogitScorer
    from .pipeline import run_question

    # questions and ground truths come from the authors' cache, so ids are comparable
    source = authors.load("qwen", args.dataset, *authors.DEFAULTS["qwen"])
    source = [r for r in source if r["truth"]]
    chosen = random.Random(args.seed).sample(source, min(args.n, len(source)))
    out = run_path(args.name or f"{args.model.replace(':', '-').replace('/', '-')}_{args.dataset}")
    done = read_records(out) if out.exists() else []
    settings = {"model": args.model, "judge": args.judge, "dataset": args.dataset,
                "samples": args.samples, "temperature": args.temperature,
                "max_tokens": args.max_tokens, "seed": args.seed}
    if done and done[0].get("settings") != settings:
        raise SystemExit(f"{out} was produced with different settings; pass a new name with --name.")
    seen = {r["id"] for r in done}
    scorer = LogitScorer(args.model, n_gpu_layers=args.gpu_layers)
    todo = [r for r in chosen if r["id"] not in seen]
    start = time.time()
    for i, q in enumerate(todo, 1):
        rec = run_question(scorer, q["id"], q["question"], q["truth"], n=args.samples,
                           seed=args.seed, temperature=args.temperature,
                           max_tokens=args.max_tokens, judge_model=args.judge)
        rec["settings"] = settings
        done.append(rec)
        write_records(out, done)  # resumable after every question
        eta = (time.time() - start) / i * (len(todo) - i)
        mae = [s["check_mae"] for s in rec["samples"] if s["check_mae"] is not None]
        print(f"[{i}/{len(todo)}] clusters={len(rec['clusters'])} "
              f"correct={sum(bool(s['correct']) for s in rec['samples'])}/{args.samples} "
              f"logprob gap={sum(mae) / max(len(mae), 1):.3f} remaining≈{eta / 60:.1f} min", flush=True)
    print("Result:", out)
    for method in ("energy_notebook", "entropy"):
        m = evaluate(done, method, underflow=False)
        print(method, {k: round(v, 3) for k, v in m.items()})


def main():
    p = argparse.ArgumentParser(prog="se")
    sub = p.add_subparsers(required=True)
    sub.add_parser("download", help="download the authors' intermediate outputs").set_defaults(fn=download)
    sub.add_parser("reproduce", help="recompute Tables 1 and 2").set_defaults(fn=reproduce)
    q = sub.add_parser("pull", help="pull an Ollama model")
    q.add_argument("model", nargs="?", default=config.GEN_MODEL)
    q.set_defaults(fn=pull)
    q = sub.add_parser("run", help="run an experiment with a local model")
    q.add_argument("--dataset", choices=["triviaqa", "csqa"], default="triviaqa")
    q.add_argument("--n", type=int, default=20, help="number of questions")
    q.add_argument("--samples", type=int, default=10)
    q.add_argument("--model", default=config.GEN_MODEL)
    q.add_argument("--judge", default=config.JUDGE_MODEL)
    q.add_argument("--temperature", type=float, default=0.6)
    q.add_argument("--max-tokens", type=int, default=128)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--gpu-layers", type=int, default=0)
    q.add_argument("--name")
    q.set_defaults(fn=run)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
