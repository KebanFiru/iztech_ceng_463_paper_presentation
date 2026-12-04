"""Command line: download | reproduce | pull | run. Argument parsing and printing only."""
import argparse
import functools

from . import authors, config, paper
from .download import download_authors_data
from .metrics import evaluate
from .ollama import OllamaClient


def download(_):
    print("Authors' data ready:", download_authors_data())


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
    for msg in OllamaClient().pull(args.model):
        if msg.get("total"):
            line = f"{msg['status']} {100 * msg.get('completed', 0) // msg['total']}%"
        else:
            line = msg["status"]
        if line != last:
            print(line, flush=True)
            last = line


def run(args):
    from .cluster import Verifier
    from .logits import LogitScorer
    from .pipeline import Pipeline, Sampler, SamplingSettings
    from .runner import choose_questions, run_experiment, run_path

    out = run_path(args.name or f"{args.model.replace(':', '-').replace('/', '-')}_{args.dataset}")
    client = OllamaClient()
    pipeline = Pipeline(Sampler(client, args.model),
                        LogitScorer(args.model, n_gpu_layers=args.gpu_layers),
                        Verifier(client, args.judge))
    settings = {"model": args.model, "judge": args.judge, "dataset": args.dataset,
                "samples": args.samples, "temperature": args.temperature,
                "max_tokens": args.max_tokens, "seed": args.seed}
    done = run_experiment(
        pipeline, choose_questions(args.dataset, args.n, args.seed),
        SamplingSettings(args.samples, args.seed, args.temperature, args.max_tokens),
        out, settings, report=functools.partial(print, flush=True))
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
