"""Agreement of the local judge with the authors' labels (general-verifier).

Uses cached Qwen answers: correctness against `correct`, clustering as pairwise
"same cluster" decisions against the cached clusters.
"""
import argparse
import random

from se import authors, cluster, config, ollama
from se.scoring import valid_clusters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--judge", default=config.JUDGE_MODEL)
    p.add_argument("--dataset", default="triviaqa")
    p.add_argument("--show", type=int, default=0, help="print this many disagreements")
    args = p.parse_args()
    records = authors.load("qwen", args.dataset, *authors.DEFAULTS["qwen"])
    rng = random.Random(0)
    same = cluster.make_verifier(args.judge)

    pool = [(r, s) for r in records for s in r["samples"] if s["correct"] is not None and r["truth"]]
    # half correct, half wrong, so a judge that always says one thing scores 50%
    chosen = (rng.sample([x for x in pool if x[1]["correct"]], args.n // 2)
              + rng.sample([x for x in pool if not x[1]["correct"]], args.n // 2))
    hits = {True: 0, False: 0}
    shown = 0
    for r, s in chosen:
        got = same(r["question"], r["truth"], s["text"])
        hits[s["correct"]] += got == s["correct"]
        if got != s["correct"] and shown < args.show:
            shown += 1
            print(f"- Q: {r['question']}\n  truth: {r['truth']} | authors: {s['correct']} | judge: {got}\n"
                  f"  answer: {s['text'][:250]!r}")
    half = args.n // 2
    print(f"correctness agreement: {sum(hits.values())}/{2 * half}  "
          f"(authors=correct {hits[True]}/{half}, authors=wrong {hits[False]}/{half})")

    pairs = {True: [], False: []}
    for r in rng.sample(records, len(records)):
        cl = valid_clusters(r["clusters"], len(r["samples"]))
        member = {i: k for k, c in enumerate(cl) for i in c}
        for label in (True, False):
            options = [(i, j) for i in member for j in member if i < j and (member[i] == member[j]) == label]
            if options and len(pairs[label]) < half:
                pairs[label].append((r, *rng.choice(options)))
        if all(len(v) >= half for v in pairs.values()):
            break
    agree = {label: sum(same(r["question"], r["samples"][i]["text"], r["samples"][j]["text"]) == label
                        for r, i, j in items) for label, items in pairs.items()}
    print(f"cluster pair agreement: {sum(agree.values())}/{sum(map(len, pairs.values()))}  "
          f"(same {agree[True]}/{len(pairs[True])}, different {agree[False]}/{len(pairs[False])})")
    r, s = chosen[0]
    print("raw judge output:", repr(ollama.chat(args.judge, cluster.PROMPT.format(
        question=r["question"], truth=r["truth"], answer=s["text"]))))


if __name__ == "__main__":
    main()
