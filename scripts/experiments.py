"""Run every follow-up experiment and write docs/results/*.csv|md and docs/figures/*.png.

Also prepares a sheet for the human check of the labels (not filled in by any program).
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from se.experiments import ALL, load_all

DOCS = Path(__file__).resolve().parents[1] / "docs"


def markdown(frame):
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in frame.itertuples(index=False)]
    return "\n".join([head, "|" + "---|" * len(frame.columns), *rows]) + "\n"


def annotation_sheet(data, n=50, seed=0):
    rng = random.Random(seed)
    pool = [(r, s) for r in data[("qwen", "triviaqa")] for s in r["samples"]
            if s["correct"] is not None and r["truth"]]
    chosen = (rng.sample([x for x in pool if x[1]["correct"]], n // 2)
              + rng.sample([x for x in pool if not x[1]["correct"]], n // 2))
    rng.shuffle(chosen)
    return pd.DataFrame([{"question_id": r["id"], "question": r["question"], "truth": r["truth"],
                          "answer": s["text"], "authors_label": s["correct"], "human_label": ""}
                         for r, s in chosen])


def main():
    (DOCS / "results").mkdir(parents=True, exist_ok=True)
    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    data = load_all()
    for experiment in ALL:
        result = experiment.run(data)
        for name, table in result.tables.items():
            table.to_csv(DOCS / "results" / f"{name}.csv", index=False)
            (DOCS / "results" / f"{name}.md").write_text(markdown(table), encoding="utf-8")
        for name, figure in result.figures.items():
            figure.savefig(DOCS / "figures" / f"{name}.png", dpi=140)
            plt.close(figure)
        print("done:", experiment.name, flush=True)
    sheet = DOCS / "results" / "human_check_sheet.csv"
    if not sheet.exists():  # never overwrite human annotations
        annotation_sheet(data).to_csv(sheet, index=False)


if __name__ == "__main__":
    main()
