"""Common pieces: the data an experiment receives and the interface it implements."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from .. import authors, paper
from ..metrics import compute_metrics

NAMES = {("qwen", "csqa"): "Qwen3 / CSQA", ("qwen", "triviaqa"): "Qwen3 / TriviaQA",
         ("ernie", "csqa"): "ERNIE / CSQA", ("ernie", "triviaqa"): "ERNIE / TriviaQA"}


def load_all():
    return {key: authors.load(*key, *authors.DEFAULTS[key[0]]) for key in paper.TABLE1}


def percent(labels, scores):
    m = compute_metrics(labels, scores)
    return {"n": m["n"], **{k: round(100 * m[k], 1) for k in ("auroc", "aupr", "fpr95")}}


@dataclass
class Result:
    tables: dict[str, pd.DataFrame]
    figures: dict = field(default_factory=dict)  # name -> matplotlib figure


class Experiment(ABC):
    name: str

    @abstractmethod
    def run(self, data: dict) -> Result:
        """`data` maps (model, dataset) to records."""
