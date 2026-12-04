"""Data access shared by the tabs: cached loading and the sidebar selection."""
import streamlit as st

from se import authors
from se.records import read_records
from se.scoring import evaluate_arrays

MODEL_NAMES = {"qwen": "Qwen3-8B", "ernie": "ERNIE-21B-A3B"}
DATASET_NAMES = {"csqa": "Chinese SimpleQA", "triviaqa": "TriviaQA"}
METRICS = {"auroc": ("AUROC", False), "aupr": ("AUPR", False), "fpr95": ("FPR@95", True)}


@st.cache_data(show_spinner="Preparing the authors' data (a few minutes the first time)…")
def cached_authors(model, dataset, truncation, align):
    return authors.load(model, dataset, truncation, align)


@st.cache_data
def cached_run(path, mtime):
    return read_records(path)


@st.cache_data(show_spinner=False)
def arrays(key, method, single, underflow, _records):
    return evaluate_arrays(_records, method, single_cluster_only=single, underflow=underflow)


class Context:
    """What a tab may depend on: availability, the selected source and a loader."""

    def __init__(self, have_authors, source, override, truncation, align):
        self.have_authors = have_authors
        self.source = source
        self._override = override
        self._choice = (truncation, align)

    def load_source(self, src):
        """-> (records, cache key, is_local)"""
        kind, value = src
        if kind == "authors":
            pre = self._choice if self._override else authors.DEFAULTS[value[0]]
            return cached_authors(*value, *pre), f"{value}{pre}", False
        mtime = value.stat().st_mtime
        return cached_run(str(value), mtime), f"{value}{mtime}", True


def no_data():
    st.info("No data yet. Run `docker compose run --rm app python -m se.cli download` "
            "or run a local experiment.")
