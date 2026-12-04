"""Streamlit demo for "Semantic Energy" (arXiv:2508.14496): page layout only."""
import streamlit as st

from se import authors, config, paper
from sources import DATASET_NAMES, MODEL_NAMES, Context
from tabs import ablation, curves, inspector, live, tables

st.set_page_config(page_title="Semantic Energy demo", layout="wide")

have_authors = config.AUTHORS.exists() or config.AUTHORS_RAW.exists()
run_files = sorted(p for p in config.RUNS.glob("*.jsonl") if not p.name.startswith("tmp-"))

st.title("Semantic Energy: hallucination detection")
st.caption("Ma et al., arXiv:2508.14496 · replication from the authors' intermediate outputs, plus local experiments")

with st.sidebar:
    st.header("Data source")
    # English datasets first, so the dashboard opens on readable questions
    english_first = sorted(paper.TABLE1, key=lambda k: k[1] != "triviaqa")
    sources = [("authors", k) for k in english_first] if have_authors else []
    sources += [("run", p) for p in run_files]
    source = None
    if sources:
        source = st.selectbox(
            "Used by the curves, ablation and inspector tabs", sources,
            format_func=lambda s: f"Authors · {MODEL_NAMES[s[1][0]]} · {DATASET_NAMES[s[1][1]]}"
            if s[0] == "authors" else f"Local · {s[1].stem}")
    if source and source[0] == "run":
        st.warning("Local run: labels and clusters come from a local judge model (see the agreement "
                   "table in the README). Numbers are not directly comparable with the paper.")
    st.header("Preprocessing (authors' data)")
    override = st.toggle("Override defaults", help="Default: the notebook's truncation for ERNIE, "
                         "full sequences for Qwen. Clusters matched by question id.")
    truncation = st.selectbox("Token truncation", authors.TRUNCATIONS, disabled=not override)
    align = st.selectbox("Cluster alignment", ("id", "position"), disabled=not override)

context = Context(have_authors, source, override, truncation, align)
TABS = (("Tables 1 and 2", tables), ("Curves and distributions", curves),
        ("Method comparison", ablation), ("Question inspector", inspector), ("Live demo", live))
for container, (_, tab) in zip(st.tabs([title for title, _ in TABS]), TABS):
    with container:
        tab.render(context)
