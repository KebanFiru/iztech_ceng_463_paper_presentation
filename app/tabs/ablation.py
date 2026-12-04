"""Tab: method comparison."""
import streamlit as st

import charts
from se.metrics import compute_metrics
from se.scoring import METHODS
from sources import arrays, no_data


def render(ctx):
    source = ctx.source
    load_source = ctx.load_source
    if source is None:
        no_data()
    else:
        records, key, local = load_source(source)
        st.write("Effect of clustering (paper §4.3.2) and ways of aggregating scores. "
                 "“No clustering” methods score only the first answer of each question.")
        for single, title in ((False, "All questions"), (True, "Single-cluster questions")):
            values = []
            for method in METHODS:
                labels, scores, _ids = arrays(key, method, single, not local, records)
                values.append(100 * compute_metrics(labels, scores)["auroc"])
            st.plotly_chart(charts.method_bars(list(METHODS.values()), values, list(METHODS), title),
                            width="stretch")
