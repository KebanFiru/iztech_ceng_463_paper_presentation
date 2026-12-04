"""Tab: curves and distributions."""
import numpy as np
import pandas as pd
import streamlit as st

import charts
from se.metrics import compute_metrics, curves
from se.scoring import METHODS, valid_clusters
from sources import METRICS, arrays, no_data


def render(ctx):
    source = ctx.source
    load_source = ctx.load_source
    if source is None:
        no_data()
    else:
        records, key, local = load_source(source)
        c1, c2 = st.columns(2)
        chosen = c1.multiselect("Methods", list(METHODS), ["energy_notebook", "entropy"],
                                format_func=METHODS.get)
        single = c2.checkbox("Single-cluster questions only (Table 2)")
        series, table, data = [], [], {}
        for method in chosen:
            labels, scores, _ids = arrays(key, method, single, not local, records)
            m = compute_metrics(labels, scores)
            table.append({"Method": METHODS[method], "Questions": m["n"],
                          "Correct %": round(100 * m["positive_rate"], 1),
                          **{METRICS[k][0]: round(100 * m[k], 1) for k in METRICS}})
            data[method] = (labels, scores)
            if not np.isnan(m["auroc"]):
                series.append((method, METHODS[method], curves(labels, scores)))
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        if series:
            left, right = st.columns(2)
            left.plotly_chart(charts.curve(series, "roc"), width="stretch")
            right.plotly_chart(charts.curve(series, "pr"), width="stretch")
        elif chosen:
            st.warning("Curves need both correct and wrong examples; run more questions.")
        for column, method in zip(st.columns(max(len(data), 1)), data):
            column.plotly_chart(charts.histogram(*data[method], METHODS[method], "Confidence score"),
                                width="stretch")
        counts = {}
        for r in records:
            cl = valid_clusters(r["clusters"], len(r["samples"]))
            if cl:
                largest = max(cl, key=len)
                correct = r["samples"][largest[0]]["correct"]
                if correct is not None:
                    counts.setdefault(len(cl), []).append(correct)
        ks = sorted(counts)
        left, right = st.columns(2)
        left.plotly_chart(charts.bars(ks, [len(counts[k]) for k in ks], "Number of clusters",
                                      "Clusters", "Questions"), width="stretch")
        right.plotly_chart(charts.bars(
            ks, [100 * np.mean(counts[k]) for k in ks], "Accuracy of the largest cluster",
            "Clusters", "Correct (%)"), width="stretch")
