"""Tab: paper vs replication."""
import pandas as pd
import streamlit as st

import charts
from se import paper
from se.metrics import compute_metrics
from sources import DATASET_NAMES, METRICS, MODEL_NAMES, arrays, no_data


def render(ctx):
    have_authors = ctx.have_authors
    load_source = ctx.load_source
    if not have_authors:
        no_data()
    else:
        c1, c2 = st.columns(2)
        number = c1.radio("Table", (1, 2), horizontal=True, format_func=lambda n:
                          "1 · all questions" if n == 1 else "2 · single-cluster questions only")
        metric = c2.radio("Metric", list(METRICS), horizontal=True,
                          format_func=lambda m: METRICS[m][0])
        reference = paper.TABLE1 if number == 1 else paper.TABLE2
        bars, rows = [], []
        for (model, dataset), ref in reference.items():
            recs, key, _ = load_source(("authors", (model, dataset)))
            group = f"{MODEL_NAMES[model]}<br>{DATASET_NAMES[dataset]}"
            for method, short, label in (("entropy", "entropy", "Entropy"),
                                         ("energy_notebook", "energy", "Energy")):
                labels, scores, _ids = arrays(key, method, number == 2, True, recs)
                ours = compute_metrics(labels, scores)
                for i, m in enumerate(METRICS):
                    value, target = 100 * ours[m], ref[short][i]
                    rows.append({"Model": MODEL_NAMES[model], "Dataset": DATASET_NAMES[dataset],
                                 "Method": label, "Metric": METRICS[m][0], "Paper": target,
                                 "Ours": round(value, 1), "Diff": round(value - target, 1),
                                 "Questions": ours["n"]})
                    if m == metric:
                        bars += [{"group": group, "series": f"Paper · {label}", "value": target},
                                 {"group": group, "series": f"Ours · {label}", "value": value}]
        st.plotly_chart(charts.paper_vs_ours(bars, *METRICS[metric]), width="stretch")
        df = pd.DataFrame(rows)
        st.dataframe(df[df["Metric"] == METRICS[metric][0]].drop(columns="Metric"),
                     hide_index=True, width="stretch")
        st.download_button("Download all metrics (CSV)", df.to_csv(index=False),
                           f"table{number}.csv", "text/csv")
        st.markdown(
            "**How to read this:** with the default settings the ERNIE Energy numbers are identical "
            "to the paper and ERNIE Entropy differs by at most 0.2 points. Qwen numbers differ by a "
            "few points; the archive holds only 9 of the 10 samples and the cluster files contain "
            "repeated rows (a possible cause, not proven). Single-cluster Entropy scores are all "
            "equal, so FPR@95 is 100 here (the paper reports 95).")
