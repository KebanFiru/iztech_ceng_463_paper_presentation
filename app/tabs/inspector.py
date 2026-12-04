"""Tab: question and token inspector."""
import pandas as pd
import streamlit as st

import charts
from se import authors
from se.scoring import METHODS, score_question, valid_clusters
from sources import no_data


def render(ctx):
    source = ctx.source
    load_source = ctx.load_source
    if source is None:
        no_data()
    else:
        records, key, local = load_source(source)
        c1, c2 = st.columns([2, 1])
        needle = c1.text_input("Search question text")
        only = c2.selectbox("Filter", ("All", "Single cluster", "Methods pick different answers"))

        def picks(r):
            cl = valid_clusters(r["clusters"], len(r["samples"]))
            if not cl:
                return None
            ml = [s["mean_logit"] for s in r["samples"]]
            lp = [s["logprob"] for s in r["samples"]]
            return cl, {m: score_question(m, ml, lp, cl, not local)
                        for m in ("energy_notebook", "entropy")}

        found = []
        for r in records:
            if needle.lower() not in r["question"].lower():
                continue
            if only != "All":
                p = picks(r)
                if p is None or (only == "Single cluster" and len(p[0]) != 1):
                    continue
                if only.startswith("Methods") and (
                        r["samples"][p[1]["energy_notebook"][1]]["correct"]
                        == r["samples"][p[1]["entropy"][1]]["correct"]):
                    continue
            found.append(r)
            if len(found) == 500:
                break
        if not found:
            st.warning("No matching question.")
        else:
            r = st.selectbox(f"Question ({len(found)} results, max 500)", found,
                             format_func=lambda r: f"{r['id']} · {r['question'][:110]}")
            st.markdown(f"**Correct answer:** {r['truth'] or '—'}")
            p = picks(r)
            if p:
                clusters, result = p
                for column, (method, (score, rep)) in zip(st.columns(2), result.items()):
                    ok = r["samples"][rep]["correct"]
                    column.metric(METHODS[method], f"{score:.3f}")
                    column.caption(f"Chosen answer #{rep} · "
                                   f"{'correct ✅' if ok else 'wrong ❌' if ok is False else 'unlabelled'}")
                member = {i: k for k, c in enumerate(clusters, 1) for i in c}
                st.dataframe(pd.DataFrame([{
                    "#": i, "Cluster": member.get(i), "Correct": s["correct"],
                    "Mean logit": round(s["mean_logit"], 3),
                    "Log-prob": round(s["logprob"], 3), "Token": s["n_tokens"],
                    "Answer": s["text"]} for i, s in enumerate(r["samples"])]),
                    hide_index=True, width="stretch")
            picked = st.multiselect("Token logits (up to 3 answers)",
                                    list(range(len(r["samples"]))), [0], max_selections=3)
            lines = []
            for i in picked:
                s = r["samples"][i]
                if local:
                    lines.append((f"#{i}", s["tokens"], s["logits"]))
                else:
                    raw = authors.token_detail(*source[1], r["id"], s["file"])
                    n = s["n_tokens"]
                    lines.append((f"#{i}", [f"id {t}" for t in raw["token_ids"][:n]],
                                  raw["logits"][:n]))
            if lines:
                st.plotly_chart(charts.token_lines(lines), width="stretch")
