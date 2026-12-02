"""Streamlit demo for "Semantic Energy" (arXiv:2508.14496)."""
import numpy as np
import pandas as pd
import streamlit as st

import charts
from se import authors, config, ollama, paper
from se.metrics import compute_metrics, curves
from se.records import read_records
from se.scoring import (METHODS, cluster_probs, evaluate_arrays, score_question,
                        valid_clusters)

st.set_page_config(page_title="Semantic Energy demo", layout="wide")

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


def preprocessing(model):
    return (truncation, align) if override else authors.DEFAULTS[model]


def load_source(src):
    """-> (records, cache key, is_local)"""
    kind, value = src
    if kind == "authors":
        pre = preprocessing(value[0])
        return cached_authors(*value, *pre), f"{value}{pre}", False
    mtime = value.stat().st_mtime
    return cached_run(str(value), mtime), f"{value}{mtime}", True


def no_data():
    st.info("No data yet. Run `docker compose run --rm app python -m se.cli download` "
            "or run a local experiment.")


tab_tables, tab_curves, tab_ablation, tab_inspect, tab_live = st.tabs(
    ["Tables 1 and 2", "Curves and distributions", "Method comparison", "Question inspector", "Live demo"])

with tab_tables:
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

with tab_curves:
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

with tab_ablation:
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

with tab_inspect:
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

with tab_live:
    st.write("Ollama generates the answers and llama.cpp computes logits from the same model file. "
             "Every answer is re-scored on the CPU, so this can take a few minutes. Do not use this "
             "tab while a run is going in the terminal (memory).")
    try:
        models = [m for m in ollama.installed_models() if m.startswith("qwen")]
    except Exception as e:  # shown to the user; the other tabs keep working
        models = []
        st.error(f"Cannot reach Ollama: {e}")
    if not models:
        st.info("No model: `docker compose run --rm app python -m se.cli pull`")
    else:
        with st.form("live"):
            c1, c2, c3 = st.columns(3)
            model = c1.selectbox("Model", models, models.index(config.GEN_MODEL)
                                 if config.GEN_MODEL in models else 0)
            n = c2.slider("Samples", 2, 10, 5)
            temperature = c3.slider("Temperature", 0.1, 1.5, 0.6, 0.1)
            question = st.text_input("Question", "Who was the man behind The Chipmunks?")
            truth = st.text_input("Correct answer (optional)", "David Seville")
            go = st.form_submit_button("Run")
        if go and question.strip():
            from se.logits import LogitScorer
            from se.pipeline import finish, sample, score_samples

            @st.cache_resource(max_entries=1, show_spinner=False)
            def scorer_for(name):
                return LogitScorer(name)

            @st.cache_resource
            def lock():
                import threading
                return threading.Lock()  # one llama.cpp context, one run at a time

            try:
                with st.status("Running…") as status, lock():
                    status.write("1/3 Generating answers (Ollama)")
                    prompt, raw = sample(question, model, n, temperature=temperature)
                    status.write("2/3 Computing logits (llama.cpp)")
                    scored = score_samples(scorer_for(model), prompt, raw, temperature)
                    status.write("3/3 Semantic clustering and labelling")
                    st.session_state["live_result"] = finish(0, question, truth.strip(), scored,
                                                      config.JUDGE_MODEL if config.JUDGE_MODEL in models
                                                      else model)
                    status.update(label="Done", state="complete")
            except Exception as e:
                st.error(str(e))
        result = st.session_state.get("live_result")
        if result:
            st.subheader(result["question"])
            rows = []
            shares = cluster_probs([s["logprob"] for s in result["samples"]], result["clusters"],
                                   underflow=False)
            for k, c in enumerate(result["clusters"], 1):
                energy = -sum(result["samples"][i]["mean_logit"] for i in c)
                share = shares[k - 1]
                rows.append({"Cluster": k, "Answers": len(c),
                             "Cluster energy (lower = more reliable)": round(energy, 2),
                             "Probability share": round(share, 3),
                             "Example answer": result["samples"][c[0]]["text"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if len(result["clusters"]) == 1:
                st.info("Single cluster: Semantic Entropy is 0 and cannot discriminate; energy still gives a value.")
            st.dataframe(pd.DataFrame([{
                "#": i, "Correct": s["correct"], "Mean logit": round(s["mean_logit"], 3),
                "Log-prob gap vs Ollama": s["check_mae"], "Answer": s["text"]}
                for i, s in enumerate(result["samples"])]), hide_index=True, width="stretch")
            st.plotly_chart(charts.token_lines(
                [(f"#{i}", s["tokens"], s["logits"]) for i, s in enumerate(result["samples"][:3])]),
                width="stretch")
