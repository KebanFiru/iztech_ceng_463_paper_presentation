"""Tab: single-question live demo."""
import numpy as np
import pandas as pd
import streamlit as st

import charts
from se import config
from se.ollama import OllamaClient
from se.scoring import cluster_probs


def render(ctx):
    st.write("Ollama generates the answers and llama.cpp computes logits from the same model file. "
             "Every answer is re-scored on the CPU, so this can take a few minutes. Do not use this "
             "tab while a run is going in the terminal (memory).")
    try:
        models = [m for m in OllamaClient().installed_models() if m.startswith("qwen")]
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
            from se.cluster import Verifier
            from se.logits import LogitScorer
            from se.pipeline import Pipeline, Sampler, SamplingSettings

            @st.cache_resource(max_entries=1, show_spinner=False)
            def scorer_for(name):
                return LogitScorer(name)

            @st.cache_resource
            def lock():
                import threading
                return threading.Lock()  # one llama.cpp context, one run at a time

            try:
                with st.status("Running…") as status, lock():
                    client = OllamaClient()
                    judge = config.JUDGE_MODEL if config.JUDGE_MODEL in models else model
                    pipeline = Pipeline(Sampler(client, model), scorer_for(model),
                                        Verifier(client, judge))
                    st.session_state["live_result"] = pipeline.run(
                        0, question, truth.strip(),
                        SamplingSettings(n=n, temperature=temperature), progress=status.write)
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
