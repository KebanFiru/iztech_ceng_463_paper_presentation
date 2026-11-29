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
DATASET_NAMES = {"csqa": "Chinese SimpleQA", "triviaqa": "TriviaQA (İngilizce)"}
METRICS = {"auroc": ("AUROC", False), "aupr": ("AUPR", False), "fpr95": ("FPR@95", True)}


@st.cache_data(show_spinner="Yazar verisi hazırlanıyor (ilk seferde birkaç dakika)…")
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

st.title("Semantic Energy: halüsinasyon tespiti")
st.caption("Ma ve ark., arXiv:2508.14496 · yazarların ara çıktılarıyla yeniden üretim ve yerel deneyler")

with st.sidebar:
    st.header("Veri kaynağı")
    # English datasets first, so the dashboard opens on readable questions
    english_first = sorted(paper.TABLE1, key=lambda k: k[1] != "triviaqa")
    sources = [("authors", k) for k in english_first] if have_authors else []
    sources += [("run", p) for p in run_files]
    source = None
    if sources:
        source = st.selectbox(
            "Eğri, ablasyon ve inceleme sekmeleri için", sources,
            format_func=lambda s: f"Yazar · {MODEL_NAMES[s[1][0]]} · {DATASET_NAMES[s[1][1]]}"
            if s[0] == "authors" else f"Yerel · {s[1].stem}")
    if source and source[0] == "run":
        st.warning("Yerel koşu: etiket ve kümeler yerel hakem modelinden gelir (README'deki uyum "
                   "tablosuna bakın). Sayılar makaleyle doğrudan karşılaştırılamaz.")
    st.header("Ön işleme (yazar verisi)")
    override = st.toggle("Varsayılanı değiştir", help="Varsayılan: ERNIE için notebook kesmesi; "
                         "Qwen için tam dizi. Küme eşleştirme: soru kimliği.")
    truncation = st.selectbox("Token kesme", authors.TRUNCATIONS, disabled=not override)
    align = st.selectbox("Küme eşleştirme", ("id", "position"), disabled=not override)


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
    st.info("Henüz veri yok. `docker compose run --rm app python -m se.cli download` çalıştırın "
            "veya yerel bir deney koşun.")


tab_tables, tab_curves, tab_ablation, tab_inspect, tab_live = st.tabs(
    ["Tablo 1 ve 2", "Eğriler ve dağılımlar", "Yöntem karşılaştırma", "Soru inceleyici", "Canlı deneme"])

with tab_tables:
    if not have_authors:
        no_data()
    else:
        c1, c2 = st.columns(2)
        number = c1.radio("Tablo", (1, 2), horizontal=True, format_func=lambda n:
                          "1 · tüm sorular" if n == 1 else "2 · yalnız tek kümeli sorular")
        metric = c2.radio("Metrik", list(METRICS), horizontal=True,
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
                    rows.append({"Model": MODEL_NAMES[model], "Veri": DATASET_NAMES[dataset],
                                 "Yöntem": label, "Metrik": METRICS[m][0], "Makale": target,
                                 "Biz": round(value, 1), "Fark": round(value - target, 1),
                                 "Soru": ours["n"]})
                    if m == metric:
                        bars += [{"group": group, "series": f"Makale · {label}", "value": target},
                                 {"group": group, "series": f"Biz · {label}", "value": value}]
        st.plotly_chart(charts.paper_vs_ours(bars, *METRICS[metric]), width="stretch")
        df = pd.DataFrame(rows)
        st.dataframe(df[df["Metrik"] == METRICS[metric][0]].drop(columns="Metrik"),
                     hide_index=True, width="stretch")
        st.download_button("Tüm metrikleri CSV indir", df.to_csv(index=False),
                           f"tablo{number}.csv", "text/csv")
        st.markdown(
            "**Nasıl okunmalı:** Varsayılan ayarla ERNIE Energy sayıları makaleyle aynıdır, ERNIE "
            "Entropy farkı en çok 0.2 puandır. Qwen sayıları birkaç puan farklıdır; arşivde "
            "10 örnekten yalnızca 9'u var ve küme dosyalarında tekrarlı satırlar bulunuyor "
            "(farkın kaynağı olabilir, kanıtlanmadı). Tek kümeli Entropy'de tüm skorlar eşit "
            "olduğu için FPR@95 burada 100 çıkar (makale 95 yazıyor).")

with tab_curves:
    if source is None:
        no_data()
    else:
        records, key, local = load_source(source)
        c1, c2 = st.columns(2)
        chosen = c1.multiselect("Yöntemler", list(METHODS), ["energy_notebook", "entropy"],
                                format_func=METHODS.get)
        single = c2.checkbox("Yalnız tek kümeli sorular (Tablo 2)")
        series, table, data = [], [], {}
        for method in chosen:
            labels, scores, _ids = arrays(key, method, single, not local, records)
            m = compute_metrics(labels, scores)
            table.append({"Yöntem": METHODS[method], "Soru": m["n"],
                          "Doğru oranı %": round(100 * m["positive_rate"], 1),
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
            st.warning("Eğri çizmek için hem doğru hem yanlış örnek gerekli; daha çok soru koşun.")
        for column, method in zip(st.columns(max(len(data), 1)), data):
            column.plotly_chart(charts.histogram(*data[method], METHODS[method], "Güven skoru"),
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
        left.plotly_chart(charts.bars(ks, [len(counts[k]) for k in ks], "Küme sayısı dağılımı",
                                      "Küme sayısı", "Soru sayısı"), width="stretch")
        right.plotly_chart(charts.bars(
            ks, [100 * np.mean(counts[k]) for k in ks], "En büyük kümenin doğruluğu",
            "Küme sayısı", "Doğru (%)"), width="stretch")

with tab_ablation:
    if source is None:
        no_data()
    else:
        records, key, local = load_source(source)
        st.write("Kümeleme etkisi (makale §4.3.2) ve skor birleştirme seçenekleri. "
                 "“Kümelemesiz” yöntemler her sorunun yalnızca ilk cevabını puanlar.")
        for single, title in ((False, "Tüm sorular"), (True, "Tek kümeli sorular")):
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
        needle = c1.text_input("Soru metninde ara")
        only = c2.selectbox("Filtre", ("Hepsi", "Tek küme", "Yöntemler farklı cevap seçiyor"))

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
            if only != "Hepsi":
                p = picks(r)
                if p is None or (only == "Tek küme" and len(p[0]) != 1):
                    continue
                if only.startswith("Yöntemler") and (
                        r["samples"][p[1]["energy_notebook"][1]]["correct"]
                        == r["samples"][p[1]["entropy"][1]]["correct"]):
                    continue
            found.append(r)
            if len(found) == 500:
                break
        if not found:
            st.warning("Eşleşen soru yok.")
        else:
            r = st.selectbox(f"Soru ({len(found)} sonuç, en çok 500)", found,
                             format_func=lambda r: f"{r['id']} · {r['question'][:110]}")
            st.markdown(f"**Doğru cevap:** {r['truth'] or '—'}")
            p = picks(r)
            if p:
                clusters, result = p
                for column, (method, (score, rep)) in zip(st.columns(2), result.items()):
                    ok = r["samples"][rep]["correct"]
                    column.metric(METHODS[method], f"{score:.3f}")
                    column.caption(f"Seçilen cevap #{rep} · "
                                   f"{'doğru ✅' if ok else 'yanlış ❌' if ok is False else 'etiketsiz'}")
                member = {i: k for k, c in enumerate(clusters, 1) for i in c}
                st.dataframe(pd.DataFrame([{
                    "#": i, "Küme": member.get(i), "Doğru": s["correct"],
                    "Ort. logit": round(s["mean_logit"], 3),
                    "Log-olasılık": round(s["logprob"], 3), "Token": s["n_tokens"],
                    "Cevap": s["text"]} for i, s in enumerate(r["samples"])]),
                    hide_index=True, width="stretch")
            picked = st.multiselect("Token logitleri (en çok 3 cevap)",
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
    st.write("Ollama cevapları üretir, llama.cpp aynı model dosyasından logitleri hesaplar. "
             "Her cevap CPU'da yeniden puanlandığı için birkaç dakika sürebilir. Terminalde bir "
             "koşu sürerken bu sekmeyi kullanmayın (bellek).")
    try:
        models = [m for m in ollama.installed_models() if m.startswith("qwen")]
    except Exception as e:  # shown to the user; the other tabs keep working
        models = []
        st.error(f"Ollama'ya ulaşılamadı: {e}")
    if not models:
        st.info("Model yok: `docker compose run --rm app python -m se.cli pull`")
    else:
        with st.form("live"):
            c1, c2, c3 = st.columns(3)
            model = c1.selectbox("Model", models, models.index(config.GEN_MODEL)
                                 if config.GEN_MODEL in models else 0)
            n = c2.slider("Örnek sayısı", 2, 10, 5)
            temperature = c3.slider("Sıcaklık", 0.1, 1.5, 0.6, 0.1)
            question = st.text_input("Soru", "Who was the man behind The Chipmunks?")
            truth = st.text_input("Doğru cevap (isteğe bağlı)", "David Seville")
            go = st.form_submit_button("Çalıştır")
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
                with st.status("Çalışıyor…") as status, lock():
                    status.write("1/3 Cevaplar üretiliyor (Ollama)")
                    prompt, raw = sample(question, model, n, temperature=temperature)
                    status.write("2/3 Logitler hesaplanıyor (llama.cpp)")
                    scored = score_samples(scorer_for(model), prompt, raw, temperature)
                    status.write("3/3 Anlamsal kümeleme ve etiketleme")
                    st.session_state["live_result"] = finish(0, question, truth.strip(), scored,
                                                      config.JUDGE_MODEL if config.JUDGE_MODEL in models
                                                      else model)
                    status.update(label="Tamamlandı", state="complete")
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
                rows.append({"Küme": k, "Cevap sayısı": len(c),
                             "Küme enerjisi (düşük = güvenilir)": round(energy, 2),
                             "Olasılık payı": round(share, 3),
                             "Örnek cevap": result["samples"][c[0]]["text"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if len(result["clusters"]) == 1:
                st.info("Tek küme: Semantic Entropy 0 olur ve ayırt edemez; enerji yine bir değer verir.")
            st.dataframe(pd.DataFrame([{
                "#": i, "Doğru": s["correct"], "Ort. logit": round(s["mean_logit"], 3),
                "Ollama ile logprob farkı": s["check_mae"], "Cevap": s["text"]}
                for i, s in enumerate(result["samples"])]), hide_index=True, width="stretch")
            st.plotly_chart(charts.token_lines(
                [(f"#{i}", s["tokens"], s["logits"]) for i, s in enumerate(result["samples"][:3])]),
                width="stretch")
