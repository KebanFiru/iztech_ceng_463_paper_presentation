"""Plotly figures. Colour follows the method: energy = blue, entropy = orange."""
import numpy as np
import plotly.graph_objects as go

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#a0a0a0"
COLORS = {"energy_notebook": BLUE, "entropy": ORANGE, "energy_cluster_mean": AQUA,
          "entropy_lennorm": ORANGE, "meanlogprob_no_cluster": ORANGE,
          "cluster_size": GRAY, "count_entropy": GRAY,
          "energy_no_cluster": BLUE, "entropy_no_cluster": ORANGE}
DASH = {"energy_cluster_mean": "dash", "count_entropy": "dash", "entropy_lennorm": "dash",
        "meanlogprob_no_cluster": "dashdot",
        "energy_no_cluster": "dot", "entropy_no_cluster": "dot"}


def _layout(fig, title, x, y, height=360):
    fig.update_layout(title=title, height=height, template="plotly_white",
                      margin=dict(l=50, r=15, t=60, b=45), xaxis_title=x, yaxis_title=y,
                      legend=dict(orientation="h", y=-0.25), hovermode="closest")
    return fig


def paper_vs_ours(rows, metric_label, lower_better):
    """rows: [{group, series, value}] with series in a fixed order."""
    style = {"Makale · Entropy": (ORANGE, "/"), "Biz · Entropy": (ORANGE, ""),
             "Makale · Energy": (BLUE, "/"), "Biz · Energy": (BLUE, "")}
    fig = go.Figure()
    for name, (color, shape) in style.items():
        pts = [r for r in rows if r["series"] == name]
        fig.add_bar(name=name, x=[r["group"] for r in pts], y=[r["value"] for r in pts],
                    marker=dict(color=color, pattern=dict(shape=shape, fillmode="overlay",
                                                          fgcolor="white")),
                    text=[f"{r['value']:.1f}" for r in pts], textposition="outside")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, barcornerradius=4)
    title = f"{metric_label} (%) · {'düşük' if lower_better else 'yüksek'} daha iyi"
    _layout(fig, title, None, None, 420)
    fig.update_yaxes(range=[0, 108])
    return fig


def curve(series, kind):
    """series: [(method, label, curves)]; kind: 'roc' | 'pr'."""
    xk, yk = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
    fig = go.Figure()
    for method, label, c in series:
        step = max(1, len(c[xk]) // 800)
        idx = np.unique(np.r_[np.arange(0, len(c[xk]), step), len(c[xk]) - 1])
        fig.add_scatter(x=c[xk][idx], y=c[yk][idx], name=label, mode="lines",
                        line=dict(color=COLORS[method], width=2, dash=DASH.get(method, "solid")))
    if kind == "roc":
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Rastgele", mode="lines",
                        line=dict(color=GRAY, width=1, dash="dash"))
        return _layout(fig, "ROC eğrisi", "Yanlış pozitif oranı", "Doğru pozitif oranı", 440)
    return _layout(fig, "Precision–Recall eğrisi", "Recall", "Precision", 440)


def histogram(labels, scores, title, xlabel):
    fig = go.Figure()
    if len(scores):
        lo, hi = float(np.min(scores)), float(np.max(scores))
        bins = dict(start=lo, end=hi + 1e-9, size=(hi - lo) / 30 or 1)
        for value, name, color in ((1, "Doğru", BLUE), (0, "Yanlış", ORANGE)):
            fig.add_histogram(x=scores[labels == value], name=name, xbins=bins,
                              histnorm="probability density", marker_color=color, opacity=0.65)
    fig.update_layout(barmode="overlay")
    return _layout(fig, title, xlabel, "Yoğunluk")


def bars(x, y, title, xlabel, ylabel, text=None):
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=BLUE, text=text, textposition="outside"))
    fig.update_layout(barcornerradius=4)
    return _layout(fig, title, xlabel, ylabel)


def method_bars(names, values, methods, title):
    fig = go.Figure(go.Bar(
        y=names, x=values, orientation="h", marker_color=[COLORS[m] for m in methods],
        text=[f"{v:.1f}" for v in values], textposition="outside"))
    fig.update_layout(barcornerradius=4)
    _layout(fig, title, "AUROC (%)", None, 500)
    fig.update_xaxes(range=[0, 100])
    fig.update_yaxes(autorange="reversed")
    return fig


def token_lines(samples):
    """samples: [(label, tokens, logits)]"""
    fig = go.Figure()
    for (label, tokens, logits), color in zip(samples, [BLUE, ORANGE, AQUA]):
        fig.add_scatter(x=list(range(len(logits))), y=logits, name=label, mode="lines+markers",
                        text=tokens, line=dict(color=color, width=2),
                        hovertemplate="%{x}: %{text}<br>logit %{y:.2f}")
    return _layout(fig, "Token bazında logit", "Token sırası", "Logit")
