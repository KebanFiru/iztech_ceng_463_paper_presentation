"""Matplotlib helpers shared by the experiments."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#a0a0a0"]


def grouped_bars(frame, group, series, value, title, ylabel, ylim=None):
    pivot = frame.pivot_table(index=group, columns=series, values=value, sort=False)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(pivot.index))
    width = 0.8 / len(pivot.columns)
    for i, column in enumerate(pivot.columns):
        bars = ax.bar(x - 0.4 + (i + 0.5) * width, pivot[column], width * 0.92,
                      color=COLORS[i % len(COLORS)], label=column)
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(x, pivot.index)
    ax.set(title=title, ylabel=ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def intervals(frame, label, mid, low, high, title, xlabel):
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(frame) + 1.4))
    y = np.arange(len(frame))
    ax.errorbar(frame[mid], y, xerr=[frame[mid] - frame[low], frame[high] - frame[mid]],
                fmt="o", color=COLORS[0], capsize=3)
    ax.axvline(0, color=COLORS[5], linestyle="--", linewidth=1)
    ax.set_yticks(y, frame[label], fontsize=8)
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel)
    fig.tight_layout()
    return fig


def lines(frame, x, y, series, panel, title, xlabel, ylabel):
    panels = list(frame[panel].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), panels):
        for i, (key, part) in enumerate(frame[frame[panel] == name].groupby(series, sort=False)):
            ax.plot(range(len(part)), part[y], marker="o", color=COLORS[i], label=key)
            ax.set_xticks(range(len(part)), [f"{v:g}" for v in part[x]], rotation=60, fontsize=7)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(xlabel)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig
