#!/usr/bin/env python3
"""Figures 1 and 2 of the research letter. Numbers come from brief_stats.py, so the
text and the figures share one source.

Severity uses a diverging ordinal ramp: two blue steps for accept and minor
revision, two red steps for major revision and reject.

Usage:  python3 figures/make_letter_figures.py
Writes figures/letter_fig{1,2}.{png,pdf}.
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42,
})
INK, MUTED, RULE = "#16140d", "#6b6a62", "#dbd7c9"
SEV_COLORS = ["#1c5cab", "#86b6ef", "#ec8a7a", "#a8231f"]
SEV_TEXT = ["white", INK, INK, "white"]
SEV_LABELS = ["Accept", "Minor revision", "Major revision", "Reject"]

LLMS = ["openai/gpt-5.6-sol", "deepseek/deepseek-v4-flash-0731", "z-ai/glm-5.3-flash", "google/gemini-3.7-flash"]
DMS = ["openai/gpt-6-luna-decisions", "typesafe/jev-1.14", "perplexity/pplx-decider-v1.2"]
LABEL = {
    "openai/gpt-5.6-sol": "GPT-5.6 Sol", "deepseek/deepseek-v4-flash-0731": "DeepSeek v4 Flash",
    "z-ai/glm-5.3-flash": "GLM-5.3 Flash", "google/gemini-3.7-flash": "Gemini 3.7 Flash",
    "openai/gpt-6-luna-decisions": "GPT-6 Luna Decisions", "typesafe/jev-1.14": "Jev 1.14",
    "perplexity/pplx-decider-v1.2": "Perplexity Decider v1.2",
}
GAP = 1.1
ROWS = [(m, i) for i, m in enumerate(LLMS)] + [(m, len(LLMS) + GAP + i) for i, m in enumerate(DMS)]


def load_stats():
    old = sys.argv
    sys.argv = [str(HERE / "brief_stats.py")]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ns = runpy.run_path(str(HERE / "brief_stats.py"))
    finally:
        sys.argv = old
    return ns["OUT"]


def panel(ax, letter, x=-0.02, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, ha="right", va="bottom")


def clean(ax, left=False):
    for s in ("top", "right") + (("left",) if not left else ()):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelcolor=INK)


def fig1(S):
    fig = plt.figure(figsize=(7.1, 2.55))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.55, 1, 1, 1], wspace=0.12, left=0.155, right=0.99, top=0.80, bottom=0.17)
    ys = [y for _, y in ROWS]

    # a: decision distributions on the 200 published articles
    ax = fig.add_subplot(gs[0])
    for m, y in ROWS:
        counts = S["dist"][m]
        n = sum(counts)
        left = 0.0
        for k, c in enumerate(counts):
            w = 100 * c / n
            if c:
                ax.barh(y, w, left=left, height=0.62, color=SEV_COLORS[k], edgecolor="white", linewidth=0.8)
                if w >= 9:
                    ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=6, color=SEV_TEXT[k])
            left += w
    ax.set_yticks(ys, [LABEL[m] for m, _ in ROWS])
    ax.set_ylim(max(ys) + 0.6, -1.1)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    ax.set_xlabel("Recommendations on 200 published articles (%)", color=INK)
    clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SEV_COLORS]
    fig.legend(handles, SEV_LABELS, loc="upper left", bbox_to_anchor=(0.155, 0.995), ncol=4, frameon=False,
               handlelength=0.9, handleheight=0.9, columnspacing=1.0, handletextpad=0.4, fontsize=6.5)
    panel(ax, "A", x=-0.5, y=1.03)
    for label, rows in (("LLM reviewers", LLMS), ("Decision models", DMS)):
        y0 = dict(ROWS)[rows[0]]
        ax.text(-0.025, y0 - 0.78, label, transform=ax.get_yaxis_transform(), fontsize=6.5, color=MUTED,
                ha="right", va="center", fontweight="bold")

    # b: paired change in mean severity under three manipulations
    titles = [("planted flaw", "Planted flaw", "n = 200"), ("real revision", "Preprint vs published", "n = 26"),
              ("revision framing", "Framed as a revision", "n = 200")]
    for j, (key, title, n) in enumerate(titles):
        ax = fig.add_subplot(gs[j + 1])
        ax.axvline(0, color=MUTED, linewidth=0.6, zorder=0)
        for m, y in ROWS:
            s = S["shift"][f"{key}|{m}"]
            sig = min(1.0, 21 * s["p"]) < 0.05  # Bonferroni across 7 models x 3 manipulations
            ax.plot([s["lo"], s["hi"]], [y, y], color=INK, linewidth=0.9, solid_capstyle="butt", zorder=2)
            ax.plot(s["mean"], y, "o", markersize=4.2, markeredgewidth=0.9, markeredgecolor=INK,
                    markerfacecolor=INK if sig else "white", zorder=3)
        ax.set_ylim(max(ys) + 0.6, -1.1)
        ax.set_yticks([])
        ax.set_xlim(-0.85, 0.95)
        ax.set_xticks([-0.5, 0, 0.5])
        ax.set_title(f"{title}\n", fontsize=7, color=INK, pad=2)
        ax.text(0.5, 1.0, n, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=MUTED)
        clean(ax)
        if j == 0:
            panel(ax, "B", x=-0.04, y=1.03)
        if j == 1:
            ax.set_xlabel("Change in mean recommendation (categories)\n← milder        harsher →", color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"letter_fig1.{ext}")
    plt.close(fig)


def fig2(S):
    H = S["human"]["x-ai/grok-4.6"]["all"]
    rows = H["rows"]
    order = [("other_human", "Another human reviewer")] + [(m, LABEL[m]) for m in LLMS]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.1), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.55},
                                 )
    fig.subplots_adjust(left=0.17, right=0.98, top=0.9, bottom=0.2)
    rng = np.random.default_rng(1)
    for i, (k, _) in enumerate(order):
        v = 100 * np.array([r[k] for r in rows])
        jitter = rng.uniform(-0.18, 0.18, len(v))
        ax.plot(v, i + jitter, "o", markersize=2.6, markerfacecolor="#b9b6aa", markeredgewidth=0, zorder=2)
        mu = v.mean()
        lo, hi = stats.t.interval(0.95, len(v) - 1, loc=mu, scale=stats.sem(v))
        ax.plot([lo, hi], [i, i], color=INK, linewidth=1.1, zorder=3)
        ax.plot([mu, mu], [i - 0.3, i + 0.3], color=INK, linewidth=1.6, zorder=3)
        ax.text(104, i, f"{mu:.0f}%", va="center", ha="left", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(order)), [l for _, l in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel(f"Share of a human reviewer's points also raised (n = {len(rows)} reviewers)", color=INK)
    clean(ax)
    panel(ax, "A", x=-0.36, y=1.02)

    per = H["per_review"]
    border = [("human", "Human reviewer")] + [(m, LABEL[m]) for m in LLMS]
    vals = [per[k] for k, _ in border]
    bx.barh(range(len(border)), vals, height=0.55, color=["#6b6a62"] + ["#b9b6aa"] * len(LLMS))
    for i, v in enumerate(vals):
        bx.text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=6.5, color=INK)
    bx.set_yticks(range(len(border)), [l for _, l in border])
    bx.set_ylim(len(border) - 0.5, -0.5)
    bx.set_xlim(0, 21)
    bx.set_xlabel("Distinct points per review (mean)", color=INK)
    clean(bx)
    panel(bx, "B", x=-0.62, y=1.02)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"letter_fig2.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    S = load_stats()
    fig1(S)
    fig2(S)
    print("wrote", OUT / "letter_fig1.png", OUT / "letter_fig2.png")
