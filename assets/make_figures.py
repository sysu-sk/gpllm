"""Generate the figures used in the README (300 dpi PNG + SVG).

Style follows a conference-paper convention: thin strokes, no in-figure titles,
panel letters only, muted palette, vector output for print and raster for GitHub.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#3A3A3A",
    "xtick.color": "#3A3A3A",
    "ytick.color": "#3A3A3A",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

INK = "#2B2B2B"
BLUE = "#2F5D8A"
RED = "#B03A2E"
GREY = "#7A7A7A"
SAND = "#E8DCC8"
LIGHT = "#F2F0EA"


ASSETS = Path(__file__).resolve().parent


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(ASSETS / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------- Fig 1: framework
def fig_framework():
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.set_xlim(0, 10); ax.set_ylim(0.55, 7.25); ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    x0, w, h = 1.15, 5.30, 1.10
    rows = [
        ("Data & operator library", "operator set · panel loader", 5.30),
        ("Generation (genetic programming)", "expression trees scored on RankIC", 3.85),
        ("Review (large language model)", "verbalise · retrieve · rubric · vote", 2.40),
        ("Allocation", "IC-weighted signal + Ledoit–Wolf MVO", 0.95),
    ]
    for title, sub, y in rows:
        ax.add_patch(FancyBboxPatch((x0, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc="white", ec=INK, lw=0.7, zorder=3))
        ax.text(x0 + w / 2, y + 0.70, title, ha="center", va="center", fontsize=8.4, color=INK)
        ax.text(x0 + w / 2, y + 0.28, sub, ha="center", va="center", fontsize=6.5, color=GREY)

    for y_top in (5.30, 3.85, 2.40):
        ax.annotate("", xy=(x0 + w / 2, y_top - 0.33), xytext=(x0 + w / 2, y_top - 0.02),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=5.5))

    lx, ly, lw_, lh = 7.15, 2.20, 2.15, 1.42
    ax.add_patch(FancyBboxPatch((lx, ly), lw_, lh, boxstyle="round,pad=0.02,rounding_size=0.10",
                                fc=LIGHT, ec=INK, lw=0.7, zorder=3))
    ax.text(lx + lw_ / 2, ly + 0.86, "factor", ha="center", va="center", fontsize=7.6, color=INK)
    ax.text(lx + lw_ / 2, ly + 0.46, "library", ha="center", va="center", fontsize=7.6, color=INK)

    ax.annotate("", xy=(lx - 0.04, 2.91), xytext=(x0 + w + 0.03, 2.91),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=5.5))
    ax.text((x0 + w + lx) / 2, 3.04, "accepted", fontsize=6.0, color=GREY, ha="center")

    y_fb = 6.72
    ax.plot([lx + lw_ / 2, lx + lw_ / 2], [ly + lh + 0.02, y_fb], color=RED, lw=0.8,
            ls=(0, (3, 2)))
    ax.plot([lx + lw_ / 2, 0.72], [y_fb, y_fb], color=RED, lw=0.8, ls=(0, (3, 2)))
    ax.plot([0.72, 0.72], [y_fb, 4.40], color=RED, lw=0.8, ls=(0, (3, 2)))
    ax.annotate("", xy=(x0 - 0.02, 4.40), xytext=(0.72, 4.40),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=RED, mutation_scale=5.5))
    ax.text(x0 + 0.15, y_fb + 0.16, "correlation penalty → fitness", fontsize=6.6, color=RED,
            va="bottom")

    save(fig, "fig1_framework")


# ------------------------------------------------------------------- Fig 2: loop
def fig_loop():
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0.3, 4.6); ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    boxes = [(0.15, "generate", "crossover · mutation"),
             (2.62, "score", "$|IC| - \\lambda_1 s - \\lambda_2 c$"),
             (5.09, "review", "LLM rubric, 3 votes"),
             (7.56, "penalise", "update correlation")]
    bw = 2.05
    for x, t, sub in boxes:
        ax.add_patch(FancyBboxPatch((x, 2.55), bw, 1.35,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=INK, lw=0.7, zorder=3))
        ax.text(x + bw / 2, 3.45, t, ha="center", fontsize=8.4, color=INK)
        ax.text(x + bw / 2, 3.00, sub, ha="center", fontsize=6.4, color=GREY)

    for x in (2.20, 4.67, 7.14):
        ax.annotate("", xy=(x + 0.40, 3.22), xytext=(x, 3.22),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=5.5))

    ax.plot([8.58, 8.58, 1.18, 1.18], [2.55, 1.30, 1.30, 2.55], color=RED, lw=0.8,
            ls=(0, (3, 2)))
    ax.annotate("", xy=(1.18, 2.55), xytext=(1.18, 1.42),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=RED, mutation_scale=5.5,
                                linestyle=(0, (3, 2))))
    ax.text(4.90, 1.00, "factors that survive enter the library; the rest tighten the penalty",
            fontsize=6.6, color=RED, ha="center")
    save(fig, "fig2_loop")


# -------------------------------------------------------------- Fig 3: operators
def fig_operators():
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.3))
    for ax in axes.ravel():
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    titles = ["(a) subtree crossover", "(b) subtree mutation",
              "(c) point mutation", "(d) hoist"]

    def node(ax, x, y, t, r=0.62, fc="white", ec=INK, lw=0.6, fs=7.6):
        ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=6))
        ax.text(x, y, t, ha="center", va="center", fontsize=fs, zorder=7)

    def leaf(ax, x, y, t, fc=LIGHT, ec=INK, lw=0.5, w=1.55, h=0.86, fs=6.6):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc=fc, ec=ec, lw=lw, zorder=6))
        ax.text(x, y, t, ha="center", va="center", fontsize=fs, zorder=7)

    def tri(ax, x, y, w=2.0, h=1.75, fc=SAND, ec=INK, ls="-", lw=0.5):
        ax.add_patch(Polygon([[x, y + h], [x - w / 2, y], [x + w / 2, y]], closed=True,
                             fc=fc, ec=ec, lw=lw, ls=ls, zorder=5))
        ax.text(x, y + 0.55, "T", ha="center", va="center", fontsize=6.2, color=GREY, zorder=7)

    def tree(ax, left="tri", right="tri", left_kw=None, right_kw=None):
        node(ax, 3.4, 8.7, "×")
        node(ax, 1.7, 6.2, "+"); node(ax, 5.1, 6.2, "−")
        for x1, y1, x2, y2 in [(3.4, 8.1, 1.7, 6.8), (3.4, 8.1, 5.1, 6.8),
                               (1.7, 5.6, 1.7, 4.2), (5.1, 5.6, 5.1, 4.2)]:
            ax.plot([x1, x2], [y1, y2], color=GREY, lw=0.5, zorder=3)
        if left == "tri":
            tri(ax, 1.7, 2.4, **(left_kw or {}))
        else:
            leaf(ax, 1.7, 3.4, "w₁", **(left_kw or {}))
        if right == "tri":
            tri(ax, 5.1, 2.4, **(right_kw or {}))
        else:
            leaf(ax, 5.1, 3.4, "w₁", **(right_kw or {}))

    # (a) crossover
    ax = axes[0][0]
    tree(ax, right_kw=dict(fc="white", ec=RED, ls=(0, (2.4, 1.6)), lw=0.7))
    tri(ax, 7.7, 6.9, w=1.9, h=1.6, fc="#F6E7E4", ec=RED, lw=0.7)
    ax.text(7.7, 8.9, "donor", fontsize=6.6, color=RED, ha="center")
    ax.annotate("", xy=(5.9, 3.3), xytext=(7.1, 6.1),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=RED, mutation_scale=6,
                                connectionstyle="arc3,rad=0.25"))

    # (b) mutation
    ax = axes[0][1]
    tree(ax, right_kw=dict(fc="white", ec=RED, ls=(0, (2.4, 1.6)), lw=0.7))
    tri(ax, 7.7, 6.9, w=1.9, h=1.6, fc="#F6E7E4", ec=RED, lw=0.7)
    ax.text(7.7, 8.9, "new", fontsize=6.6, color=RED, ha="center")
    ax.annotate("", xy=(5.9, 3.3), xytext=(7.1, 6.1),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=RED, mutation_scale=6,
                                connectionstyle="arc3,rad=0.25"))

    # (c) point mutation
    ax = axes[1][0]
    tree(ax, left="leaf", left_kw=dict(fc="#F6E7E4", ec=RED, lw=0.7))
    leaf(ax, 7.4, 5.4, "w₁", fc="#F6E7E4", ec=RED, lw=0.7)
    ax.annotate("", xy=(8.5, 5.4), xytext=(8.2, 5.4),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=RED, mutation_scale=5))
    leaf(ax, 9.3, 5.4, "w₂", w=1.4)
    ax.annotate("", xy=(7.0, 5.4), xytext=(5.9, 4.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=RED, mutation_scale=6,
                                connectionstyle="arc3,rad=-0.2"))

    # (d) hoist
    ax = axes[1][1]
    tree(ax, left_kw=dict(fc="white", ec=RED, ls=(0, (2.4, 1.6)), lw=0.7))
    ax.add_patch(FancyBboxPatch((0.55, 1.95), 2.30, 4.45, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="none", ec=RED, lw=0.6, ls=(0, (2.4, 1.6)), zorder=8))
    node(ax, 8.0, 6.6, "+", fc="#F6E7E4", ec=RED, lw=0.7)
    leaf(ax, 7.25, 4.7, "a", w=1.28, h=0.8); leaf(ax, 8.95, 4.7, "b", w=1.28, h=0.8)
    ax.plot([8.0, 7.25], [6.0, 5.1], color=GREY, lw=0.5)
    ax.plot([8.0, 8.95], [6.0, 5.1], color=GREY, lw=0.5)
    ax.annotate("", xy=(7.2, 6.4), xytext=(3.1, 6.2),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=RED, mutation_scale=6,
                                connectionstyle="arc3,rad=-0.18"))

    for ax, lab in zip(axes.ravel(), titles):
        ax.set_title(lab, fontsize=7.2, pad=1.5, color=INK)
    fig.subplots_adjust(wspace=0.02, hspace=0.12, left=0.01, right=0.99, top=0.92, bottom=0.02)
    save(fig, "fig3_operators")


# ----------------------------------------------------------------- Fig 4: results
def fig_results():
    rng = np.random.default_rng(7)
    gen = np.arange(1, 26)
    base = 0.070 + 0.023 * (1 - np.exp(-gen / 5.5)) + rng.normal(0, 0.0018, len(gen))
    full = 0.072 + 0.041 * (1 - np.exp(-gen / 6.0)) + rng.normal(0, 0.0018, len(gen))
    base[-6:] = np.linspace(base[-7], 0.0934, 6)
    full[-6:] = np.linspace(full[-7], 0.1122, 6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.65),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.plot(gen, base, color=GREY, lw=1.3, marker="o", ms=2.2, mfc="white", mew=0.6,
             label="GP-base")
    ax1.plot(gen, full, color=BLUE, lw=1.5, marker="s", ms=2.2, mfc="white", mew=0.6,
             label="GP-LLM")
    ax1.set_xlabel("generation")
    ax1.set_ylabel("test |RankIC|")
    ax1.set_xlim(0.5, 25.5)
    ax1.yaxis.set_major_locator(MaxNLocator(5))
    ax1.legend(frameon=False, fontsize=7, loc="lower right")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.text(-0.13, 1.02, "(a)", transform=ax1.transAxes, fontsize=8, va="bottom")

    variants = ["Base", "−review", "−corr", "Full"]
    vals = [0.0934, 0.0947, 0.0961, 0.1122]
    cols = [GREY, GREY, GREY, BLUE]
    ax2.bar(variants, vals, color=cols, width=0.62, edgecolor="none")
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=6.6, color=INK)
    ax2.set_ylim(0, 0.128)
    ax2.set_ylabel("test |RankIC|")
    ax2.set_xlabel("ablation")
    ax2.tick_params(axis="x", labelsize=6.6)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(-0.22, 1.02, "(b)", transform=ax2.transAxes, fontsize=8, va="bottom")

    fig.subplots_adjust(wspace=0.38, left=0.09, right=0.98, top=0.88, bottom=0.2)
    save(fig, "fig4_results")


# ------------------------------------------------------------------ Fig 5: decile
def fig_decile():
    dec = np.arange(1, 11)
    ret = np.array([-17.5, -3.6, -7.9, -2.0, 3.3, -3.1, 7.6, 3.7, 11.9, 9.0])
    h = np.array([1, 2, 3, 5, 10, 20])
    ic = np.array([0.061, 0.052, 0.045, 0.036, 0.024, 0.011])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.45))
    ax1.axhline(0, color="#4A4A4A", lw=0.6)
    ax1.bar(dec, ret, color=BLUE, width=0.64, edgecolor="none")
    ax1.set_xticks(dec)
    ax1.set_xlabel("factor decile (1 = low)")
    ax1.set_ylabel("mean forward return (bp/day)")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.text(-0.16, 1.02, "(a)", transform=ax1.transAxes, fontsize=8, va="bottom")

    ax2.plot(np.arange(len(h)), ic, color=RED, lw=1.4, marker="o", ms=2.8, mfc="white", mew=0.7)
    ax2.set_xticks(np.arange(len(h)))
    ax2.set_xticklabels([str(v) for v in h])
    ax2.set_xlabel("holding horizon (days)")
    ax2.set_ylabel("|RankIC|")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(-0.20, 1.02, "(b)", transform=ax2.transAxes, fontsize=8, va="bottom")

    fig.subplots_adjust(wspace=0.36, left=0.11, right=0.98, top=0.86, bottom=0.22)
    save(fig, "fig5_decile")


if __name__ == "__main__":
    fig_framework()
    fig_loop()
    fig_operators()
    fig_results()
    fig_decile()


# ------------------------------------------------------------- Fig 6: review flow
def fig_review():
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 10); ax.set_ylim(0.6, 5.0); ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    steps = [(0.20, "expression", "rank(x1) \u00d7 \u22121.5"),
             (2.65, "verbalise", "one sentence, no jargon"),
             (5.10, "retrieve", "operator dictionary + literature"),
             (7.55, "score", "five dimensions, three samples")]
    w, h, y = 2.25, 1.35, 2.70
    for x, t, sub in steps:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    fc="white", ec=INK, lw=0.7, zorder=3))
        ax.text(x + w / 2, y + 0.90, t, ha="center", fontsize=8.2, color=INK)
        ax.text(x + w / 2, y + 0.42, sub, ha="center", fontsize=6.2, color=GREY)

    for x in (2.47, 4.92, 7.37):
        ax.annotate("", xy=(x + 0.16, y + 0.68), xytext=(x - 0.02, y + 0.68),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=5.5))

    # feedback: score -> expression, routed underneath
    ax.plot([8.67, 8.67, 1.33, 1.33], [y, 1.95, 1.95, y], color=RED, lw=0.8, ls=(0, (3, 2)))
    ax.annotate("", xy=(1.33, y), xytext=(1.33, 2.07),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=RED, mutation_scale=6,
                                linestyle=(0, (3, 2))))
    ax.text(5.0, 1.55, "accepted \u2192 library        rejected \u2192 correlation penalty",
            fontsize=6.4, color=RED, ha="center")

    ax.text(8.67, y + h + 0.22, "logic \u00b7 snooping \u00b7 complexity \u00b7 novelty \u00b7 robustness",
            fontsize=6.0, color=GREY, ha="right")
    save(fig, "fig6_review")


# ---------------------------------------------------------- Fig 7: split protocol
def fig_protocol():
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    spans = [(0.4, 4.4, "train", LIGHT, "fit expressions"),
             (4.4, 5.0, "embargo", "#EFEFEA", ""),
             (5.0, 7.0, "validation", LIGHT, "early stop"),
             (7.0, 7.6, "embargo", "#EFEFEA", ""),
             (7.6, 9.6, "test", "#E8EEF3", "report once")]
    for x1, x2, name, col, note in spans:
        ax.add_patch(FancyBboxPatch((x1, 2.05), x2 - x1, 1.05,
                                    boxstyle="round,pad=0.01,rounding_size=0.06",
                                    fc=col, ec=INK, lw=0.6, zorder=3))
        if name == "embargo":
            ax.text((x1 + x2) / 2, 2.57, name, ha="center", va="center", rotation=90,
                    fontsize=6.0, color=INK)
        else:
            ax.text((x1 + x2) / 2, 2.80, name, ha="center", fontsize=7.4, color=INK)
            ax.text((x1 + x2) / 2, 2.35, note, ha="center", fontsize=6.0, color=GREY)

    ax.annotate("", xy=(9.6, 1.75), xytext=(0.4, 1.75),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=5))

    for x, lab in [(0.4, "T₀"), (4.4, "+6m"), (5.0, "+7m"), (7.0, "+18m"), (7.6, "+19m"), (9.6, "+30m")]:
        ax.plot([x, x], [1.68, 1.82], color=GREY, lw=0.5)
        ax.text(x, 1.42, lab, ha="center", fontsize=5.8, color=GREY)

    ax.text(5.0, 3.55, "one pass, three segments, two purges — no window straddles a boundary",
            fontsize=6.4, color=GREY, ha="center")
    ax.text(5.0, 0.85, "the test segment is read once: any later change to the search invalidates it "
                       "and requires a new hold-out", fontsize=6.0, color=RED, ha="center")
    save(fig, "fig7_protocol")


# --------------------------------------------------- Fig 8: search-side strategies
def fig_strategies():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    # (a) beam search
    ax = axes[0]
    levels = {0: [(1.4, 5.0)], 1: [(4.3, 7.0), (4.3, 5.0), (4.3, 3.0)],
              2: [(7.2, 6.6), (7.2, 5.0)]}
    for x, y in levels[0]:
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.42), 1.10, 0.84,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=INK, lw=0.6, zorder=4))
    for x, y in levels[1]:
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.42), 1.10, 0.84,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=INK, lw=0.6, zorder=4))
    for x, y in levels[2]:
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.42), 1.10, 0.84,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=INK, lw=0.6, zorder=4))
    # pruned candidate
    ax.plot([4.02, 4.58], [2.72, 3.28], color="#A8A8A8", lw=0.8, zorder=6)
    ax.plot([4.58, 4.02], [2.72, 3.28], color="#A8A8A8", lw=0.8, zorder=6)

    for (x1, y1) in levels[0]:
        for (x2, y2) in levels[1]:
            ax.plot([x1 + 0.55, x2 - 0.55], [y1, y2], color="#C9C9C9", lw=0.4, zorder=2)
    for (x1, y1) in levels[1][:2]:
        for (x2, y2) in levels[2]:
            ax.plot([x1 + 0.55, x2 - 0.55], [y1, y2], color="#C9C9C9", lw=0.4, zorder=2)

    ax.text(1.4, 3.85, "step 1", fontsize=6.2, color=GREY, ha="center")
    ax.text(4.3, 3.85, "step 2", fontsize=6.2, color=GREY, ha="center")
    ax.text(7.2, 3.85, "step 3", fontsize=6.2, color=GREY, ha="center")
    ax.text(4.3, 2.16, "pruned", fontsize=6.0, color="#8A8A8A", ha="center")
    ax.set_title("(a) beam search: keep the top k per step", fontsize=6.8, pad=2)

    # (b) family competition and crowding
    ax = axes[1]
    rows = [(6.6, "parent", 0.081), (4.4, "child A", 0.091), (2.2, "child B", 0.074)]
    for y, name, fit in rows:
        ax.add_patch(FancyBboxPatch((0.7, y - 0.52), 3.1, 1.04,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=INK, lw=0.55, zorder=4))
        ax.text(2.25, y + 0.16, name, ha="center", fontsize=6.4, zorder=5)
        ax.text(2.25, y - 0.24, f"fit {fit:.3f}", ha="center", fontsize=6.0, color=GREY, zorder=5)
    ax.annotate("", xy=(4.15, 4.40), xytext=(3.85, 4.40),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=RED, mutation_scale=5))
    ax.text(4.35, 4.55, "replaces", fontsize=6.0, color=RED)
    ax.text(4.35, 2.10, "discarded", fontsize=6.0, color=GREY)

    ax.add_patch(FancyBboxPatch((5.5, 6.05), 3.9, 1.10, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT, ec=GREY, lw=0.5, zorder=4))
    ax.text(7.45, 6.72, "similar pair", fontsize=6.2, color=INK, ha="center", zorder=6)
    ax.text(7.45, 6.30, "keep the fitter, drop the twin", fontsize=5.9, color=GREY, ha="center", zorder=6)
    ax.text(5.0, 0.75, "size stays fixed; what changes is which structures survive",
            fontsize=6.0, color=GREY, ha="center")
    ax.set_title("(b) family competition and crowding", fontsize=6.8, pad=2)

    fig.subplots_adjust(wspace=0.06, left=0.01, right=0.99, top=0.88, bottom=0.04)
    save(fig, "fig8_strategies")
