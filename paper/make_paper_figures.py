"""Figures for paper_v3.tex, drawn at the real FLAIRS widths.

Column figures are 3.3 in wide and the architecture figure is 7.0 in wide, so LaTeX
includes them at 100% scale and the printed fonts are their true size (7-9 pt).

Reads paper_results/full and paper_results/homog_xgboost; writes PNG + PDF into
paper/figs_v3/.  Run from anywhere:  python paper/make_paper_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "paper_results" / "full"
HOMOG = ROOT / "paper_results" / "homog_xgboost"
OUT = Path(__file__).resolve().parent / "figs_v3"
OUT.mkdir(exist_ok=True)
COL_W, PAGE_W = 3.3, 7.0

SCENARIOS = ["iid", "mild_non_iid", "moderate_non_iid", "severe_non_iid"]
SCEN_TICK = {"iid": "IID", "mild_non_iid": "Mild\nα=1.0",
             "moderate_non_iid": "Moderate\nα=0.5", "severe_non_iid": "Severe\nα=0.1"}
SCEN_NAME = {"iid": "IID", "mild_non_iid": "Mild (α=1.0)",
             "moderate_non_iid": "Moderate (α=0.5)", "severe_non_iid": "Severe (α=0.1)"}
BANKS = ["A", "B", "C"]
BANK_LABEL = {"A": "A: XGBoost", "B": "B: Rand. Forest", "C": "C: MLP"}
BANK_COLOR = {"A": "#6b5bd2", "B": "#d39b1c", "C": "#2b8fb0"}
TEXT, TEXT_2, GRID = "#1f1f1f", "#5f5f5f", "#e3e3e3"
AP = "test_average_precision"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.edgecolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.labelcolor": TEXT, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def seed_stats(results, system, variant=None):
    m = pd.read_csv(results / "reports" / "all_metrics.csv")
    m = m[m.system == system]
    if variant is not None:
        m = m[m.variant == variant]
    g = m.groupby("scenario")[AP].agg(["mean", "std"])
    return g.reindex(SCENARIOS)


# --------------------------------------------------------------------------- Fig. 1
def _box(ax, x, y, w, h, text, fc, ec, fs=8, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=TEXT, fontweight=weight, linespacing=1.25)


def _arrow(ax, p, q, color, text=None, toff=(0, 0), rad=0.0, fs=7.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.1,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))
    if text:
        mx, my = (p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=fs, color=color)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    up, down = "#2a78d6", "#c0532b"
    bw, bh = 0.205, 0.30
    xs = [0.03, 0.03 + bw + 0.045, 0.03 + 2 * (bw + 0.045)]
    names = [("A", "XGBoost"), ("B", "Random Forest"), ("C", "MLP")]
    for (b, fam), x in zip(names, xs):
        _box(ax, x, 0.04, bw, bh,
             f"Bank {b}: {fam}\nprivate labeled data $\\mathcal{{D}}_{b}$\n"
             f"model $f_{b}$, never shared", "#f4f6fb", BANK_COLOR[b], fs=7.3)
    # server
    sx, sw = 0.10, 0.62
    _box(ax, sx, 0.70, sw, 0.25,
         "Server: leave-one-out teachers on the proxy set $\\mathcal{P}$\n"
         "$T_A=(p_B+p_C)/2,\\;\\; T_B=(p_A+p_C)/2,\\;\\; T_C=(p_A+p_B)/2$  (equal weights)",
         "#fbf7ef", "#9a8a6a", fs=7.8)
    # proxy set
    _box(ax, 0.78, 0.70, 0.20, 0.25,
         "Shared proxy set $\\mathcal{P}$\n19,367 unlabeled rows\n(no labels shared)",
         "#f3f3f3", "#8a8a8a", fs=7.5)
    for (b, _), x in zip(names, xs):
        cx = x + bw / 2
        _arrow(ax, (cx - 0.03, 0.35), (cx - 0.03, 0.69), up,
               f"$p_{b}(\\mathcal{{P}})$", toff=(-0.04, 0.0), fs=8)
        _arrow(ax, (cx + 0.03, 0.69), (cx + 0.03, 0.35), down,
               f"$T_{b}$", toff=(0.025, 0.0), fs=8)
    # committee output
    _box(ax, 0.78, 0.04, 0.20, 0.30,
         "Committee prediction\nafter $R=5$ rounds:\nmean of $p_A, p_B, p_C$",
         "#eef7f1", "#3c8d5a", fs=7.5)
    save(fig, "fig_architecture")


# --------------------------------------------------------------------------- Fig. 3
MAIN_SERIES = [  # (results dir, system, variant, label, color, marker, linestyle)
    (FULL, "kd_committee", "primary", "Heterogeneous KD committee", "#2a78d6", "o", "-"),
    (FULL, "ensemble_equal", "primary", "Heterogeneous ensemble (no KD)", "#e8683a", "s", "-"),
    (HOMOG, "kd_committee", None, "3×XGBoost KD committee", "#6b5bd2", "D", "--"),
    (HOMOG, "fedxgb_global", None, "Federated XGBoost", "#8c6d1f", "v", "--"),
    (FULL, "fedavg_global", "primary", "FedAvg MLP", "#1aab7c", "^", "--"),
]


def fig_main():
    central = seed_stats(FULL, "centralized_xgboost", "primary")["mean"].dropna().iloc[0]
    fig, ax = plt.subplots(figsize=(COL_W, 2.75))
    x = np.arange(len(SCENARIOS))
    ax.axhline(central, color="#555555", ls=":", lw=1.1, zorder=1)
    ax.text(3.32, central + 0.0012, f"Centralized\nXGBoost {central:.3f}", ha="right",
            va="bottom", fontsize=6.8, color=TEXT_2, linespacing=1.0)
    n = len(MAIN_SERIES)
    for i, (res, sys, var, label, color, marker, ls) in enumerate(MAIN_SERIES):
        d = seed_stats(res, sys, var)
        xs = x + (i - (n - 1) / 2) * 0.085
        ax.errorbar(xs, d["mean"], yerr=d["std"], fmt="none", ecolor=color, alpha=0.5,
                    lw=1.1, capsize=1.5, zorder=2)
        ax.plot(xs, d["mean"], color=color, lw=1.4, ls=ls, marker=marker, ms=4.2,
                mec="white", mew=0.7, label=label, zorder=3)
    ax.set_xticks(x, [SCEN_TICK[s] for s in SCENARIOS])
    ax.set_xlim(-0.4, len(SCENARIOS) - 0.6)
    ax.set_ylim(0.78, 0.90)
    ax.set_yticks([0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90])
    ax.set_ylabel("Test AP")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2,
              handlelength=2.2, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.2,
              fontsize=6.9)
    save(fig, "fig_main")


# --------------------------------------------------------------------------- Fig. 4
def fig_kd_gain():
    df = pd.read_csv(FULL / "tables" / "table5_per_bank.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    x = np.arange(len(SCENARIOS))
    w = 0.26
    for i, b in enumerate(BANKS):
        d = df[df.bank == b].set_index("scenario").loc[SCENARIOS]
        xs = x + (i - 1) * w
        ax.bar(xs, d.delta_mean, w * 0.9, color=BANK_COLOR[b], label=BANK_LABEL[b], zorder=3)
        ax.errorbar(xs, d.delta_mean, yerr=d.delta_std, fmt="none",
                    ecolor=BANK_COLOR[b], alpha=0.5, lw=1.0, zorder=2)
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_xticks(x, [SCEN_TICK[s] for s in SCENARIOS])
    ax.set_ylabel("Change in test AP")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=0.9, columnspacing=0.7, handletextpad=0.3, borderaxespad=0.2,
              fontsize=7)
    save(fig, "fig_kd_gain")


# --------------------------------------------------------------------------- Fig. 2
def fig_partitions(seed=42):
    df = pd.read_csv(FULL / "tables" / "table1_partitions.csv")
    df = df[df.partition_seed == seed]
    fig, ax = plt.subplots(figsize=(COL_W, 3.0))
    rows, labels = [], []
    for s in SCENARIOS:
        d = df[df.scenario == s].set_index("bank").loc[BANKS]
        rows += [d.relative_size.to_numpy(), d.share_of_fraud.to_numpy()]
        labels += ["transactions", "fraud"]
    ys, y = [], 0.0
    for _ in SCENARIOS:
        ys += [y, y + 0.9]
        y += 2.75
    ys = np.array(ys)
    for row, yv in zip(rows, ys):
        left, small = 0.0, []
        for b, v in zip(BANKS, row):
            ax.barh(yv, v, 0.8, left=left, color=BANK_COLOR[b], edgecolor="white", lw=0.8)
            if v >= 0.10:
                ax.text(left + v / 2, yv, f"{v:.0%}", ha="center", va="center",
                        color="white", fontsize=7, fontweight="bold")
            else:
                small.append((b, v))
            left += v
        if small:  # narrow segments are labelled to the right of the bar
            txt = "  ".join(f"{b} {v:.0%}" for b, v in small)
            ax.text(1.015, yv, txt, ha="left", va="center", fontsize=6.5, color=TEXT_2)
    ax.set_yticks(ys, labels)
    for k, sc in enumerate(SCENARIOS):
        ax.text(0, ys[2 * k] - 0.72, SCEN_NAME[sc], ha="left", va="center",
                fontsize=8, fontweight="bold", color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share held by each bank")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BANK_COLOR[b]) for b in BANKS]
    ax.legend(handles, [BANK_LABEL[b] for b in BANKS], frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(0.5, 1.02), handlelength=1.0,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.2, fontsize=7)
    save(fig, "fig_partitions")


if __name__ == "__main__":
    fig_architecture()
    fig_partitions()
    fig_main()
    fig_kd_gain()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
