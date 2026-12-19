"""Report figures (PNG, 200 dpi) from results/*.csv. Run after bench.py and classify.py.

  python3 figs.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fim
import rules
from data import TRAIT_NAMES, item_names

import config

RES, FIG = config.RES, os.path.join(config.RES, "figs")
os.makedirs(FIG, exist_ok=True)

# validated categorical palette (fixed order) + neutral inks
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
ALGO = {"apriori": "Apriori", "dic": "DIC", "dhp": "DHP", "fpgrowth": "FP-Growth",
        "eclat": "ECLAT (bitset)", "eclat_set": "ECLAT (set)", "charm": "CHARM",
        "partition": "Partitioning", "aclose": "A-Close", "maxminer": "Max-Miner"}
FI_ALGOS = ["apriori", "dic", "dhp", "partition", "fpgrowth", "eclat", "eclat_set"]
COLOR = {a: PAL[i] for i, a in enumerate(list(ALGO)[:8])}   # colour follows the entity
MK = {a: MARK[i] for i, a in enumerate(list(ALGO)[:8])}
COLOR.update(aclose=PAL[0], maxminer=PAL[1]); MK.update(aclose="o", maxminer="s")  # own figure only

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "legend.frameon": False, "legend.labelcolor": INK2, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)
    print("wrote", name)


def line_chart(ax, df, x, y, algos, label_end=True, log=False, min_gap=0.055):
    ends = []
    for a in algos:
        d = df[df.algo == a].sort_values(x)
        if d.empty:
            continue
        ax.plot(d[x], d[y], color=COLOR[a], marker=MK[a], markersize=6,
                markeredgecolor=SURF, markeredgewidth=1.2, label=ALGO[a])
        last = d.iloc[-1] if x == "n" else d.iloc[0]
        ends.append([ALGO[a], last[x], last[y]])
    if not label_end or not ends:
        return
    f = (lambda v: np.log10(v)) if log else (lambda v: v)
    lo, hi = f(min(e[2] for e in ends)), f(max(e[2] for e in ends))
    gap = min_gap * max(hi - lo, 1e-9) if not log else min_gap * max(hi - lo, 1)
    ends.sort(key=lambda e: f(e[2]))
    pos = []
    for e in ends:                                  # push labels apart, bottom-up
        p = f(e[2]) if not pos else max(f(e[2]), pos[-1] + gap)
        pos.append(p)
    for e, p in zip(ends, pos):
        yv = 10 ** p if log else p
        ax.annotate(e[0], (e[1], e[2]), xytext=(e[1], yv), textcoords="data",
                    va="center", fontsize=8.5, color=INK2,
                    xycoords="data", annotation_clip=False)
        ax.texts[-1].set_x(e[1])
        ax.texts[-1].set_ha("left")
        ax.texts[-1].set_position((e[1], yv))
        ax.texts[-1].xyann = (e[1], yv)
        ax.texts[-1].set_transform(ax.transData)
        ax.texts[-1].set_text("  " + e[0])


bench = pd.read_csv(os.path.join(RES, "bench.csv"))
bench = bench[bench.status == "ok"]
sweep, scale = bench[bench.experiment == "sweep"], bench[bench.experiment == "scale"]
SUPS = sorted(sweep.minsup.unique())

# 1. scalability vs support -------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
line_chart(ax, sweep, "minsup", "seconds", FI_ALGOS, log=True)
ax.set_yscale("log"); ax.invert_xaxis()
ax.set_xlim(0.41, 0.16); ax.set_xticks(SUPS)
ax.set_xlabel("Minimum support (lower → harder)"); ax.set_ylabel("Execution time (s, log scale)")
ax.set_title(f"Frequent-itemset miners: runtime vs minimum support  (N = {config.SWEEP_N:,})")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig1_runtime_vs_support.png")

# 2. memory -------------------------------------------------------------------------
mem_algos = ["apriori", "partition", "fpgrowth", "eclat", "charm"]
fig, ax = plt.subplots(figsize=(8, 5))
line_chart(ax, sweep, "minsup", "peak_mb", mem_algos)
ax.set_xlim(0.41, 0.16); ax.set_xticks(SUPS)
ax.set_xlabel("Minimum support"); ax.set_ylabel("Peak RSS increase (MB)")
ax.set_title(f"Peak memory vs minimum support  (N = {config.SWEEP_N:,})")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig2_memory_vs_support.png")

# 3. itemset compression -------------------------------------------------------------
X20 = np.load(config.XPATH)[:config.SWEEP_N]
comp = []
for s in sorted(sweep.minsup.unique(), reverse=True):
    mc = fim.min_count(len(X20), s)
    cfi = fim.charm(X20, mc)
    comp.append({"minsup": s, "FI": len(fim.eclat(X20, mc)), "CFI": len(cfi),
                 "MFI": len(fim.maximal_from_closed(cfi))})
comp = pd.DataFrame(comp)
comp.to_csv(os.path.join(RES, "compression.csv"), index=False)
fig, ax = plt.subplots(figsize=(8, 5))
for i, (col, lab, ls) in enumerate([("FI", "All frequent (FI)", "-"), ("CFI", "Closed (CFI)", "--"),
                                    ("MFI", "Maximal (MFI)", "-")]):
    ax.plot(comp.minsup, comp[col], color=PAL[i], marker=MARK[i], markersize=6, ls=ls,
            markeredgecolor=SURF, label=lab)
for _, r in comp.iterrows():
    ax.annotate(f"{int(r.MFI):,}", (r.minsup, r.MFI), xytext=(0, -14), textcoords="offset points",
                ha="center", fontsize=8, color=INK2)
    ax.annotate(f"{int(r.FI):,}", (r.minsup, r.FI), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8, color=INK2)
ax.set_yscale("log"); ax.set_xlim(0.41, 0.19); ax.set_xticks(SUPS)
ax.set_xlabel("Minimum support"); ax.set_ylabel("Number of itemsets (log scale)")
ax.set_title("Itemset compression: |MFI| ≤ |CFI| ≤ |FI|   (CFI = FI on this data)")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig3_itemset_compression.png")

# 4. classifier performance ------------------------------------------------------------
cls = pd.read_csv(os.path.join(RES, "classification.csv"))
series = [("DecisionTree-CART", "likert", "Decision Tree (CART)"), ("NaiveBayes-Cat", "likert", "Naive Bayes (Cat.)"),
          ("kNN", "likert", "k-NN"), ("CBA", "items", "CBA")]
traits = list(TRAIT_NAMES)
fig, ax = plt.subplots(figsize=(9, 5))
w, gap = 0.19, 0.012
xs = np.arange(len(traits))
for i, (m, v, lab) in enumerate(series):
    vals = [cls[(cls.trait == t) & (cls.model == m) & (cls.features == v)].f1_macro.iloc[0] for t in traits]
    pos = xs + (i - 1.5) * w
    ax.bar(pos, vals, width=w - gap, color=PAL[i], label=lab)
    for p, val in zip(pos, vals):
        ax.text(p, val + 0.008, f"{val:.2f}", ha="center", fontsize=7.5, color=INK2)
ax.axhline(1 / 3, color=MUTED, ls=":", lw=1.2)
ax.text(-0.5, 1 / 3, "chance\n0.33 ", ha="right", va="center", fontsize=8, color=MUTED)
ax.set_xlim(-0.75, len(traits) - 0.45)
ax.set_xticks(xs, [f"{TRAIT_NAMES[t]}\n({t})" for t in traits])
ax.set_ylim(0, 0.62); ax.set_ylabel("Macro-F1 (test set)")
ax.set_title("Cross-trait prediction: each trait predicted from the other four traits' answers")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5)
ax.grid(axis="x", visible=False)
save(fig, "fig4_classifier_macro_f1.png")

# 5. runtime vs N ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
line_chart(ax, scale, "n", "seconds", ["apriori", "fpgrowth", "eclat", "charm"], log=True)
NS = sorted(scale.n.unique())
ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlim(NS[0] * 0.8, NS[-1] * 2.2)
ax.set_xticks(NS)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
ax.set_xlabel("Number of transactions N (log scale)"); ax.set_ylabel("Execution time (s, log scale)")
ax.set_title("Runtime vs dataset size  (minsup = 0.30; parallel lines = same scaling)")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig5_runtime_vs_n.png")

# 6. null invariance on a real pair -----------------------------------------------------
Xall = np.load(config.XPATH)
names = item_names()
a, b = names.index("EXT1_High"), names.index("EXT3_High")
cur = rules.null_removal_curve(Xall, a, b, np.linspace(0, 1, 11))
cur.to_csv(os.path.join(RES, "null_invariance.csv"), index=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6))
x = cur.null_fraction * 100
a1.plot(x, cur.lift, color=PAL[0], marker=MARK[0], markersize=5, markeredgecolor=SURF)
a1.axhline(1, color=MUTED, ls=":", lw=1.2)
a1.text(100, 1, "independence (lift = 1) ", ha="right", va="bottom", fontsize=8, color=MUTED)
a1.set_title("Lift changes with null transactions", fontsize=11)
a1.set_ylabel("Lift"); a1.set_xlabel("% of null transactions kept")
for i, (k, lab) in enumerate([("confidence", "Confidence"), ("kulc", "Kulczynski"), ("ir", "Imbalance Ratio")]):
    a2.plot(x, cur[k], color=PAL[i + 1], marker=MARK[i + 1], markersize=5, markeredgecolor=SURF, label=lab)
    a2.annotate(f"{lab} = {cur[k].iloc[-1]:.3f}", (100, cur[k].iloc[-1]), xytext=(0, 7),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
a2.set_ylim(0, 1); a2.set_title("Null-invariant measures stay fixed", fontsize=11)
a2.set_ylabel("Measure value"); a2.set_xlabel("% of null transactions kept")

fig.suptitle("{EXT1_High} → {EXT3_High}: null = respondent with neither item", x=0.01, ha="left",
             fontsize=12, fontweight="bold", color=INK)
save(fig, "fig6_null_invariance.png")

# 7. closed / maximal miners ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
cm = sweep[sweep.algo.isin(["aclose", "charm", "maxminer"])]
line_chart(ax, cm, "minsup", "seconds", ["aclose", "charm", "maxminer"], log=True)
ax.set_yscale("log"); ax.set_xlim(0.41, 0.16); ax.set_xticks(SUPS)
ax.set_xlabel("Minimum support"); ax.set_ylabel("Execution time (s, log scale)")
ax.set_title(f"Closed (A-Close, CHARM) and maximal (Max-Miner) miners  (N = {config.SWEEP_N:,})")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "fig7_closed_maximal_miners.png")
