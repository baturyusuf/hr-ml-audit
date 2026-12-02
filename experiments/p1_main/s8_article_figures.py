"""Figures 1-6 of the article (PDF and 300-dpi PNG), drawn from results/*.json.
Arial lettering, no titles inside the artwork, hatching in addition to colour. Output: paper/figures/Fig<n>.
Run from the repository root:  python experiments/p1_main/s8_article_figures.py"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
W1, W2 = 4.7, 6.85  # 119 mm and 174 mm


def J(n):
    with open(os.path.join(RES, n), encoding="utf-8") as f:
        return json.load(f)


def save(fig, n):
    fig.savefig(os.path.join(OUT, f"Fig{n}.pdf"))
    fig.savefig(os.path.join(OUT, f"Fig{n}.png"), dpi=300)
    plt.close(fig)
    print("Fig", n)


# ---------------------------------------------------------------- Fig 1: audit framework
fig, ax = plt.subplots(figsize=(W2, 3.0))
ax.set_xlim(0, 100)
ax.set_ylim(0, 46)
ax.axis("off")


def box(x, y, w, h, title, body, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc="#eaf2fb" if accent else "#f4f3f0", ec=C[0] if accent else INK2, lw=0.8))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)
    off = 3.2 if chr(10) in title else 0.0
    ax.text(x + w / 2, y + h - 6.8 - off, body, ha="center", va="top", fontsize=6.2, color=INK2, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))


# pipeline row
box(1, 27, 20, 17, "HR data", "personnel records\n(ratings, promotions)\nplatform activity logs")
box(27, 27, 22, 17, "Model layer", "LR, ordered logit, EBM,\nRF, LightGBM, XGBoost,\nCatBoost, MLP;\nforward-in-time splits")
box(55, 27, 22, 17, "Explanation layer", "TreeSHAP, KernelSHAP,\nLIME, EBM terms,\nlinear SHAP (LR)")
arrow(21.6, 35.5, 26.4, 35.5)
arrow(49.6, 35.5, 54.4, 35.5)
# audit modules row
mods = [("RQ1\nAccuracy", "price of\ninterpretability"), ("RQ2\nReliability", "stability,\nagreement,\nfaithfulness"),
        ("RQ3\nData quality", "dead features,\ndrift, leakage,\nnecessity"), ("RQ4\nFairness", "DP, EO,\nSHAP gap\ndecomposition"),
        ("RQ5\nUncertainty", "calibration,\nconformal sets")]
for i, (t, b_) in enumerate(mods):
    box(1 + i * 15.4, 1, 14.2, 18, t, b_, accent=True)
ax.text(40.2, 23, "audited by", ha="left", va="center", fontsize=6.5, color=INK2, style="italic")
arrow(39, 26.4, 39, 19.6)
# report column
box(82, 1, 17, 43, "Audit report", "pre-registered\ncriteria,\npass / fail\n\noperating\nconditions:\nsplit,\nexplainer budget,\ntraining window,\nthreshold,\nclass", accent=True)
arrow(77.6, 10, 81.4, 10)
arrow(77.6, 35.5, 81.4, 35.5)
save(fig, 1)

# ---------------------------------------------------------------- Fig 2: critical-difference diagram
fr = J("rq1_results.json")["friedman"]
av = pd.Series(fr["avg_rank"]).sort_values()
fig, ax = plt.subplots(figsize=(W1, 1.9))
k_ = len(av)
ax.set_xlim(k_ + 2.3, -1.3)  # inverted: low (better) ranks on the right, room for labels on both sides
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xticks(range(1, k_ + 1))
ax.spines["bottom"].set_bounds(1, k_)
ax.grid(False)
ax.spines["left"].set_visible(False)
half = (k_ + 1) // 2
for i, (m, r) in enumerate(av.items()):
    right = i < half
    y = 0.72 - 0.17 * (i if right else k_ - 1 - i)
    xe = 0.75 if right else k_ + 0.25
    ax.plot([r, r, xe], [0, y, y], color=INK2, lw=0.8)
    ax.plot(r, 0, "s" if m == "EBM" else "o", color=C[0] if m == "EBM" else INK2, ms=5, clip_on=False)
    ax.text(xe - 0.1 if right else xe + 0.1, y, f"{m} ({r:.2f})", ha="left" if right else "right", va="center",
            fontsize=7, color=INK)
best = av.iloc[0]
ax.plot([best, best + fr["nemenyi_cd"]], [0.93, 0.93], color=INK, lw=2)
ax.text(best + fr["nemenyi_cd"] / 2, 0.96, f"CD = {fr['nemenyi_cd']:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xlabel("Average rank over ten dataset × test-period blocks")
save(fig, 2)

# ---------------------------------------------------------------- Fig 3: deletion curves
r2 = J("rq2_results.json")
names = {"D1": "BGH top rating", "D3": "Call centre 2019"}
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.5))
styles = {"TreeSHAP": ("-", "o"), "LIME": ("--", "s"), "global": ("-.", "^"), "random": (":", "D")}
for ax, c in zip(axes, ["D1", "D3"]):
    cur = r2[c]["faithfulness"]["mean_curves_LightGBM"]
    allv = np.concatenate([cur[m]["deletion"] for m in styles])
    gap = 0.06 * (allv.max() - allv.min())
    ends = sorted((cur[m]["deletion"][-1], m) for m in styles)
    placed = []
    for v, m in ends:
        placed.append(max(v, placed[-1] + gap) if placed else v)
    lab = {m: y for (v, m), y in zip(ends, placed)}
    for i, (m, (ls, mk)) in enumerate(styles.items()):
        y = cur[m]["deletion"]
        k = np.arange(len(y))
        ax.plot(k, y, ls, color=C[i], lw=1.6, marker=mk, ms=3, label=m)
        ax.text(k[-1] + 0.3, lab[m], m, fontsize=6.5, color=INK2, va="center")
    ax.set_xlim(0, k[-1] + 2.6)
    ax.set_xticks(range(0, k[-1] + 1, 2))
    ax.set_xlabel("Features replaced by training median (k)")
    ax.set_title(names[c], loc="left", fontsize=7.5, color=INK)
axes[0].set_ylabel("Mean probability of predicted class")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.17))
save(fig, 3)

# ---------------------------------------------------------------- Fig 4: localisation of the real defect
b = J("rq3b_localisation.json")
lab = {"shap_shift": "SHAP shift", "explanation_shift": "Explanation Shift", "ks": "KS", "ks_x_imp": "KS × importance",
       "psi_x_imp": "PSI × importance", "adversarial": "Adversarial validation", "const_x_imp": "Constant-in-test × importance"}
P = pd.DataFrame({s: v["precision_at_k"] for s, v in b["splits"].items()})
order = P.mean(axis=1).sort_values().index
xai = {"shap_shift", "explanation_shift"}
fig, ax = plt.subplots(figsize=(W1, 2.4))
yy = np.arange(len(order))
for i, m in enumerate(order):
    ax.barh(i, P.loc[m].mean(), height=0.55, color=C[0] if m in xai else "#9a9893",
            hatch="////" if m in xai else None, edgecolor="white", lw=0)
    ax.plot(P.loc[m].values, np.full(P.shape[1], i), "o", ms=3.5, mfc="white", mec=INK, mew=0.7)
ax.set_yticks(yy, [lab[m] for m in order])
ax.set_xlim(0, 1)
ax.set_xlabel("Precision@5")
ax.legend(handles=[Patch(fc=C[0], hatch="////", ec="white", label="explanation-based"),
                   Patch(fc="#9a9893", label="non-XAI")], loc="lower right", fontsize=7)
save(fig, 4)

# ---------------------------------------------------------------- Fig 5: EO by selection rate per training window
ws = J("rq4_results.json")["window_sensitivity"]["windows"]
fig, ax = plt.subplots(figsize=(W1, 2.7))
lss = ["-", "--", "-.", ":"]
mks = ["o", "s", "^", "D"]
for i, (w, v) in enumerate(ws.items()):
    cv = v["eo_by_selection_rate"]
    ax.plot([float(k) for k in cv], list(cv.values()), lss[i], color=C[i], lw=1.6, label=f"trained ≤ 19{w}")
    ax.plot(v["selection_rate_fixed"], v["EO_fixed"], mks[i], ms=7, color=C[i], mec="white", mew=1.5)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("Share of employees selected")
ax.set_ylabel("TPR gap (white − non-white)")
ax.legend(fontsize=7)
save(fig, 5)

# ---------------------------------------------------------------- Fig 6: conformal coverage per period
r5 = J("rq5_results.json")
dsn = {"D1": "BGH top rating", "D3": "Call centre 2019", "D4": "Call centre 2020"}
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
for ax, c in zip(axes, ["D1", "D3", "D4"]):
    per = list(r5[c]["periods"].keys())
    x = np.arange(len(per))
    for i, (m, nm) in enumerate([("S", "standard"), ("R", "rolling"), ("W", "weighted")]):
        ax.plot(x, [r5[c]["periods"][t]["conformal"][m]["coverage"] for t in per], lss[i], marker=mks[i], color=C[i],
                lw=1.6, ms=4, label=nm)
    ax.axhline(0.9, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(x, [t[-5:] if len(t) > 4 else "19" + t for t in per], fontsize=6.5)
    ax.set_title(dsn[c], loc="left", fontsize=7.5, color=INK)
axes[0].set_ylabel("Coverage")
axes[1].legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.12))
save(fig, 6)
