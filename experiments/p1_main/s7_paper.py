"""Stage 7: result tables (paper/tables, Markdown and CSV) and working figures (paper/figures, PNG and PDF).
Every number is read from results/*.json. Figures 1-6 of the article are drawn by s8_article_figures.py."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p1common import RESULTS, ROOT

TAB = os.path.join(ROOT, "paper", "tables")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# reference categorical palette (fixed order), text inks, recessive grid
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})
DS_NAME = {"D1": "BGH top rating", "D2": "BGH promotion", "D3": "Call centre 2019", "D4": "Call centre 2020"}


def J(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def table(df, name, caption, floatfmt=3):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    fmt = lambda v: (f"{v:.{floatfmt}f}" if isinstance(v, float) and not np.isnan(v) else ("–" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)))
    lines = [f"**{caption}**", "", "| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    with open(os.path.join(TAB, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("table", name, df.shape)


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=200)
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    plt.close(fig)
    print("figure", name)


ci = lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]"

# ------------------------------------------------------------------ RQ1
r1 = J("rq1_results.json")
if r1:
    rows = []
    for c, d in r1["datasets"].items():
        rows.append({"Dataset": DS_NAME[c], "Train n": d["n_train"], "Test n": d["n_test"], "Features": d["p"],
                     "Test positive rate": round(d["pos_rate_test"], 3)})
    table(pd.DataFrame(rows), "t1_datasets", "Table 1. Datasets and temporal splits (RQ1–RQ4).")
    rows = []
    for c, d in r1["datasets"].items():
        for m, v in d["models"].items():
            rows.append({"Dataset": DS_NAME[c], "Model": m, "AUC": v["auc"], "95% CI": ci(v["auc_ci"]),
                         "Seed SD": v["auc_seed_sd"], "PR-AUC": v["pr_auc"], "Brier": v["brier"], "Val AUC": v["val_auc"],
                         "Fit s": v["fit_seconds"]})
    table(pd.DataFrame(rows), "t2_rq1_models", "Table 2. Test performance (seed-averaged predictions; bootstrap 95% CI).")
    rows = []
    for c, d in r1["datasets"].items():
        bb = d["best_blackbox_by_val"]
        for k, v in d["paired"].items():
            rows.append({"Dataset": DS_NAME[c], "Comparison": k, "AUC diff": v["diff"], "95% CI": ci(v["ci"]),
                         "Best black box (val)": bb})
    table(pd.DataFrame(rows), "t3_rq1_paired", "Table 3. Paired bootstrap AUC differences relative to EBM.", 4)
    fr = r1["friedman"]
    av = pd.Series(fr["avg_rank"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    ax.set_xlim(0.8, len(av) + 0.2)
    ax.set_ylim(0, 1)
    ax.invert_xaxis()
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    half = (len(av) + 1) // 2
    for i, (m, r) in enumerate(av.items()):
        right = i < half  # better-ranked models are labelled on the right edge, the rest on the left
        y = 0.72 - 0.17 * (i if right else len(av) - 1 - i)
        xe = 0.8 if right else len(av) + 0.2
        ax.plot([r, r, xe], [0, y, y], color=INK2, lw=0.8)
        ax.plot(r, 0, "o", color=C[0] if m == "EBM" else INK2, ms=5)
        ax.text(xe, y + 0.03, f"{m} ({r:.2f})", ha="right" if right else "left", fontsize=8, color=INK)
    best = av.iloc[0]
    ax.plot([best, best + fr["nemenyi_cd"]], [0.93, 0.93], color=INK, lw=2)
    ax.text(best + fr["nemenyi_cd"] / 2, 0.95, f"CD = {fr['nemenyi_cd']:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xlabel(f"Average rank over {fr['N']} dataset × test-period blocks (Friedman p = {fr['p']:.3g})")
    savefig(fig, "f1_rq1_critical_difference")
g = J("rq1_groupcv.json")
if g and r1:
    rows = [{"Dataset": DS_NAME[c], "Model": m, "Group CV AUC": v["mean"], "Group CV SD": v["sd"], "Temporal AUC": v["temporal_auc"],
             "Temporal − group CV": v["temporal_auc"] - v["mean"]} for c, d in g.items() for m, v in d.items()]
    table(pd.DataFrame(rows), "t4_rq1_groupcv", "Table 4. Employee-grouped 5-fold CV vs temporal test AUC (BGH).")

# ------------------------------------------------------------------ RQ2
r2 = J("rq2_results.json")
if r2:
    keys = [("W_seed", "Global rank stability, Kendall W (5 seeds)"), ("W_bootstrap", "Global rank stability, Kendall W (5 bootstrap refits)"),
            ("W_ebm_bootstrap", "EBM term importance, Kendall W (bootstrap)"),
            ("treeshap_cross_seed_jaccard", "TreeSHAP local top-5 Jaccard across seeds"),
            ("treeshap_cross_bootstrap_jaccard", "TreeSHAP local top-5 Jaccard across bootstrap refits"),
            ("lime_rerun_jaccard", "LIME local top-5 Jaccard across reruns"),
            ("kernelshap_rerun_jaccard", "KernelSHAP (MLP) top-5 Jaccard across reruns"),
            ("treeshap_lime_jaccard", "TreeSHAP vs LIME top-5 Jaccard (same model)"),
            ("treeshap_lime_tau", "TreeSHAP vs LIME Kendall τ"), ("kernelshap_lime_jaccard", "KernelSHAP vs LIME top-5 Jaccard (MLP)"),
            ("cross_model_global_W", "Cross-model global agreement, Kendall W (LGBM, EBM, LR, MLP)")]
    ds = [c for c in ["D1", "D3"] if c in r2]
    rows = [{"Metric": lab, **{DS_NAME[c]: r2[c].get(k) for c in ds}} for k, lab in keys]
    for pair in ["LGBM-EBM", "LGBM-LR", "EBM-LR", "LGBM-MLP"]:
        rows.append({"Metric": f"Cross-model local top-5 Jaccard {pair}", **{DS_NAME[c]: r2[c]["cross_model_local_jaccard"].get(pair) for c in ds}})
    for mdl, meths in [("LightGBM", ["TreeSHAP", "LIME", "global", "random"]), ("MLP", ["KernelSHAP", "LIME", "random"])]:
        for mm in meths:
            for a in ["deletion_area", "insertion_area"]:
                rows.append({"Metric": f"{mdl} {mm} {a.replace('_', ' ')}", **{DS_NAME[c]: r2[c]["faithfulness"][mdl][mm][a] for c in ds}})
    table(pd.DataFrame(rows), "t5_rq2_reliability", "Table 5. Explanation reliability: stability, agreement and faithfulness.")
    fig, axes = plt.subplots(1, len(ds), figsize=(3.4 * len(ds), 2.7))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, ds):
        cur = r2[c]["faithfulness"]["mean_curves_LightGBM"]
        names = ["TreeSHAP", "LIME", "global", "random"]
        allv = np.concatenate([cur[mm]["deletion"] for mm in names])
        gap = 0.06 * (allv.max() - allv.min())
        ends = sorted(((cur[mm]["deletion"][-1], mm) for mm in names))
        placed = []
        for v, mm in ends:  # nudge end labels apart so they never collide
            placed.append(max(v, placed[-1] + gap) if placed else v)
        lab_y = {mm: y for (v, mm), y in zip(ends, placed)}
        for i, mm in enumerate(names):
            ks = np.arange(len(cur[mm]["deletion"]))
            ax.plot(ks, cur[mm]["deletion"], color=C[i], lw=2, label=mm)
            ax.text(ks[-1] + 0.3, lab_y[mm], mm, color=INK2, fontsize=7, va="center")
        ax.set_title(f"{DS_NAME[c]}: deletion (LightGBM)", fontsize=9, color=INK)
        ax.set_xlabel("Features replaced by training median (k)")
        ax.set_xlim(0, ks[-1] + 2.8)
        ax.set_xticks(range(0, ks[-1] + 1, 2))
    axes[0].set_ylabel("Mean probability of predicted class")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.13))
    savefig(fig, "f2_rq2_deletion_curves")
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    labs = ["TreeSHAP\nacross seeds", "TreeSHAP\nacross bootstraps", "LIME\nreruns", "KernelSHAP\nreruns", "TreeSHAP vs\nLIME"]
    kk = ["treeshap_cross_seed_jaccard", "treeshap_cross_bootstrap_jaccard", "lime_rerun_jaccard", "kernelshap_rerun_jaccard", "treeshap_lime_jaccard"]
    x = np.arange(len(kk))
    wdt = 0.36
    for i, c in enumerate(ds):
        vals = [r2[c][k] for k in kk]
        ax.bar(x + (i - 0.5) * (wdt + 0.02), vals, wdt, color=C[i], label=DS_NAME[c])
    ax.set_xticks(x, labs, fontsize=7)
    ax.set_ylabel("Mean top-5 Jaccard")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper right")
    savefig(fig, "f3_rq2_local_stability")

# ------------------------------------------------------------------ RQ3
a = J("rq3a_dead_features.json")
if a:
    rows = [{"Ready-made split": k, "Target": "G1" if v["target"].startswith("grupo") else "Absence", "Features": v["p"],
             "Dead in test": v["n_dead_in_test"], "GBM gain on dead": v["gain_share_on_dead"], "GBM AUC": v["auc_gbm"],
             "LR AUC": v["auc_lr"], "GBM AUC, dead removed": v["auc_gbm_dead_removed"]} for k, v in a.items()]
    table(pd.DataFrame(rows), "t6_rq3a_dead_features", "Table 6. Systemic dead features in the ready-made 2020 test files.")
b = J("rq3b_localisation.json")
if b:
    meths = list(next(iter(b["splits"].values()))["precision_at_k"].keys())
    rows = []
    for s, v in b["splits"].items():
        rows.append({"Split": s, "Collapsed AUC": v["auc_collapsed"], "True culprits": v["n_truth"],
                     **{f"P@k {m}": v["precision_at_k"][m] for m in meths}})
    table(pd.DataFrame(rows), "t7_rq3b_precision", "Table 7. Localising the 2020 train–test mismatch: precision@k by method.", 2)
    rows = [{"Split": s, **{m: v["repair_gain_top5"][m] for m in meths}} for s, v in b["splits"].items()]
    table(pd.DataFrame(rows), "t8_rq3b_repair", "Table 8. AUC gain after dropping each method's top-5 features and retraining.")
    lab = {"shap_shift": "SHAP shift", "explanation_shift": "Explanation Shift", "ks": "KS", "ks_x_imp": "KS × importance",
           "psi_x_imp": "PSI × importance", "adversarial": "Adversarial val.", "const_x_imp": "Constant-in-test × imp."}
    P = pd.DataFrame({s: v["precision_at_k"] for s, v in b["splits"].items()})
    order = P.mean(axis=1).sort_values().index
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    yy = np.arange(len(order))
    xai = {"shap_shift", "explanation_shift"}
    ax.barh(yy, P.loc[order].mean(axis=1), color=[C[0] if m in xai else INK2 for m in order], height=0.55)
    for i, m in enumerate(order):
        ax.plot(P.loc[m].values, np.full(P.shape[1], i), "o", ms=4, mfc="white", mec=INK, mew=0.8)
    ax.set_yticks(yy, [lab[m] for m in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Precision@k (bar: mean of 4 splits; dots: splits)")
    ax.set_title("Blue = explanation-based, grey = non-XAI", fontsize=8, color=INK2)
    savefig(fig, "f4_rq3_localisation")
cc = J("rq3c_interaction_leak.json")
dd = J("rq3d_necessity.json")
if cc:
    rows = [{"Flip rate": s["flip"], "Model AUC": s["model_auc"], "SHAP top-5 hit": s["shap_hit"], "Univariate hit": s["univariate_hit"],
             "Mutual-info hit": s["mi_hit"], "SHAP interaction pair hit": s["shap_interaction_pair_hit"]} for s in cc["summary"]]
    table(pd.DataFrame(rows), "t9_rq3c_interaction_leak", "Table 9. Detecting an injected interaction (XOR) leak, 10 repetitions per flip rate.", 2)
if dd:
    cr = dd["criteria"]
    rows = [{"Quantity": k, "Value": v} for k, v in cr.items() if not isinstance(v, dict)]
    table(pd.DataFrame(rows), "t10_rq3d_necessity", "Table 10. Drop-and-refit necessity filter (15 runs).", 2)

# ------------------------------------------------------------------ RQ4
r4 = J("rq4_results.json")
if r4:
    rows, mit = [], []
    for c in ["D1", "D3"]:
        if c not in r4:
            continue
        for gname, v in r4[c]["groups"].items():
            fx, sd = v["fixed_threshold"], v["shap_decomposition"]
            rows.append({"Dataset": DS_NAME[c], "Groups (g1 vs g0)": gname, "n g1/g0": f"{v['quality']['g1']['n']}/{v['quality']['g0']['n']}",
                         "DP": fx["DP"]["est"], "DP CI (Bonf.)": ci(fx["DP"]["ci_bonf"]), "EO": fx["EO"]["est"],
                         "EO CI (Bonf.)": ci(fx["EO"]["ci_bonf"]), "FPR diff": fx["FPR_diff"]["est"],
                         "EO at matched rate": v["matched_rate"]["EO"]["est"], "Logit gap": sd["logit_gap"],
                         "Own-feature share": sd["own_share"], "AUC g1": v["quality"]["g1"]["auc"], "AUC g0": v["quality"]["g0"]["auc"]})
            for nm, mv in v["mitigation"].items():
                mit.append({"Dataset": DS_NAME[c], "Groups": gname, "Method": nm, "EO": mv["EO"], "DP": mv["DP"],
                            "AUC": mv["auc"], "Balanced-acc loss": mv["balanced_acc_loss"]})
    table(pd.DataFrame(rows), "t11_rq4_gaps", "Table 11. Group gaps at the fixed-threshold policy (g1 − g0), Bonferroni-adjusted bootstrap CIs.")
    table(pd.DataFrame(mit), "t12_rq4_mitigation", "Table 12. Mitigation results.")
    ws = r4.get("window_sensitivity")
    if ws:
        rows = [{"Training window": f"≤ 19{w}", **{k: v[k] for k in ["n_train", "train_pos_rate", "auc", "selection_rate_fixed", "EO_fixed",
                                                                    "EO_matched", "shap_white_gap", "mean_pred_test", "lag_rating_missing_train"]}}
                for w, v in ws["windows"].items()]
        table(pd.DataFrame(rows), "t13_rq4_window", "Table 13. Race EO gap by training window (BGH, test 1985–88).")
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        for i, (w, v) in enumerate(ws["windows"].items()):
            cv = v["eo_by_selection_rate"]
            xs = [float(k) for k in cv]
            ax.plot(xs, list(cv.values()), color=C[i], lw=2, label=f"train ≤ 19{w}")
            ax.plot(v["selection_rate_fixed"], v["EO_fixed"], "o", ms=8, color=C[i], mec="white", mew=2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("Share of employees selected")
        ax.set_ylabel("TPR gap (white − non-white)")
        ax.legend(fontsize=7)
        ax.set_title("Dots: each model's fixed training-quantile threshold", fontsize=8, color=INK2)
        savefig(fig, "f5_rq4_eo_by_selection_rate")

# ------------------------------------------------------------------ RQ5
r5 = J("rq5_results.json")
if r5:
    rows = []
    for c in ["D1", "D3", "D4"]:
        if c not in r5:
            continue
        for t, v in r5[c]["periods"].items():
            rows.append({"Dataset": DS_NAME[c], "Period": t, "Base rate": v["base_rate"], "Mean pred.": v["mean_pred"], "AUC": v["auc"],
                         "ECE raw": v["calibration"]["raw"]["ece"], "ECE isotonic": v["calibration"]["isotonic"]["ece"],
                         **{f"Cov {m}": v["conformal"][m]["coverage"] for m in ["S", "R", "W"]},
                         **{f"Size {m}": v["conformal"][m]["set_size"] for m in ["S", "R", "W"]},
                         "Cov S y=1": v["conformal"]["S"]["coverage_y1"], "Cov S y=0": v["conformal"]["S"]["coverage_y0"]})
    table(pd.DataFrame(rows), "t14_rq5_conformal", "Table 14. Calibration and conformal coverage by test period (α = 0.10).")
    ds = [c for c in ["D1", "D3", "D4"] if c in r5]
    fig, axes = plt.subplots(1, len(ds), figsize=(3.0 * len(ds), 2.5), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), ds):
        per = list(r5[c]["periods"].keys())
        x = np.arange(len(per))
        for i, (m, lab_) in enumerate([("S", "standard"), ("R", "rolling"), ("W", "weighted")]):
            ax.plot(x, [r5[c]["periods"][t]["conformal"][m]["coverage"] for t in per], "-o", color=C[i], lw=2, ms=5, label=lab_)
        ax.axhline(0.9, color=INK2, lw=0.8, ls="--")
        ax.set_xticks(x, [t[-5:] if len(t) > 4 else t for t in per], fontsize=7)
        ax.set_title(DS_NAME[c], fontsize=9, color=INK)
    np.atleast_1d(axes)[0].set_ylabel("Coverage (target 0.90)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
    savefig(fig, "f6_rq5_coverage")

# ------------------------------------------------------------------ pre-registered criteria
rows = []
for name, fname in [("RQ1", "rq1_results.json"), ("RQ2", "rq2_results.json"), ("RQ3b", "rq3b_localisation.json"),
                    ("RQ3c", "rq3c_interaction_leak.json"), ("RQ3d", "rq3d_necessity.json"), ("RQ4", "rq4_results.json"),
                    ("RQ5", "rq5_results.json")]:
    r = J(fname)
    if r and "criteria" in r:
        for k, v in r["criteria"].items():
            if isinstance(v, bool) and not k.endswith(("_R", "_W")):
                rows.append({"RQ": name, "Criterion": k, "Met": "yes" if v else "no"})
if rows:
    table(pd.DataFrame(rows), "t0_criteria", "Table 0. Pre-registered criteria (ANALYSIS_PLAN.md) and outcomes.")

# ------------------------------------------------------------------ exploratory analyses (EXPLORATORY_PLAN.md)
e1 = J("e1_promo_fairness.json")
if e1:
    rows = []
    for g, v in e1["groups"].items():
        fx, q = v["fixed_threshold"], v["quality"]
        rows.append({"Groups (g1 vs g0)": g, "Base rate g1/g0": f"{q['g1']['base_rate']:.3f}/{q['g0']['base_rate']:.3f}",
                     "DP": fx["DP"]["est"], "DP CI (Bonf.)": ci(fx["DP"]["ci_bonf"]), "EO": fx["EO"]["est"],
                     "EO CI (Bonf.)": ci(fx["EO"]["ci_bonf"]), "Logit gap": v["shap_decomposition"]["logit_gap"],
                     **{f"EO {k}": mv["EO"] for k, mv in v["mitigation"].items()}})
    table(pd.DataFrame(rows), "t15_e1_promotion_fairness", "Table 15 (exploratory). Group gaps in next-year promotion predictions (BGH, LightGBM).")
e2 = J("e2_sample_size.json")
if e2:
    rows = []
    for c in ["D1", "D3"]:
        if c not in e2:
            continue
        for n, v in e2[c]["lime"].items():
            rows.append({"Dataset": DS_NAME[c], "Method": "LIME", "Samples": int(n), "Rerun top-5 Jaccard": v["rerun_jaccard"],
                         "Agreement with TreeSHAP": v["vs_treeshap_jaccard"], "Seconds (3 runs)": v["seconds"]})
        for n, v in e2[c].get("kernelshap", {}).items():
            rows.append({"Dataset": DS_NAME[c], "Method": "KernelSHAP (MLP)", "Samples": int(n), "Rerun top-5 Jaccard": v["rerun_jaccard"],
                         "Agreement with TreeSHAP": None, "Seconds (3 runs)": v["seconds"]})
    table(pd.DataFrame(rows), "t16_e2_sample_size", "Table 16 (exploratory). Explanation repeatability vs perturbation budget.")
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for i, c in enumerate([c for c in ["D1", "D3"] if c in e2]):
        ns = [int(n) for n in e2[c]["lime"]]
        ax.plot(ns, [v["rerun_jaccard"] for v in e2[c]["lime"].values()], "-o", color=C[i], lw=2, ms=5, label=f"{DS_NAME[c]}: LIME reruns")
        if r2 and c in r2:
            ax.axhline(r2[c]["treeshap_cross_seed_jaccard"], color=C[i], lw=1, ls="--")
            ax.text(ns[0], r2[c]["treeshap_cross_seed_jaccard"] + 0.015, f"TreeSHAP across seeds ({DS_NAME[c]})", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1000, 2000, 5000, 10000], ["1k", "2k", "5k", "10k"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("LIME perturbation samples per explanation")
    ax.set_ylabel("Mean top-5 Jaccard")
    ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.2))
    savefig(fig, "f7_e2_lime_sample_size")
e3 = J("e3_rolling_origin.json")
if e3:
    rows = []
    for s, lab in [("bgh", "BGH top rating"), ("cc2019", "Call centre 2019")]:
        for k, v in e3["E3"][s].items():
            rows.append({"Series": lab, "Origin": k, **{m: a for m, a in v["aucs"].items()}, "Best bb − EBM": v["bestbb_minus_EBM"],
                         "EBM − LR": v["EBM_minus_LR"]})
    table(pd.DataFrame(rows), "t17_e3_rolling_origin", "Table 17 (exploratory). Rolling-origin test AUC (main-analysis hyperparameters, seed 0).")
e4 = J("e4_exit.json")
if e4 and "fairness_lightgbm" in e4:
    rows = [{"Model": m, "Val AUC": v["val_auc"], "Test AUC": v["auc"], "95% CI": ci(v["auc_ci"]), "PR-AUC": v["pr_auc"]} for m, v in e4["models"].items()]
    table(pd.DataFrame(rows), "t18_e4_exit", "Table 18 (exploratory). Predicting exit within one year (BGH, train ≤ 1983, test 1985–87).")
e5 = J("e5_covid_accuracy.json")
if e5:
    rows = [{"Model": m, "In-period (Feb, 80/20)": e5["in_period_reference"][m], **{f"Test {t[-5:]}": a for t, a in v["auc_by_period"].items()}}
            for m, v in e5["test"].items()]
    table(pd.DataFrame(rows), "t19_e5_covid", "Table 19 (exploratory). Call-centre 2020: accuracy across the COVID-19 break (train 14 and 21 Feb).")
print("done")
