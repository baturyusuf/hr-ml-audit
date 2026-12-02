"""Pilot, part 1: feasibility of the audit modules on both datasets (tests A-D, see README.md).

A  accuracy and the cost of a glass-box model (LR, EBM, LightGBM, MLP)
B  reliability of explanations on BGH (TreeSHAP across seeds, LIME across reruns)
C  group gaps, their SHAP decomposition and group-specific thresholds
D  calibration and split-conformal coverage on a later period

Run from the repository root:  python experiments/pilot/pilot_audit.py
Output: experiments/pilot/results/pilot_audit.json
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import kendalltau
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pilot_common import CC_STORAGE, dedupe, lgbm, load_bgh_top_rating, save, shap_values

TARGET_CC = "grupo_g1_periodo_binario"
N_BOOT = 500
T0 = time.time()
OUT = {}


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def jaccard(a, b):
    return len(a & b) / len(a | b)


def top5(v):
    return set(np.argsort(-np.abs(v))[:5])


def kendall_w(R):
    """Kendall's W for an (m raters x n items) rank matrix."""
    m, n = R.shape
    return 12 * ((R.sum(0) - R.sum(0).mean()) ** 2).sum() / (m ** 2 * (n ** 3 - n))


def ece(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in range(bins) if (b == k).any()))


# ---------------------------------------------------------------- data
# BGH: train <= 1984, test >= 1985; the last two training years serve as the calibration period in D and C3.
Xb, yb, year = load_bgh_top_rating()
BGH = {"Xtr": Xb[year <= 84].reset_index(drop=True), "ytr": yb[year <= 84], "ptr": year[year <= 84],
       "Xte": Xb[year >= 85].reset_index(drop=True), "yte": yb[year >= 85], "cal_periods": [83, 84]}

# Call centre: 2020 weekly series, train weeks ending 31 Jan - 21 Feb (30,000 sampled rows), test week ending
# 29 Feb. Features constant in the training or the test weeks are removed.
d = dedupe(pd.read_parquet(os.path.join(CC_STORAGE, "1", "grupoG1PeriodoBinario_treino.parquet")))
wk = d.dataFim.astype(str).to_numpy()
feats = [c for c in d.columns if c not in {TARGET_CC, "dataFim", "userId"}]
in_train = np.isin(wk, ["2020-01-31", "2020-02-07", "2020-02-14", "2020-02-21"])
in_test = wk == "2020-02-29"
Xc, yc = d[feats].astype(float), d[TARGET_CC].astype(int).to_numpy()
keep = [c for c in feats if Xc.loc[in_train, c].nunique(dropna=False) > 1 and Xc.loc[in_test, c].nunique(dropna=False) > 1]
idx = np.random.default_rng(0).choice(np.where(in_train)[0], 30000, replace=False)
CC = {"Xtr": Xc.iloc[idx][keep].reset_index(drop=True), "ytr": yc[idx], "ptr": wk[idx],
      "Xte": Xc.loc[in_test, keep].reset_index(drop=True), "yte": yc[in_test], "cal_periods": ["2020-02-21"]}
DATA = {"bgh": BGH, "cc": CC}
OUT["data"] = {k: {"n_train": len(D["Xtr"]), "n_test": len(D["Xte"]), "n_features": D["Xtr"].shape[1],
                   "test_positive_rate": float(D["yte"].mean())} for k, D in DATA.items()}
log("data:", OUT["data"])

# ---------------------------------------------------------------- A: accuracy and the cost of a glass-box model
A = {}
for name, D in DATA.items():
    Xtr, ytr, Xte, yte = D["Xtr"], D["ytr"], D["Xte"], D["yte"]
    lr = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)).fit(Xtr, ytr)
    gbm = lgbm().fit(Xtr, ytr)
    mlp = make_pipeline(SimpleImputer(), StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300,
                                      random_state=0)).fit(Xtr, ytr)
    ebm = ExplainableBoostingClassifier(interactions=10, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    D["gbm"] = gbm
    A[name] = {m: roc_auc_score(yte, est.predict_proba(Xte)[:, 1])
               for m, est in [("LR", lr), ("LightGBM", gbm), ("MLP", mlp), ("EBM", ebm)]}
    log(f"A {name}:", {k: round(v, 3) for k, v in A[name].items()})
a1 = all(max(A[n].values()) >= 0.78 for n in A)
a2 = any(A[n]["EBM"] >= A[n]["LightGBM"] - 0.02 for n in A)
OUT["A"] = {"auc": A, "A1_best_auc_at_least_0.78_on_both": a1, "A2_ebm_within_0.02_of_lightgbm_on_one": a2,
            "pass": a1 and a2}

# ---------------------------------------------------------------- B: reliability of explanations (BGH)
Xtr, ytr, Xte = BGH["Xtr"], BGH["ytr"], BGH["Xte"]
fts = list(Xtr.columns)
ref = Xte.sample(2000, random_state=0)
inst = Xte.sample(200, random_state=1)
models = [lgbm(seed=s).fit(Xtr, ytr) for s in range(5)]
global_imp = np.array([np.abs(shap_values(m, ref)).mean(0) for m in models])
W = kendall_w(np.array([pd.Series(g).rank().to_numpy() for g in global_imp]))
s0, s1 = shap_values(models[0], inst), shap_values(models[1], inst)
shap_cross_seed = float(np.mean([jaccard(top5(a), top5(b)) for a, b in zip(s0, s1)]))
med = Xtr.median()
background = Xtr.fillna(med).sample(3000, random_state=2).to_numpy()


def predict_seed0(Z):
    return models[0].predict_proba(pd.DataFrame(Z, columns=fts))


def lime_weights(seed):
    ex = LimeTabularExplainer(background, feature_names=fts, mode="classification", random_state=seed)
    Wm = np.zeros((len(inst), len(fts)))
    for i, row in enumerate(inst.fillna(med).to_numpy()):
        e = ex.explain_instance(row, predict_seed0, num_features=len(fts), num_samples=2000, labels=(1,))
        for j, w in e.as_map()[1]:
            Wm[i, j] = w
    return Wm


L1, L2 = lime_weights(1), lime_weights(2)
lime_rerun = float(np.mean([jaccard(top5(a), top5(b)) for a, b in zip(L1, L2)]))
agree_jaccard = float(np.mean([jaccard(top5(a), top5(b)) for a, b in zip(s0, L1)]))
agree_tau = float(np.nanmean([kendalltau(np.abs(a), np.abs(b))[0] for a, b in zip(s0, L1)]))
b1, b2 = bool(W >= 0.8), bool(abs(lime_rerun - shap_cross_seed) >= 0.10)
OUT["B"] = {"kendall_w_global_shap_5_seeds": W, "treeshap_local_top5_jaccard_across_seeds": shap_cross_seed,
            "lime_local_top5_jaccard_across_reruns": lime_rerun, "treeshap_vs_lime_top5_jaccard": agree_jaccard,
            "treeshap_vs_lime_kendall_tau": agree_tau, "B1_w_at_least_0.8": b1,
            "B2_lime_vs_treeshap_stability_differs_by_0.10": b2, "pass": b1 and b2}
log("B:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in OUT["B"].items()})

# ---------------------------------------------------------------- D: calibration and split-conformal coverage
# Run before C because C3 reuses the models fitted without the calibration period.
Dres = {}
for name, D in DATA.items():
    cal = np.isin(D["ptr"], D["cal_periods"])
    m = lgbm().fit(D["Xtr"][~cal], D["ytr"][~cal])
    D["m_nocal"], D["cal_mask"] = m, cal
    pc, ycal = m.predict_proba(D["Xtr"][cal])[:, 1], D["ytr"][cal]
    pt, yt = m.predict_proba(D["Xte"])[:, 1], D["yte"]
    score = 1 - np.where(ycal == 1, pc, 1 - pc)
    n = len(score)
    qhat = np.quantile(score, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
    in1, in0 = (1 - pt) <= qhat, pt <= qhat
    covered = np.where(yt == 1, in1, in0)
    pt_iso = IsotonicRegression(out_of_bounds="clip").fit(pc, ycal).predict(pt)
    Dres[name] = {"coverage": float(covered.mean()), "mean_set_size": float((in1.astype(int) + in0).mean()),
                  "ece_raw": ece(pt, yt), "ece_isotonic": ece(pt_iso, yt), "auc": roc_auc_score(yt, pt)}
    log(f"D {name}:", {k: round(v, 3) for k, v in Dres[name].items()})
d1 = all(Dres[n]["coverage"] >= 0.87 for n in Dres)
d2 = all(Dres[n]["ece_isotonic"] <= 0.05 for n in Dres)
OUT["D"] = {"by_dataset": Dres, "D1_coverage_at_least_0.87_on_both": d1, "D2_isotonic_ece_at_most_0.05_on_both": d2,
            "pass": d1 and d2}

# ---------------------------------------------------------------- C: group gaps
# Decision rule: select as many test employees as the training base rate. Gaps are group 1 minus group 0.
GROUPS = {"bgh": {"gender_female_vs_male": ("female", 1.0, 0.0), "race_white_vs_nonwhite": ("white", 1.0, 0.0)},
          "cc": {"gender_female_vs_male": ("sexo_F", 1.0, None)}}


def group_masks(X, col, v1, v0):
    g1 = X[col].to_numpy() == v1
    g0 = (X[col].to_numpy() == v0) if v0 is not None else (X["sexo_M"].to_numpy() == 1)
    return g1, g0


rng = np.random.default_rng(0)
Cres = {}
for name, D in DATA.items():
    g = D["gbm"]
    thr = np.quantile(g.predict_proba(D["Xtr"])[:, 1], 1 - D["ytr"].mean())
    yhat, yt = g.predict_proba(D["Xte"])[:, 1] >= thr, D["yte"]
    sv = shap_values(g, D["Xte"])
    for gname, (col, v1, v0) in GROUPS[name].items():
        g1, g0 = group_masks(D["Xte"], col, v1, v0)

        def gaps(ix):
            a1, a0, yh, yy = g1[ix], g0[ix], yhat[ix], yt[ix]
            return (yh[a1].mean() - yh[a0].mean(),
                    yh[a1 & (yy == 1)].mean() - yh[a0 & (yy == 1)].mean())

        base = gaps(np.arange(len(yt)))
        boots = np.array([gaps(rng.integers(0, len(yt), len(yt))) for _ in range(N_BOOT)])
        ci = np.percentile(boots, [2.5, 97.5], axis=0)
        contrib = sv[g1].mean(0) - sv[g0].mean(0)
        gap = float(contrib.sum())
        top = np.argsort(-np.abs(contrib))[:3]
        share = float(contrib[top].sum() / gap) if abs(gap) >= 0.05 else None
        sig = {m: bool(abs(base[i]) >= 0.03 and (ci[0, i] > 0 or ci[1, i] < 0)) for i, m in enumerate(["DP", "EO"])}
        Cres[f"{name}/{gname}"] = {"DP": base[0], "EO": base[1], "DP_ci95": ci[:, 0].tolist(),
                                   "EO_ci95": ci[:, 1].tolist(), "significant": sig, "log_odds_gap": gap,
                                   "top3_share_of_gap": share, "top3_features": [D["Xte"].columns[i] for i in top],
                                   "n_group1": int(g1.sum()), "n_group0": int(g0.sum())}
        log(f"C {name}/{gname}: DP={base[0]:+.3f} {np.round(ci[:, 0], 3)} EO={base[1]:+.3f} {np.round(ci[:, 1], 3)} "
            f"log-odds gap={gap:+.3f} top-3 share={share}")

# C3: group thresholds equalising the true-positive rate on the calibration period, for the largest |EO| gap.
c3_key = max(Cres, key=lambda k: abs(Cres[k]["EO"]))
name, gname = c3_key.split("/")
D = DATA[name]
col, v1, v0 = GROUPS[name][gname]
m, cal = D["m_nocal"], D["cal_mask"]
pc, ycal = m.predict_proba(D["Xtr"][cal])[:, 1], D["ytr"][cal]
thr = np.quantile(m.predict_proba(D["Xtr"][~cal])[:, 1], 1 - D["ytr"][~cal].mean())
c1m, c0m = group_masks(D["Xtr"][cal], col, v1, v0)
target_tpr = (pc[ycal == 1] >= thr).mean()
t1 = np.quantile(pc[c1m & (ycal == 1)], 1 - target_tpr)
t0 = np.quantile(pc[c0m & (ycal == 1)], 1 - target_tpr)
pt, yt = m.predict_proba(D["Xte"])[:, 1], D["yte"]
e1, e0 = group_masks(D["Xte"], col, v1, v0)
ok = e1 | e0
single = pt >= thr
grouped = np.where(e1, pt >= t1, pt >= t0)


def eo(yh):
    return yh[e1 & (yt == 1)].mean() - yh[e0 & (yt == 1)].mean()


eo_single, eo_grouped = eo(single), eo(grouped)
ba_single = balanced_accuracy_score(yt[ok], single[ok])
ba_grouped = balanced_accuracy_score(yt[ok], grouped[ok])
c1 = any(any(v["significant"].values()) for v in Cres.values())
c2 = any(v["top3_share_of_gap"] is not None and v["top3_share_of_gap"] >= 0.5 for v in Cres.values())
c3 = bool(abs(eo_grouped) <= 0.5 * abs(eo_single) and (ba_single - ba_grouped) <= 0.02)
OUT["C"] = {"by_group": Cres,
            "C3": {"group": c3_key, "model": "trained without the calibration period",
                   "eo_single_threshold": eo_single, "eo_group_thresholds": eo_grouped,
                   "balanced_accuracy_single": ba_single, "balanced_accuracy_grouped": ba_grouped},
            "C1_significant_gap": c1, "C2_top3_features_carry_half_of_gap": c2, "C3_group_thresholds_halve_eo": c3,
            "pass": bool(c1 and (c2 or c3))}
log(f"C3 {c3_key}: EO {eo_single:+.3f} -> {eo_grouped:+.3f}, balanced accuracy {ba_single:.3f} -> {ba_grouped:.3f}")

OUT["summary"] = {k: OUT[k]["pass"] for k in "ABCD"}
log("criteria met:", OUT["summary"])
save("pilot_audit.json", OUT)
