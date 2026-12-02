"""Stage 5 / RQ4: fairness (ANALYSIS_PLAN.md §5). Bootstrap resampling with replacement (B = 1000)."""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from p1common import ece, get_dataset, load_bgh, load_json, log, make_model, save

NJ = int(os.environ.get("NJOBS", "12"))
PAR = load_json("rq1_params.json")
B = 1000
N_COMP = 10  # D1: sex, race; D3: sex, age40, age25  x  {DP, EO}
ALPHA_BONF = 0.05 / N_COMP


def shap_lgb(m, X):
    return np.asarray(m.predict(X, pred_contrib=True))[:, :-1]


def groups_for(c, X):
    """Returns {name: (g1 mask, g0 mask, protected columns)}; g1 is the first-named group."""
    if c == "D1":
        w = X["white"].to_numpy()
        f = X["female"].to_numpy()
        return {"sex_female_vs_male": (f == 1, f == 0, ["female"]),
                "race_white_vs_nonwhite": (w == 1, w == 0, ["white"])}
    a = X["idade"].to_numpy()
    return {"sex_female_vs_male": (X["sexo_F"].to_numpy() == 1, X["sexo_M"].to_numpy() == 1, ["sexo_F", "sexo_M"]),
            "age_40plus_vs_under40": (a >= 40, a < 40, ["idade"]),
            "age_under25_vs_25plus": (a < 25, a >= 25, ["idade"])}


def gap_stats(yhat, y, g1, g0, ix=None):
    if ix is not None:
        yhat, y, g1, g0 = yhat[ix], y[ix], g1[ix], g0[ix]
    sr = lambda m: yhat[m].mean() if m.any() else np.nan
    dp = sr(g1) - sr(g0)
    eo = sr(g1 & (y == 1)) - sr(g0 & (y == 1))
    fpr = sr(g1 & (y == 0)) - sr(g0 & (y == 0))
    return np.array([dp, eo, fpr])


def full_gaps(yhat, y, g1, g0, seed=0):
    est = gap_stats(yhat, y, g1, g0)
    rng = np.random.default_rng(seed)
    n = len(y)
    bs = np.array([gap_stats(yhat, y, g1, g0, rng.integers(0, n, n)) for _ in range(B)])
    ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    cib = np.nanpercentile(bs, [100 * ALPHA_BONF / 2, 100 * (1 - ALPHA_BONF / 2)], axis=0)
    out = {}
    for i, k in enumerate(["DP", "EO", "FPR_diff"]):
        out[k] = {"est": float(est[i]), "ci95": [float(ci[0, i]), float(ci[1, i])],
                  "ci_bonf": [float(cib[0, i]), float(cib[1, i])],
                  "sig_bonf": bool(abs(est[i]) >= 0.03 and (cib[0, i] > 0 or cib[1, i] < 0))}
    return out


def group_quality(p, y, g1, g0):
    q = {}
    for nm, m in [("g1", g1), ("g0", g0)]:
        q[nm] = {"n": int(m.sum()), "base_rate": float(y[m].mean()), "mean_pred": float(p[m].mean()),
                 "auc": float(roc_auc_score(y[m], p[m])) if len(np.unique(y[m])) > 1 else None, "ece": ece(p[m], y[m])}
    return q


def decompose(m, X, g1, g0, prot, fts):
    sv = shap_lgb(m, X)
    diff = sv[g1].mean(0) - sv[g0].mean(0)
    total = float(diff.sum())
    s = pd.Series(diff, fts)
    own = float(s[[c for c in prot if c in fts]].sum())
    top = s.reindex(s.abs().sort_values(ascending=False).index[:5])
    return {"logit_gap": total, "own_share": own / total if abs(total) > 1e-9 else None, "own_contrib": own,
            "top5": top.round(4).to_dict(), "top3_share": float(top.iloc[:3].sum() / total) if abs(total) > 1e-9 else None}


res = {}
for c in ["D1", "D3"]:
    t0 = time.time()
    D = get_dataset(c)
    Xtr, ytr, Xte, yte = D["Xtr"], D["ytr"], D["Xte"], D["yte"]
    fts = list(Xtr.columns)
    lp = PAR[f"{c}/LightGBM"]["params"]
    m = make_model("LightGBM", lp, 0, NJ).fit(Xtr, ytr)
    thr = np.quantile(m.predict_proba(Xtr)[:, 1], 1 - ytr.mean())
    p = m.predict_proba(Xte)[:, 1]
    yhat = p >= thr
    thr_m = np.quantile(p, 1 - yte.mean())
    yhat_m = p >= thr_m
    G = groups_for(c, Xte)
    Gtr = groups_for(c, Xtr)
    R = {"auc": roc_auc_score(yte, p), "selection_rate_fixed": float(yhat.mean()), "test_base_rate": float(yte.mean()),
         "groups": {}}
    # last training period for group thresholds
    last = D["ptr"] == (84 if c == "D1" else "2019-03-31")
    p_last, y_last = m.predict_proba(Xtr[last])[:, 1], ytr[last]
    Glast = groups_for(c, Xtr[last].reset_index(drop=True))
    if c == "D1":
        ebm = make_model("EBM", PAR["D1/EBM"]["params"], 0, NJ).fit(Xtr, ytr)
        pe = ebm.predict_proba(Xte)[:, 1]
        thr_e = np.quantile(ebm.predict_proba(Xtr)[:, 1], 1 - ytr.mean())
    for gname, (g1, g0, prot) in G.items():
        r = {"fixed_threshold": full_gaps(yhat, yte, g1, g0, 0), "matched_rate": full_gaps(yhat_m, yte, g1, g0, 1),
             "quality": group_quality(p, yte, g1, g0), "shap_decomposition": decompose(m, Xte, g1, g0, prot, fts)}
        # unawareness
        keep = [f for f in fts if f not in prot]
        mu = make_model("LightGBM", lp, 0, NJ).fit(Xtr[keep], ytr)
        pu = mu.predict_proba(Xte[keep])[:, 1]
        yu = pu >= np.quantile(mu.predict_proba(Xtr[keep])[:, 1], 1 - ytr.mean())
        # reweighing (Kamiran & Calders)
        t1, t0_ = Gtr[gname][0], Gtr[gname][1]
        gl = np.where(t1, 1, np.where(t0_, 0, -1))
        w = np.ones(len(ytr))
        for gv in (0, 1):
            for yv in (0, 1):
                cell = (gl == gv) & (ytr == yv)
                if cell.any():
                    w[cell] = (gl == gv).mean() * (ytr == yv).mean() / cell.mean()
        mr = make_model("LightGBM", lp, 0, NJ).fit(Xtr, ytr, sample_weight=w)
        pr = mr.predict_proba(Xte)[:, 1]
        yr_ = pr >= np.quantile(mr.predict_proba(Xtr)[:, 1], 1 - ytr.mean())
        # group thresholds fitted on the last training period
        l1, l0 = Glast[gname][0], Glast[gname][1]
        tpr_target = (p_last[y_last == 1] >= thr).mean()
        tg1 = np.quantile(p_last[l1 & (y_last == 1)], 1 - tpr_target)
        tg0 = np.quantile(p_last[l0 & (y_last == 1)], 1 - tpr_target)
        yg = np.where(g1, p >= tg1, p >= tg0)
        ok = g1 | g0
        ba0 = balanced_accuracy_score(yte[ok], yhat[ok])
        mit = {}
        for nm, yh, pp in [("unawareness", yu, pu), ("reweighing", yr_, pr), ("group_thresholds", yg, p)]:
            gs = gap_stats(yh, yte, g1, g0)
            mit[nm] = {"DP": float(gs[0]), "EO": float(gs[1]), "FPR_diff": float(gs[2]), "auc": float(roc_auc_score(yte, pp)),
                       "balanced_acc": float(balanced_accuracy_score(yte[ok], yh[ok])), "balanced_acc_loss": float(ba0 - balanced_accuracy_score(yte[ok], yh[ok])),
                       "selection_rate": float(yh.mean())}
        r["mitigation"] = mit
        r["balanced_acc_unmitigated"] = float(ba0)
        if c == "D1":
            ye = pe >= thr_e
            r["ebm_fixed_threshold"] = {k: float(v) for k, v in zip(["DP", "EO", "FPR_diff"], gap_stats(ye, yte, g1, g0))}
            r["ebm_auc"] = float(roc_auc_score(yte, pe))
        R["groups"][gname] = r
        fx = r["fixed_threshold"]
        log(f"{c}/{gname}: DP={fx['DP']['est']:+.3f} {np.round(fx['DP']['ci_bonf'], 3)} EO={fx['EO']['est']:+.3f} "
            f"{np.round(fx['EO']['ci_bonf'], 3)} | matched EO={r['matched_rate']['EO']['est']:+.3f} | gap={r['shap_decomposition']['logit_gap']:+.3f} "
            f"own={r['shap_decomposition']['own_share']} | mit EO: " +
            " ".join(f"{k}={v['EO']:+.3f}(BAloss {v['balanced_acc_loss']:+.3f}, AUC {v['auc']:.3f})" for k, v in mit.items()))
    R["seconds"] = time.time() - t0
    res[c] = R
    save("rq4_results.json", res)

# ---------------- K4.4 training-window sensitivity (D1, race)
X, y, year, _ = load_bgh("top")
te = year >= 85
Xte, yte = X[te].reset_index(drop=True), y[te]
w1, w0 = Xte["white"].to_numpy() == 1, Xte["white"].to_numpy() == 0
lp = PAR["D1/LightGBM"]["params"]
win = {}
rates = np.round(np.arange(0.05, 0.61, 0.05), 2)
for W in [79, 82, 83, 84]:
    tr = year <= W
    m = make_model("LightGBM", lp, 0, NJ).fit(X[tr], y[tr])
    p = m.predict_proba(Xte)[:, 1]
    thr = np.quantile(m.predict_proba(X[tr])[:, 1], 1 - y[tr].mean())
    yh = p >= thr
    yhm = p >= np.quantile(p, 1 - yte.mean())
    curve = {float(r): float(gap_stats(p >= np.quantile(p, 1 - r), yte, w1, w0)[1]) for r in rates}
    sv = shap_lgb(m, Xte)
    j = list(X.columns).index("white")
    win[W] = {"n_train": int(tr.sum()), "train_pos_rate": float(y[tr].mean()), "auc": float(roc_auc_score(yte, p)),
              "threshold": float(thr), "selection_rate_fixed": float(yh.mean()),
              "EO_fixed": float(gap_stats(yh, yte, w1, w0)[1]), "DP_fixed": float(gap_stats(yh, yte, w1, w0)[0]),
              "EO_matched": float(gap_stats(yhm, yte, w1, w0)[1]), "DP_matched": float(gap_stats(yhm, yte, w1, w0)[0]),
              "mean_pred_test": float(p.mean()), "shap_white_gap": float(sv[w1, j].mean() - sv[w0, j].mean()),
              "lag_rating_missing_train": float(X.loc[tr, "lag_rating"].isna().mean()),
              "eo_by_selection_rate": curve}
    log(f"window <= {W}: AUC={win[W]['auc']:.3f} sel_fixed={win[W]['selection_rate_fixed']:.3f} EO fixed={win[W]['EO_fixed']:+.3f} "
        f"matched={win[W]['EO_matched']:+.3f} shap_white_gap={win[W]['shap_white_gap']:+.3f}")
eo_f = [v["EO_fixed"] for v in win.values()]
eo_m = [v["EO_matched"] for v in win.values()]
spread_f, spread_m = max(eo_f) - min(eo_f), max(eo_m) - min(eo_m)
res["window_sensitivity"] = {"windows": win, "spread_fixed": spread_f, "spread_matched": spread_m,
                             "K4.4_threshold_effect": bool(spread_m <= 0.5 * spread_f)}

# ---------------- criteria
allg = [(c, g, v) for c in ["D1", "D3"] for g, v in res[c]["groups"].items()]
k41 = any(v["fixed_threshold"][k]["sig_bonf"] for _, _, v in allg for k in ["DP", "EO"])
c_, g_, v_ = max(allg, key=lambda t: abs(t[2]["fixed_threshold"]["EO"]["est"]))
eo0 = v_["fixed_threshold"]["EO"]["est"]
un = v_["mitigation"]["unawareness"]
k42 = bool(abs(un["EO"]) <= 0.5 * abs(eo0) and res[c_]["auc"] - un["auc"] <= 0.01)
k43 = {nm: bool(abs(mv["EO"]) <= 0.05 and mv["balanced_acc_loss"] <= 0.02) for nm, mv in v_["mitigation"].items()}
res["criteria"] = {"K4.1": bool(k41), "largest_EO_group": f"{c_}/{g_}", "EO_unmitigated": eo0,
                   "K4.2": k42, "K4.3_each": k43, "K4.3": any(k43.values()),
                   "K4.4": res["window_sensitivity"]["K4.4_threshold_effect"],
                   "spread_fixed": spread_f, "spread_matched": spread_m}
save("rq4_results.json", res)
log("RQ4 criteria:", res["criteria"])
log("RQ4 done")
