"""Exploratory analysis E1: group gaps in next-year promotion predictions (D2), with the RQ4 method
(EXPLORATORY_PLAN.md)."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from p1common import ece, get_dataset, load_json, log, make_model, save

NJ = int(os.environ.get("NJOBS", "6"))
B, N_COMP = 1000, 4
AB = 0.05 / N_COMP
lp = load_json("rq1_params.json")["D2/LightGBM"]["params"]
D = get_dataset("D2")
Xtr, ytr, Xte, yte = D["Xtr"], D["ytr"], D["Xte"], D["yte"]
fts = list(Xtr.columns)


def grp(X):
    f, w = X["female"].to_numpy(), X["white"].to_numpy()
    return {"sex_female_vs_male": (f == 1, f == 0, ["female"]), "race_white_vs_nonwhite": (w == 1, w == 0, ["white"])}


def gaps(yh, y, g1, g0, ix=None):
    if ix is not None:
        yh, y, g1, g0 = yh[ix], y[ix], g1[ix], g0[ix]
    sr = lambda m: yh[m].mean() if m.any() else np.nan
    return np.array([sr(g1) - sr(g0), sr(g1 & (y == 1)) - sr(g0 & (y == 1)), sr(g1 & (y == 0)) - sr(g0 & (y == 0))])


def full(yh, y, g1, g0, seed):
    est = gaps(yh, y, g1, g0)
    rng = np.random.default_rng(seed)
    bs = np.array([gaps(yh, y, g1, g0, rng.integers(0, len(y), len(y))) for _ in range(B)])
    ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    cb = np.nanpercentile(bs, [100 * AB / 2, 100 * (1 - AB / 2)], axis=0)
    return {k: {"est": float(est[i]), "ci95": ci[:, i].tolist(), "ci_bonf": cb[:, i].tolist(),
                "sig_bonf": bool(abs(est[i]) >= 0.03 and (cb[0, i] > 0 or cb[1, i] < 0))}
            for i, k in enumerate(["DP", "EO", "FPR_diff"])}


m = make_model("LightGBM", lp, 0, NJ).fit(Xtr, ytr)
thr = np.quantile(m.predict_proba(Xtr)[:, 1], 1 - ytr.mean())
p = m.predict_proba(Xte)[:, 1]
yh = p >= thr
sv = np.asarray(m.predict(Xte, pred_contrib=True))[:, :-1]
last = D["ptr"] == 83
pl, yl = m.predict_proba(Xtr[last])[:, 1], ytr[last]
Gl = grp(Xtr[last].reset_index(drop=True))
Gt = grp(Xtr)
res = {"note": "Exploratory; not pre-registered.", "auc": float(roc_auc_score(yte, p)), "selection_rate": float(yh.mean()),
       "test_base_rate": float(yte.mean()), "groups": {}}
for i, (g, (g1, g0, prot)) in enumerate(grp(Xte).items()):
    diff = pd.Series(sv[g1].mean(0) - sv[g0].mean(0), fts)
    tot = float(diff.sum())
    top = diff.reindex(diff.abs().sort_values(ascending=False).index[:5])
    keep = [f for f in fts if f not in prot]
    mu = make_model("LightGBM", lp, 0, NJ).fit(Xtr[keep], ytr)
    pu = mu.predict_proba(Xte[keep])[:, 1]
    yu = pu >= np.quantile(mu.predict_proba(Xtr[keep])[:, 1], 1 - ytr.mean())
    t1, t0 = Gt[g][0], Gt[g][1]
    gl = np.where(t1, 1, np.where(t0, 0, -1))
    w = np.ones(len(ytr))
    for gv in (0, 1):
        for yv in (0, 1):
            cell = (gl == gv) & (ytr == yv)
            if cell.any():
                w[cell] = (gl == gv).mean() * (ytr == yv).mean() / cell.mean()
    mr = make_model("LightGBM", lp, 0, NJ).fit(Xtr, ytr, sample_weight=w)
    pr = mr.predict_proba(Xte)[:, 1]
    yr = pr >= np.quantile(mr.predict_proba(Xtr)[:, 1], 1 - ytr.mean())
    l1, l0 = Gl[g][0], Gl[g][1]
    tpr = (pl[yl == 1] >= thr).mean()
    yg = np.where(g1, p >= np.quantile(pl[l1 & (yl == 1)], 1 - tpr), p >= np.quantile(pl[l0 & (yl == 1)], 1 - tpr))
    ok = g1 | g0
    ba0 = balanced_accuracy_score(yte[ok], yh[ok])
    mit = {}
    for nm, yy, pp in [("unawareness", yu, pu), ("reweighing", yr, pr), ("group_thresholds", yg, p)]:
        gs = gaps(yy, yte, g1, g0)
        mit[nm] = {"DP": float(gs[0]), "EO": float(gs[1]), "auc": float(roc_auc_score(yte, pp)),
                   "balanced_acc_loss": float(ba0 - balanced_accuracy_score(yte[ok], yy[ok]))}
    q = {nm: {"n": int(mm.sum()), "base_rate": float(yte[mm].mean()), "mean_pred": float(p[mm].mean()),
              "auc": float(roc_auc_score(yte[mm], p[mm])), "ece": ece(p[mm], yte[mm])} for nm, mm in [("g1", g1), ("g0", g0)]}
    res["groups"][g] = {"fixed_threshold": full(yh, yte, g1, g0, i), "quality": q,
                        "shap_decomposition": {"logit_gap": tot, "own_share": float(diff[prot].sum() / tot) if abs(tot) > 1e-9 else None,
                                               "top5": top.round(4).to_dict()},
                        "mitigation": mit, "balanced_acc_unmitigated": float(ba0)}
    fx = res["groups"][g]["fixed_threshold"]
    log(f"E1 {g}: DP={fx['DP']['est']:+.3f} {np.round(fx['DP']['ci_bonf'], 3)} EO={fx['EO']['est']:+.3f} {np.round(fx['EO']['ci_bonf'], 3)} "
        f"base g1/g0={q['g1']['base_rate']:.3f}/{q['g0']['base_rate']:.3f} gap={tot:+.3f} own={res['groups'][g]['shap_decomposition']['own_share']} "
        f"top={top.round(3).to_dict()} | mit " + " ".join(f"{k}: EO={v['EO']:+.3f} BAloss={v['balanced_acc_loss']:+.3f}" for k, v in mit.items()))
save("e1_promo_fairness.json", res)
log("E1 done")
