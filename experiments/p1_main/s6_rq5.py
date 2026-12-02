"""Aşama 6 / RQ5: güvenilir karar, kalibrasyon ve zaman kaymasına uyarlanmış conformal (ANALYSIS_PLAN.md §6)."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from p1common import D3_TEST, D3_TRAIN, D4_TEST, ece, get_dataset, load_bgh, load_cc, load_json, log, make_model, save

NJ = int(os.environ.get("NJOBS", "12"))
PAR = load_json("rq1_params.json")
ALPHA = 0.10


def setup(code):
    """Returns proper-train X/y, list of (period, X, y) with the calibration period first, model params."""
    if code == "D1":
        X, y, yr, _ = load_bgh("top")
        tr = yr <= 83
        per = [84, 85, 86, 87, 88]
        return X[tr], y[tr], [(p, X[yr == p], y[yr == p]) for p in per], PAR["D1/LightGBM"]["params"]
    if code == "D3":
        D = get_dataset("D3")
        fts = list(D["Xtr"].columns)
        X, y, wk = load_cc("2019")
        per = [D3_TRAIN[-1]] + D3_TEST
        return D["Xin"], D["yin"], [(p, X.loc[wk == p, fts], y[wk == p]) for p in per], PAR["D3/LightGBM"]["params"]
    if code == "D4":
        D = get_dataset("D4")
        fts = list(D["Xtr"].columns)
        X, y, wk = load_cc("2020")
        trm = D["ptr"] == "2020-02-14"
        per = ["2020-02-21"] + D4_TEST
        return D["Xtr"][trm], D["ytr"][trm], [(p, X.loc[wk == p, fts], y[wk == p]) for p in per], {}
    raise ValueError(code)


def lac_scores(p, y):
    return 1 - np.where(y == 1, p, 1 - p)


def wquantile(s, w, level):
    """Weighted conformal quantile with the test point's unit mass at +inf (Barber et al. 2023)."""
    o = np.argsort(s)
    s, w = s[o], w[o]
    cw = np.cumsum(w) / (w.sum() + 1.0)
    i = np.searchsorted(cw, level, side="left")
    return s[i] if i < len(s) else np.inf


def sets(p, q1, q0):
    """Prediction set membership: label 1 included if 1-p <= q1; label 0 if p <= q0."""
    return (1 - p) <= q1, p <= q0


def evaluate(in1, in0, y):
    cov = np.where(y == 1, in1, in0)
    return {"coverage": float(cov.mean()), "set_size": float((in1.astype(int) + in0).mean()),
            "coverage_y1": float(cov[y == 1].mean()), "coverage_y0": float(cov[y == 0].mean()),
            "empty_rate": float((~in1 & ~in0).mean())}


res = {}
for code in ["D1", "D3", "D4"]:
    Xp, yp, periods, lp = setup(code)
    m = make_model("LightGBM", lp, 0, NJ).fit(Xp, yp)
    P = [(t, m.predict_proba(X)[:, 1], yy) for t, X, yy in periods]
    cal_t, pc, yc = P[0]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pc, yc)
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(C=1e6).fit(lg(pc)[:, None], yc)
    R = {"calibration_period": str(cal_t), "n_proper_train": int(len(yp)), "periods": {}}
    for i, (t, p, y) in enumerate(P[1:], start=1):
        cal = {}
        for nm, pp in [("raw", p), ("platt", platt.predict_proba(lg(p)[:, None])[:, 1]), ("isotonic", iso.predict(p))]:
            cal[nm] = {"ece": ece(pp, y), "brier": float(brier_score_loss(y, pp)), "logloss": float(log_loss(y, np.clip(pp, 1e-6, 1 - 1e-6)))}
        # exploratory (not pre-registered): isotonic refitted on the previous period
        tp, pprev, yprev = P[i - 1]
        cal["isotonic_rolling_exploratory"] = {"ece": ece(IsotonicRegression(out_of_bounds="clip").fit(pprev, yprev).predict(p), y)}
        conf = {}
        # S: standard split (calibration period only)
        sS = lac_scores(pc, yc)
        nS = len(sS)
        qS = np.quantile(sS, min(1.0, np.ceil((nS + 1) * (1 - ALPHA)) / nS), method="higher")
        conf["S"] = evaluate(*sets(p, qS, qS), y)
        q1 = np.quantile(sS[yc == 1], min(1.0, np.ceil(((yc == 1).sum() + 1) * (1 - ALPHA)) / (yc == 1).sum()), method="higher")
        q0 = np.quantile(sS[yc == 0], min(1.0, np.ceil(((yc == 0).sum() + 1) * (1 - ALPHA)) / (yc == 0).sum()), method="higher")
        conf["S_mondrian"] = evaluate(*sets(p, q1, q0), y)
        # R: rolling, previous period only
        sR = lac_scores(pprev, yprev)
        nR = len(sR)
        qR = np.quantile(sR, min(1.0, np.ceil((nR + 1) * (1 - ALPHA)) / nR), method="higher")
        conf["R"] = evaluate(*sets(p, qR, qR), y)
        r1 = np.quantile(sR[yprev == 1], min(1.0, np.ceil(((yprev == 1).sum() + 1) * (1 - ALPHA)) / (yprev == 1).sum()), method="higher")
        r0 = np.quantile(sR[yprev == 0], min(1.0, np.ceil(((yprev == 0).sum() + 1) * (1 - ALPHA)) / (yprev == 0).sum()), method="higher")
        conf["R_mondrian"] = evaluate(*sets(p, r1, r0), y)
        # W: all labelled non-training periods up to t-1, weight 0.5^age
        S_all, W_all, Y_all = [], [], []
        for j in range(i):
            tj, pj, yj = P[j]
            S_all.append(lac_scores(pj, yj))
            W_all.append(np.full(len(yj), 0.5 ** (i - j)))
            Y_all.append(yj)
        S_all, W_all, Y_all = map(np.concatenate, (S_all, W_all, Y_all))
        qW = wquantile(S_all, W_all, 1 - ALPHA)
        conf["W"] = evaluate(*sets(p, qW, qW), y)
        w1 = wquantile(S_all[Y_all == 1], W_all[Y_all == 1], 1 - ALPHA)
        w0 = wquantile(S_all[Y_all == 0], W_all[Y_all == 0], 1 - ALPHA)
        conf["W_mondrian"] = evaluate(*sets(p, w1, w0), y)
        R["periods"][str(t)] = {"n": int(len(y)), "base_rate": float(y.mean()), "mean_pred": float(p.mean()),
                                "auc": float(roc_auc_score(y, p)), "calibration": cal, "conformal": conf}
        log(f"{code} {t}: base={y.mean():.3f} pred={p.mean():.3f} AUC={roc_auc_score(y, p):.3f} ECE raw/iso={cal['raw']['ece']:.3f}/"
            f"{cal['isotonic']['ece']:.3f} | cov S={conf['S']['coverage']:.3f} R={conf['R']['coverage']:.3f} W={conf['W']['coverage']:.3f} "
            f"| size S={conf['S']['set_size']:.3f} R={conf['R']['set_size']:.3f} W={conf['W']['set_size']:.3f}")
    meth = ["S", "R", "W", "S_mondrian", "R_mondrian", "W_mondrian"]
    R["summary"] = {mm: {"worst_coverage": min(v["conformal"][mm]["coverage"] for v in R["periods"].values()),
                         "mean_set_size": float(np.mean([v["conformal"][mm]["set_size"] for v in R["periods"].values()])),
                         "worst_coverage_y1": min(v["conformal"][mm]["coverage_y1"] for v in R["periods"].values()),
                         "worst_coverage_y0": min(v["conformal"][mm]["coverage_y0"] for v in R["periods"].values())} for mm in meth}
    R["max_isotonic_ece"] = max(v["calibration"]["isotonic"]["ece"] for v in R["periods"].values())
    res[code] = R
    log(f"{code} summary: " + "  ".join(f"{k}: worst={v['worst_coverage']:.3f} size={v['mean_set_size']:.3f}" for k, v in R["summary"].items()))
    save("rq5_results.json", res)

k51 = all(res[c]["max_isotonic_ece"] <= 0.05 for c in ["D1", "D3"])
k52 = any(v["conformal"]["S"]["coverage"] < 0.87 for c in ["D1", "D4"] for v in res[c]["periods"].values())


def ok(mm):
    return all(res[c]["summary"][mm]["worst_coverage"] >= 0.88 and
               res[c]["summary"][mm]["mean_set_size"] - res[c]["summary"]["S"]["mean_set_size"] <= 0.15 for c in res)


res["criteria"] = {"K5.1": bool(k51), "K5.2": bool(k52), "K5.3_R": bool(ok("R")), "K5.3_W": bool(ok("W")),
                   "K5.3": bool(ok("R") or ok("W"))}
save("rq5_results.json", res)
log("RQ5 criteria:", res["criteria"])
log("RQ5 done")
