"""Exploratory analyses E3 (rolling-origin evaluation) and E5 (accuracy across the COVID-19 break), see
EXPLORATORY_PLAN.md. The tuned settings of the main analysis (rq1_params.json) are reused unchanged; seed 0."""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range
from sklearn.metrics import roc_auc_score

from p1common import dead_features, get_dataset, load_bgh, load_cc, load_json, log, make_model, save

NJ = int(os.environ.get("NJOBS", "8"))
PAR = load_json("rq1_params.json")
MODELS = ["LR", "EBM", "RF", "LightGBM", "XGBoost", "CatBoost", "MLP"]


def run_models(Xtr, ytr, Xte, yte, src, per=None):
    out = {}
    for name in MODELS:
        t0 = time.time()
        m = make_model(name, PAR[f"{src}/{name}"]["params"], 0, NJ).fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        out[name] = {"auc": float(roc_auc_score(yte, p)), "seconds": time.time() - t0}
        if per is not None:
            out[name]["auc_by_period"] = {str(t): float(roc_auc_score(yte[per == t], p[per == t])) for t in sorted(np.unique(per))}
    return out


def summarise(R, bb):
    return {"aucs": {k: v["auc"] for k, v in R.items()}, "bestbb_minus_EBM": R[bb]["auc"] - R["EBM"]["auc"],
            "max_blackbox_minus_EBM": max(R[n]["auc"] for n in ["RF", "LightGBM", "XGBoost", "CatBoost", "MLP"]) - R["EBM"]["auc"],
            "EBM_minus_LR": R["EBM"]["auc"] - R["LR"]["auc"]}


res = {"note": "Exploratory; not pre-registered.", "E3": {"bgh": {}, "cc2019": {}}}
rq1 = load_json("rq1_results.json")
BB = {c: rq1["datasets"][c]["best_blackbox_by_val"] for c in ["D1", "D3"]}

# ---------------- E3a: BGH rolling origin
X, y, year, _ = load_bgh("top")
for t in [84, 85, 86, 87]:
    tr, te = year <= t, year == t + 1
    R = run_models(X[tr], y[tr], X[te], y[te], "D1")
    res["E3"]["bgh"][f"train<=19{t}->19{t + 1}"] = {**summarise(R, BB["D1"]), "n_train": int(tr.sum()), "n_test": int(te.sum())}
    log(f"E3 BGH <= {t} -> {t + 1}: " + " ".join(f"{k}={v['auc']:.3f}" for k, v in R.items()))
    save("e3_rolling_origin.json", res)

# ---------------- E3b: call centre 2019 rolling origin
Xc, yc, wk = load_cc("2019")
clean = ["2019-02-14", "2019-02-21", "2019-02-28", "2019-03-14", "2019-03-31", "2019-04-14", "2019-04-21", "2019-04-30"]
for k in range(4, len(clean)):
    trw, tew = clean[k - 4:k], clean[k]
    trm, tem = np.isin(wk, trw), wk == tew
    drop = set(dead_features(Xc, trm)) | set(dead_features(Xc, tem))
    keep = [c for c in Xc.columns if c not in drop]
    idx = np.sort(np.random.default_rng(0).choice(np.where(trm)[0], 30000, replace=False))
    R = run_models(Xc.iloc[idx][keep], yc[idx], Xc.loc[tem, keep], yc[tem], "D3")
    res["E3"]["cc2019"][f"{trw[0]}..{trw[-1]}->{tew}"] = {**summarise(R, BB["D3"]), "n_test": int(tem.sum()), "p": len(keep)}
    log(f"E3 CC -> {tew}: " + " ".join(f"{k_}={v['auc']:.3f}" for k_, v in R.items()))
    save("e3_rolling_origin.json", res)

blocks = pd.DataFrame([v["aucs"] for s in ["bgh", "cc2019"] for v in res["E3"][s].values()])
ranks = blocks.rank(axis=1, ascending=False).mean().sort_values()
fr = friedmanchisquare(*[blocks[m] for m in MODELS])
cd = studentized_range.ppf(0.95, len(MODELS), np.inf) / np.sqrt(2) * np.sqrt(len(MODELS) * (len(MODELS) + 1) / (6 * len(blocks)))
res["E3"]["friedman"] = {"avg_rank": ranks.to_dict(), "chi2": fr.statistic, "p": fr.pvalue, "cd": cd, "N": len(blocks)}
gaps = [v["bestbb_minus_EBM"] for s in ["bgh", "cc2019"] for v in res["E3"][s].values()]
res["E3"]["bestbb_minus_EBM_range"] = [min(gaps), max(gaps)]
log(f"E3 Friedman p={fr.pvalue:.3g} CD={cd:.2f} ranks={ranks.round(2).to_dict()} EBM gap range={np.round([min(gaps), max(gaps)], 4)}")
save("e3_rolling_origin.json", res)

# ---------------- E5: COVID break (D4), D3 parameters
D = get_dataset("D4")
R = run_models(D["Xtr"], D["ytr"], D["Xte"], D["yte"], "D3", per=D["pte"])
# in-period reference: 80/20 random split of the February training weeks
rng = np.random.default_rng(0)
msk = rng.random(len(D["ytr"])) < 0.8
Rref = run_models(D["Xtr"][msk], D["ytr"][msk], D["Xtr"][~msk], D["ytr"][~msk], "D3")
res["E5"] = {"test": R, "in_period_reference": {k: v["auc"] for k, v in Rref.items()},
             "n_train": int(len(D["ytr"])), "p": int(D["Xtr"].shape[1]), "dropped": {k: len(v) for k, v in D["dropped"].items()},
             "test_base_rate_by_week": {str(t): float(D["yte"][D["pte"] == t].mean()) for t in sorted(np.unique(D["pte"]))}}
log("E5 in-period: " + " ".join(f"{k}={v:.3f}" for k, v in res["E5"]["in_period_reference"].items()))
for name, v in R.items():
    log(f"E5 {name}: overall={v['auc']:.3f} by week " + " ".join(f"{t[-5:]}={a:.3f}" for t, a in v["auc_by_period"].items()))
save("e3_rolling_origin.json", {k: v for k, v in res.items() if k != "E5"})
save("e5_covid_accuracy.json", {"note": res["note"], **res["E5"]})
log("E3/E5 done")
