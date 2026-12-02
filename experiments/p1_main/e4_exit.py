"""Exploratory analysis E4: exit from the firm within one year on BGH (yrtoquit == 1), see EXPLORATORY_PLAN.md.
Training ≤ 1983 (1984 is a gap year), test 1985–87; tuning: inner training ≤ 1982, validation 1983; 15 Optuna trials."""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from p1common import BGH_BASE, _bgh_frame, boot_ci, clean_params, dedupe, log, make_model, save, suggest

optuna.logging.set_verbosity(optuna.logging.WARNING)
NJ = int(os.environ.get("NJOBS", "8"))
MODELS = ["LR", "EBM", "RF", "LightGBM", "XGBoost", "CatBoost", "MLP"]
BLACK = ["RF", "LightGBM", "XGBoost", "CatBoost", "MLP"]

d = _bgh_frame()
d = d[d.rating.notna() & (d.year <= 87)].copy()
d["rating_now"] = pd.to_numeric(d.rating, errors="coerce")
y = (pd.to_numeric(d.yrtoquit, errors="coerce") == 1).astype(int).to_numpy()
X = d[BGH_BASE + ["lag_rating", "rating_now"]].apply(pd.to_numeric, errors="coerce").astype(float)
X = dedupe(pd.concat([X, pd.get_dummies(d["function"], prefix="f", dtype=float)], axis=1)).reset_index(drop=True)
yr = d.year.astype(int).to_numpy()
tr, te, inn, val = yr <= 83, yr >= 85, yr <= 82, yr == 83
log(f"E4 exit: n={len(y)} pos={y.mean():.3f}; train {tr.sum()} (pos {y[tr].mean():.3f}) test {te.sum()} (pos {y[te].mean():.3f})")
res = {"note": "Exploratory; not pre-registered.", "n_train": int(tr.sum()), "n_test": int(te.sum()),
       "pos_rate_train": float(y[tr].mean()), "pos_rate_test": float(y[te].mean()), "models": {}, "params": {}}
P = {}
for name in MODELS:
    t0 = time.time()
    if name in ("LR", "EBM"):
        grid = [{"C": float(c)} for c in np.logspace(-3, 1, 9)] if name == "LR" else [{"interactions": k} for k in (0, 10, 25)]
        sc = [roc_auc_score(y[val], make_model(name, g, 0, NJ).fit(X[inn], y[inn]).predict_proba(X[val])[:, 1]) for g in grid]
        bp, bv = grid[int(np.argmax(sc))], max(sc)
    else:
        def obj(trial):
            pp = clean_params(name, suggest(trial, name))
            trial.set_user_attr("p", pp)
            return roc_auc_score(y[val], make_model(name, pp, 0, NJ).fit(X[inn], y[inn]).predict_proba(X[val])[:, 1])
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        st.optimize(obj, n_trials=15, timeout=240, catch=(Exception,))
        bp, bv = st.best_trial.user_attrs["p"], st.best_value
    m = make_model(name, bp, 0, NJ).fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    P[name] = (m, p)
    lo, hi, _ = boot_ci(lambda ix: roc_auc_score(y[te][ix], p[ix]), int(te.sum()), B=1000, seed=0)
    res["params"][name] = {"params": bp, "val_auc": bv}
    res["models"][name] = {"auc": float(roc_auc_score(y[te], p)), "auc_ci": [lo, hi], "pr_auc": float(average_precision_score(y[te], p)),
                           "val_auc": bv, "seconds": time.time() - t0}
    log(f"E4 {name}: val={bv:.3f} test AUC={res['models'][name]['auc']:.3f} [{lo:.3f}, {hi:.3f}] ({time.time() - t0:.0f}s)")
    save("e4_exit.json", res)
bb = max(BLACK, key=lambda n: res["params"][n]["val_auc"])
yt = y[te]
diff = lambda ix: roc_auc_score(yt[ix], P[bb][1][ix]) - roc_auc_score(yt[ix], P["EBM"][1][ix])
lo, hi, _ = boot_ci(diff, len(yt), B=1000, seed=1)
res["best_blackbox_by_val"] = bb
res["bestbb_minus_EBM"] = {"diff": float(diff(np.arange(len(yt)))), "ci": [lo, hi]}
# global explanation (TreeSHAP, LightGBM) and EBM terms
mL = P["LightGBM"][0]
Xte = X[te].reset_index(drop=True)
sv = np.asarray(mL.predict(Xte, pred_contrib=True))[:, :-1]
imp = pd.Series(np.abs(sv).mean(0), X.columns).sort_values(ascending=False)
res["treeshap_top10"] = imp.head(10).round(4).to_dict()
j = list(X.columns).index("rating_now")
res["rating_now_shap_by_rating"] = {str(int(r)): float(sv[Xte["rating_now"].to_numpy() == r, j].mean())
                                    for r in sorted(Xte["rating_now"].dropna().unique())}
# fairness at the fixed training-base-rate threshold
thr = np.quantile(mL.predict_proba(X[tr])[:, 1], 1 - y[tr].mean())
yh = P["LightGBM"][1] >= thr
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(yt), len(yt)) for _ in range(1000)]
AB = 0.05 / 4
fair = {}
for g, col in [("sex_female_vs_male", "female"), ("race_white_vs_nonwhite", "white")]:
    v = Xte[col].to_numpy()
    g1, g0 = v == 1, v == 0

    def st_(ix=None):
        a, b, yy, hh = (g1, g0, yt, yh) if ix is None else (g1[ix], g0[ix], yt[ix], yh[ix])
        return np.array([hh[a].mean() - hh[b].mean(), hh[a & (yy == 1)].mean() - hh[b & (yy == 1)].mean()])
    est = st_()
    bs = np.array([st_(ix) for ix in idx])
    cb = np.nanpercentile(bs, [100 * AB / 2, 100 * (1 - AB / 2)], axis=0)
    fair[g] = {"DP": float(est[0]), "DP_ci_bonf": cb[:, 0].tolist(), "EO": float(est[1]), "EO_ci_bonf": cb[:, 1].tolist(),
               "base_rate_g1": float(yt[g1].mean()), "base_rate_g0": float(yt[g0].mean())}
    log(f"E4 fairness {g}: DP={est[0]:+.3f} {np.round(cb[:, 0], 3)} EO={est[1]:+.3f} {np.round(cb[:, 1], 3)} "
        f"base {yt[g1].mean():.3f}/{yt[g0].mean():.3f}")
res["fairness_lightgbm"] = fair
res["selection_rate"] = float(yh.mean())
save("e4_exit.json", res)
log(f"E4 best bb={bb}, bb-EBM={res['bestbb_minus_EBM']['diff']:+.4f} {np.round([lo, hi], 4)}; top SHAP {list(imp.index[:5])}")
log("E4 done")
