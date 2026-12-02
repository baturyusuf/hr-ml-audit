"""Stage 2 / RQ1: accuracy and the price of interpretability (ANALYSIS_PLAN.md §2).
Sections resume where they stopped: tuned settings in results/rq1_params.json, predictions in cache/."""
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
from scipy.stats import friedmanchisquare, studentized_range
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from p1common import HERE, RESULTS, boot_ci, clean_params, get_dataset, load_json, log, make_model, save, suggest

optuna.logging.set_verbosity(optuna.logging.WARNING)
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
NJ = int(os.environ.get("NJOBS", "10"))
MODELS = ["LR", "EBM", "RF", "LightGBM", "XGBoost", "CatBoost", "MLP"]
BLACK = ["RF", "LightGBM", "XGBoost", "CatBoost", "MLP"]
DATASETS = ["D1", "D2", "D3"]
SEEDS = range(5)
PFILE = "rq1_params.json"
params = load_json(PFILE) if os.path.exists(os.path.join(RESULTS, PFILE)) else {}


def proba(m, X):
    return m.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- 1. tuning
DATA = {c: get_dataset(c) for c in DATASETS}
for c, D in DATA.items():
    log(f"{c}: train {D['Xtr'].shape} test {D['Xte'].shape} inner {D['Xin'].shape} val {D['Xval'].shape} "
        f"pos tr/te {D['ytr'].mean():.3f}/{D['yte'].mean():.3f}")
    if "dropped" in D:
        log(f"   dropped dead: {len(D['dropped']['dead_in_train_window'])} in train window, "
            f"{len(D['dropped']['dead_in_test_only'])} only in test weeks")

for c, D in DATA.items():
    for name in MODELS:
        key = f"{c}/{name}"
        if key in params:
            continue
        t0 = time.time()
        if name == "LR":
            grid = [{"C": float(C)} for C in np.logspace(-3, 1, 9)]
        elif name == "EBM":
            grid = [{"interactions": k} for k in (0, 10, 25)]
        else:
            grid = None
        if grid is not None:
            scores = []
            for p in grid:
                m = make_model(name, p, 0, NJ).fit(D["Xin"], D["yin"])
                scores.append(roc_auc_score(D["yval"], proba(m, D["Xval"])))
            best = int(np.argmax(scores))
            params[key] = {"params": grid[best], "val_auc": scores[best], "n_trials": len(grid),
                           "seconds": time.time() - t0}
        else:
            def objective(trial):
                p = clean_params(name, suggest(trial, name))
                trial.set_user_attr("params", p)
                m = make_model(name, p, 0, NJ).fit(D["Xin"], D["yin"])
                return roc_auc_score(D["yval"], proba(m, D["Xval"]))

            st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
            st.optimize(objective, n_trials=25, timeout=360, catch=(Exception,))
            done = [t for t in st.trials if t.value is not None]
            params[key] = {"params": st.best_trial.user_attrs["params"], "val_auc": st.best_value,
                           "n_trials": len(done), "seconds": time.time() - t0}
        save(PFILE, params)
        log(f"tuned {key}: val AUC {params[key]['val_auc']:.4f} ({params[key]['n_trials']} trials, "
            f"{params[key]['seconds']:.0f}s) {params[key]['params']}")


# ---------------------------------------------------------------- 2. final fits (5 seeds)
def ordered_logit(D):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    cols = [c for c in D["Xtr"].columns if not c.startswith("f_")]
    fcols = [c for c in D["Xtr"].columns if c.startswith("f_")][1:]  # drop one dummy (collinear with thresholds)
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(D["Xtr"][cols])
    sc = StandardScaler().fit(imp.transform(D["Xtr"][cols]))
    T = lambda X: np.hstack([sc.transform(imp.transform(X[cols])), X[fcols].to_numpy()])
    keep = np.std(T(D["Xtr"]), 0) > 0
    om = OrderedModel(D["rtr"].astype(int), T(D["Xtr"])[:, keep], distr="logit")
    r = om.fit(method="bfgs", maxiter=2000, disp=False)
    return np.asarray(r.model.predict(r.params, exog=T(D["Xte"])[:, keep]))[:, 0], bool(r.mle_retvals.get("converged", False))


fit_time = {}
for c, D in DATA.items():
    for name in MODELS:
        f = os.path.join(CACHE, f"rq1_{c}_{name}.npz")
        if os.path.exists(f):
            continue
        P, secs = [], []
        for s in (SEEDS if name != "LR" else [0]):
            t0 = time.time()
            m = make_model(name, params[f"{c}/{name}"]["params"], s, NJ).fit(D["Xtr"], D["ytr"])
            secs.append(time.time() - t0)
            P.append(proba(m, D["Xte"]))
        np.savez_compressed(f, P=np.array(P), secs=np.array(secs))
        log(f"fit {c}/{name}: {len(P)} seeds, {np.mean(secs):.1f}s/fit, test AUC mean-pred "
            f"{roc_auc_score(D['yte'], np.mean(P, 0)):.4f}")
    if c == "D1":
        f = os.path.join(CACHE, "rq1_D1_OrdLogit.npz")
        if not os.path.exists(f):
            try:
                t0 = time.time()
                p, conv = ordered_logit(D)
                np.savez_compressed(f, P=p[None, :], secs=np.array([time.time() - t0]), converged=conv)
                log(f"fit D1/OrdLogit: AUC {roc_auc_score(D['yte'], p):.4f} converged={conv}")
            except Exception as e:  # noqa
                log(f"OrdLogit failed: {e!r}")

# ---------------------------------------------------------------- 3. evaluation
res = {"datasets": {}, "params": params}
blocks = []
for c, D in DATA.items():
    y, per = D["yte"], D["pte"]
    names = MODELS + (["OrdLogit"] if c == "D1" and os.path.exists(os.path.join(CACHE, "rq1_D1_OrdLogit.npz")) else [])
    preds, R = {}, {}
    for name in names:
        z = np.load(os.path.join(CACHE, f"rq1_{c}_{name}.npz"))
        P = z["P"]
        p = P.mean(0)
        preds[name] = p
        seed_auc = [roc_auc_score(y, q) for q in P]
        lo, hi, _ = boot_ci(lambda ix: roc_auc_score(y[ix], p[ix]), len(y), B=1000, seed=0)
        R[name] = {"auc": roc_auc_score(y, p), "auc_ci": [lo, hi], "auc_seed_mean": float(np.mean(seed_auc)),
                   "auc_seed_sd": float(np.std(seed_auc, ddof=1)) if len(seed_auc) > 1 else 0.0,
                   "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
                   "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "fit_seconds": float(z["secs"].mean()),
                   "val_auc": params.get(f"{c}/{name}", {}).get("val_auc"),
                   "auc_by_period": {str(t): roc_auc_score(y[per == t], p[per == t]) for t in sorted(np.unique(per))}}
    best_bb = max(BLACK, key=lambda n: params[f"{c}/{n}"]["val_auc"])
    top_test = max(MODELS, key=lambda n: R[n]["auc"])

    def paired(a, b):
        d0 = roc_auc_score(y, preds[a]) - roc_auc_score(y, preds[b])
        lo, hi, _ = boot_ci(lambda ix: roc_auc_score(y[ix], preds[a][ix]) - roc_auc_score(y[ix], preds[b][ix]),
                            len(y), B=1000, seed=1)
        return {"diff": d0, "ci": [lo, hi]}

    comp = {f"{n}-EBM": paired(n, "EBM") for n in BLACK + ["LR"]}
    comp["EBM-LR"] = paired("EBM", "LR")
    res["datasets"][c] = {"n_train": len(D["ytr"]), "n_test": len(y), "p": D["Xtr"].shape[1],
                          "pos_rate_test": float(y.mean()), "models": R, "best_blackbox_by_val": best_bb,
                          "best_model_on_test": top_test, "paired": comp, "dropped": D.get("dropped")}
    for t in sorted(np.unique(per)):
        blocks.append({"block": f"{c}/{t}", **{n: R[n]["auc_by_period"][str(t)] for n in MODELS}})
    log(f"{c}: " + "  ".join(f"{n}={R[n]['auc']:.4f}" for n in names) + f" | best bb (val)={best_bb}")
    log(f"   {best_bb}-EBM = {comp[best_bb + '-EBM']['diff']:+.4f} CI {np.round(comp[best_bb + '-EBM']['ci'], 4)}; "
        f"EBM-LR = {comp['EBM-LR']['diff']:+.4f}")

B = pd.DataFrame(blocks).set_index("block")
ranks = B.rank(axis=1, ascending=False)
k, N = len(MODELS), len(B)
fr = friedmanchisquare(*[B[m] for m in MODELS])
q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
CD = q * np.sqrt(k * (k + 1) / (6 * N))
avg = ranks.mean().sort_values()
res["friedman"] = {"blocks": B.round(4).to_dict(orient="index"), "avg_rank": avg.to_dict(), "chi2": fr.statistic,
                   "p": fr.pvalue, "nemenyi_cd": CD, "N": N, "k": k}
log(f"Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.4g}; CD={CD:.2f}; avg ranks {avg.round(2).to_dict()}")

# criteria
d = res["datasets"]
k11 = d["D1"]["models"][d["D1"]["best_model_on_test"]]["auc"] >= 0.78 and \
    d["D3"]["models"][d["D3"]["best_model_on_test"]]["auc"] >= 0.78 and \
    d["D2"]["models"][d["D2"]["best_model_on_test"]]["auc"] >= 0.75
k12_each = {c: bool(d[c]["paired"][d[c]["best_blackbox_by_val"] + "-EBM"]["diff"] <= 0.01 and
                    d[c]["paired"][d[c]["best_blackbox_by_val"] + "-EBM"]["ci"][1] <= 0.02) for c in DATASETS}
k13 = bool(fr.pvalue < 0.05 and (avg["EBM"] - avg.min()) < CD)
k14_each = {c: bool(d[c]["paired"]["EBM-LR"]["diff"] >= 0.01) for c in DATASETS}
res["criteria"] = {"K1.1": bool(k11), "K1.2_each": k12_each, "K1.2": sum(k12_each.values()) >= 2,
                   "K1.3": k13, "K1.3_note": "Friedman p<0.05 and EBM within CD of best", "K1.4_each": k14_each,
                   "K1.4": sum(k14_each.values()) >= 2}
save("rq1_results.json", res)
log("criteria:", res["criteria"])

# ---------------------------------------------------------------- 4. employee-grouped CV (BGH)
GFILE = "rq1_groupcv.json"
gcv = load_json(GFILE) if os.path.exists(os.path.join(RESULTS, GFILE)) else {}
for c in ["D1", "D2"]:
    D = DATA[c]
    if c in gcv:
        continue
    X, y, g = D["Xall"], D["yall"], D["gall"]
    if c == "D2":  # keep the same rows as the temporal setting's universe (all years with a label)
        pass
    out = {}
    for name in MODELS:
        aucs = []
        for tr, te in GroupKFold(5).split(X, y, g):
            m = make_model(name, params[f"{c}/{name}"]["params"], 0, NJ).fit(X.iloc[tr], y[tr])
            aucs.append(roc_auc_score(y[te], proba(m, X.iloc[te])))
        out[name] = {"mean": float(np.mean(aucs)), "sd": float(np.std(aucs, ddof=1)), "folds": aucs,
                     "temporal_auc": res["datasets"][c]["models"][name]["auc"]}
        log(f"groupCV {c}/{name}: {np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f} (temporal {out[name]['temporal_auc']:.4f})")
    gcv[c] = out
    save(GFILE, gcv)
log("RQ1 done")
