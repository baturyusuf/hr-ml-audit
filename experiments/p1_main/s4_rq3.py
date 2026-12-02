"""Stage 4 / RQ3: explanations and data quality (ANALYSIS_PLAN.md §4).
3a systemic dead features, 3b localisation of the real 2020 collapse (XAI and non-XAI methods),
3c interaction leak, 3d necessity filter. Each part writes its own JSON file and is skipped if that file exists."""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm, wasserstein_distance
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from p1common import BR_STORAGE, RESULTS, TA, TG, dedupe, load_bgh, log, make_model, save

NJ = int(os.environ.get("NJOBS", "6"))
PILOT = {}  # LightGBM settings of the pilot study (defaults in make_model)
N_TRAIN, N_PER, MIN_ROWS = 60000, 3000, 1000


def gbm(seed=0, n=300):
    return make_model("LightGBM", {"n_estimators": n}, seed, NJ)


def shap_lgb(m, X):
    return np.asarray(m.predict(X, pred_contrib=True))[:, :-1]


def load_ready(stem):
    tr = dedupe(pd.read_parquet(os.path.join(BR_STORAGE, "1", f"{stem}_treino.parquet")))
    te = dedupe(pd.read_parquet(os.path.join(BR_STORAGE, "1", f"{stem}_teste.parquet")))
    return tr, te


def exists(name):
    return os.path.exists(os.path.join(RESULTS, name))


def auc(m, X, y):
    return roc_auc_score(y, m.predict_proba(X)[:, 1])


# ================================================================ 3a systemic dead features
if not exists("rq3a_dead_features.json"):
    from sklearn.linear_model import LogisticRegression  # noqa
    out = {}
    for stem, tgt in [("grupoG1PeriodoBinario", TG), ("grupoG1PeriodoBinario_0", TG), ("grupoG1PeriodoBinario_1", TG),
                      ("grupoG1PeriodoBinario_2", TG), ("featuresAbs", TA), ("featuresAbs_0", TA), ("featuresAbs_1", TA),
                      ("featuresAbs_2", TA), ("featuresAbs_3", TA)]:
        t0 = time.time()
        tr, te = load_ready(stem)
        feats = [c for c in tr.columns if c in te.columns and c not in {TG, TA, "dataFim", "userId"}]
        tr = tr.sample(N_TRAIN, random_state=0) if len(tr) > N_TRAIN else tr
        Xtr, ytr = tr[feats].astype(float), tr[tgt].astype(int).to_numpy()
        Xte, yte = te[feats].astype(float), te[tgt].astype(int).to_numpy()
        dead = [c for c in feats if Xte[c].nunique(dropna=False) <= 1 < Xtr[c].nunique(dropna=False)]
        m = gbm().fit(Xtr, ytr)
        gain = pd.Series(m.booster_.feature_importance("gain"), feats)
        gain = gain / gain.sum()
        lr = make_model("LR", {"C": 0.1}, 0, NJ).fit(Xtr, ytr)
        alive = [c for c in feats if c not in set(dead)]
        m2 = gbm().fit(Xtr[alive], ytr)
        out[stem] = {"target": tgt, "n_train_used": len(Xtr), "n_test": len(Xte), "p": len(feats), "n_dead_in_test": len(dead),
                     "gain_share_on_dead": float(gain[dead].sum()), "auc_gbm": auc(m, Xte, yte), "auc_lr": auc(lr, Xte, yte),
                     "auc_gbm_dead_removed": auc(m2, Xte[alive], yte),
                     "top_dead_by_gain": gain[dead].sort_values(ascending=False).head(5).round(4).to_dict()}
        log(f"3a {stem}: dead={len(dead)} gain_on_dead={out[stem]['gain_share_on_dead']:.3f} GBM={out[stem]['auc_gbm']:.3f} "
            f"LR={out[stem]['auc_lr']:.3f} GBM(dead removed)={out[stem]['auc_gbm_dead_removed']:.3f} ({time.time() - t0:.0f}s)")
    save("rq3a_dead_features.json", out)


# ================================================================ 3b localisation on the real collapse
def wdist(A, B):
    return np.array([wasserstein_distance(A[:, j], B[:, j]) for j in range(A.shape[1])])


def psi(a, b, nb=10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb_ = np.isnan(a), np.isnan(b)
    edges = np.unique(np.nanquantile(a, np.linspace(0, 1, nb + 1))) if (~na).any() else np.array([0.0])
    inner = edges[1:-1]
    ia = np.where(na, -1, np.searchsorted(inner, np.nan_to_num(a), side="right"))
    ib = np.where(nb_, -1, np.searchsorted(inner, np.nan_to_num(b), side="right"))
    cats = np.union1d(ia, ib)
    pa = np.array([(ia == c).mean() for c in cats]) + 1e-4
    pb = np.array([(ib == c).mean() for c in cats]) + 1e-4
    return float(((pa - pb) * np.log(pa / pb)).sum())


if not exists("rq3b_localisation.json"):
    rows = {}
    for stem in ["featuresAbs_0", "featuresAbs_1", "featuresAbs_2", "featuresAbs_3"]:
        t0 = time.time()
        a, b = load_ready(stem)
        feats = [c for c in a.columns if c in b.columns and c not in {TA, TG, "dataFim", "userId"}]
        a = a.sample(N_TRAIN, random_state=0) if len(a) > N_TRAIN else a
        Xtr, ytr, ptr = a[feats].astype(float).reset_index(drop=True), a[TA].astype(int).to_numpy(), a.dataFim.astype(str).to_numpy()
        Xte, yte = b[feats].astype(float).reset_index(drop=True), b[TA].astype(int).to_numpy()
        m0 = gbm().fit(Xtr, ytr)
        base = auc(m0, Xte, yte)
        periods = [p for p in sorted(pd.unique(ptr)) if (ptr == p).sum() >= MIN_ROWS]
        pool = Xtr[ptr == periods[-1]]
        rng = np.random.default_rng(0)
        harm = {}
        for f in feats:
            Xr = Xte.copy()
            Xr[f] = rng.choice(pool[f].to_numpy(), len(Xr))
            harm[f] = auc(m0, Xr, yte) - base
        harm = pd.Series(harm).sort_values(ascending=False)
        truth = harm[harm >= 0.01].index.tolist()
        k = min(5, len(truth))
        ref = pool.sample(min(N_PER, len(pool)), random_state=0)
        cur = Xte.sample(min(N_PER, len(Xte)), random_state=0)
        sr, sc = shap_lgb(m0, ref), shap_lgb(m0, cur)
        gain = m0.booster_.feature_importance("gain").astype(float)
        gain = gain / gain.sum()
        fa, fb = ref.fillna(-1e9).to_numpy(), cur.fillna(-1e9).to_numpy()
        ks = np.array([ks_2samp(fa[:, j], fb[:, j]).statistic for j in range(len(feats))])
        ps = np.array([psi(ref.iloc[:, j], cur.iloc[:, j]) for j in range(len(feats))])
        yA = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
        advm = gbm(n=200).fit(pd.concat([ref, cur]), yA)
        adv_auc = float(np.mean([roc_auc_score(yA[te_], gbm(n=200).fit(pd.concat([ref, cur]).iloc[tr_], yA[tr_])
                                               .predict_proba(pd.concat([ref, cur]).iloc[te_])[:, 1])
                                 for tr_, te_ in [(np.arange(len(yA)) % 2 == 0, np.arange(len(yA)) % 2 == 1)]]))
        esm = gbm(n=200).fit(pd.DataFrame(np.vstack([sr, sc]), columns=feats), yA)
        const_te = np.array([Xte[c].nunique(dropna=False) <= 1 < Xtr[c].nunique(dropna=False) for c in feats], float)
        R = {"shap_shift": wdist(sr, sc), "explanation_shift": esm.booster_.feature_importance("gain").astype(float),
             "ks": ks, "ks_x_imp": ks * gain, "psi_x_imp": ps * gain,
             "adversarial": advm.booster_.feature_importance("gain").astype(float),
             "const_x_imp": const_te * gain + 1e-12 * gain}
        R = {n: pd.Series(v, feats) for n, v in R.items()}
        prec, repair, top5 = {}, {}, {}
        for n, r in R.items():
            order = r.sort_values(ascending=False).index.tolist()
            prec[n] = len(set(order[:k]) & set(truth)) / k if k else None
            keep = [f for f in feats if f not in set(order[:5])]
            repair[n] = auc(gbm().fit(Xtr[keep], ytr), Xte[keep], yte) - base
            top5[n] = order[:5]
        pred_psi = psi(m0.predict_proba(ref)[:, 1], m0.predict_proba(cur)[:, 1])
        rows[stem] = {"auc_collapsed": base, "n_truth": len(truth), "k": k, "truth_top": harm.head(8).round(4).to_dict(),
                      "precision_at_k": prec, "repair_gain_top5": repair, "top5": top5,
                      "detection": {"prediction_score_psi": pred_psi, "adversarial_auc_halfsplit": adv_auc,
                                    "n_const_in_test": int(const_te.sum()),
                                    "total_shap_shift": float(R["shap_shift"].sum())}}
        log(f"3b {stem}: AUC={base:.3f} truth={len(truth)} k={k} prec " +
            " ".join(f"{n}={v:.2f}" for n, v in prec.items() if v is not None) +
            " | repair " + " ".join(f"{n}={v:+.3f}" for n, v in repair.items()) + f" ({time.time() - t0:.0f}s)")
    P = pd.DataFrame({s: r["precision_at_k"] for s, r in rows.items()}).T
    Rp = pd.DataFrame({s: r["repair_gain_top5"] for s, r in rows.items()}).T
    margin = P["shap_shift"] - P["ks_x_imp"]
    crit = {"K3.1": bool(margin.mean() >= 0.10 and (margin >= 0).all()), "K3.1_margin_mean": float(margin.mean()),
            "K3.1_margin_each": margin.to_dict(), "K3.2": bool((Rp["shap_shift"] >= 0.10).sum() >= 3),
            "precision_mean": P.mean().to_dict(), "repair_mean": Rp.mean().to_dict()}
    save("rq3b_localisation.json", {"splits": rows, "criteria": crit})
    log("3b criteria:", crit)

# ================================================================ 3c interaction leakage (D1)
if not exists("rq3c_interaction_leak.json"):
    import shap
    X, y, year, _ = load_bgh("top")
    tr, te = year <= 84, year >= 85
    runs = []
    for flip in [0.1, 0.2, 0.3, 0.4]:
        for rep in range(10):
            rng = np.random.default_rng(1000 + rep)
            A = rng.integers(0, 2, len(y))
            yn = np.where(rng.random(len(y)) < flip, 1 - y, y)
            Bv = A ^ yn
            Xa = X.assign(leakA=A.astype(float), leakB=Bv.astype(float))
            m = gbm(seed=rep).fit(Xa[tr], y[tr])
            S = Xa[te].sample(2000, random_state=rep)
            imp = pd.Series(np.abs(shap_lgb(m, S)).mean(0), Xa.columns).sort_values(ascending=False)
            shap_hit = {"leakA", "leakB"} <= set(imp.index[:5])
            uni = pd.Series({c: abs(roc_auc_score(y[tr], Xa.loc[tr, c].fillna(Xa.loc[tr, c].median())) - 0.5) for c in Xa.columns})
            uni_hit = {"leakA", "leakB"} <= set(uni.sort_values(ascending=False).index[:5])
            sub = np.random.default_rng(rep).choice(np.where(tr)[0], 5000, replace=False)
            mi = pd.Series(mutual_info_classif(Xa.iloc[sub].fillna(Xa.median()), y[sub], random_state=rep), Xa.columns)
            mi_hit = {"leakA", "leakB"} <= set(mi.sort_values(ascending=False).index[:5])
            try:
                iv = shap.TreeExplainer(m).shap_interaction_values(S.iloc[:300])
                iv = iv[1] if isinstance(iv, list) else iv
                M = np.abs(iv).mean(0)
                np.fill_diagonal(M, 0)
                i, j = np.unravel_index(np.argmax(M), M.shape)
                pair_hit = {Xa.columns[i], Xa.columns[j]} == {"leakA", "leakB"}
            except Exception as e:  # noqa
                pair_hit = None
            runs.append({"flip": flip, "rep": rep, "model_auc": auc(m, Xa[te], y[te]), "shap_hit": shap_hit,
                         "univariate_hit": uni_hit, "mi_hit": mi_hit, "shap_interaction_pair_hit": pair_hit,
                         "shap_rank_A": int(list(imp.index).index("leakA")) + 1, "shap_rank_B": int(list(imp.index).index("leakB")) + 1})
        log(f"3c flip={flip}: " + str(pd.DataFrame([r for r in runs if r["flip"] == flip])[["shap_hit", "univariate_hit", "mi_hit", "shap_interaction_pair_hit"]].astype(float).mean().round(2).to_dict()))
    Rr = pd.DataFrame(runs)
    summ = Rr.groupby("flip")[["model_auc", "shap_hit", "univariate_hit", "mi_hit", "shap_interaction_pair_hit"]].mean()
    low = Rr[Rr.flip <= 0.2]
    crit = {"K3.3": bool(low.shap_hit.mean() >= 0.8 and low.univariate_hit.mean() <= 0.2),
            "shap_hit_low_flip": float(low.shap_hit.mean()), "univariate_hit_low_flip": float(low.univariate_hit.mean())}
    save("rq3c_interaction_leak.json", {"summary": summ.reset_index().to_dict("records"), "criteria": crit, "runs": runs})
    log("3c criteria:", crit)

# ================================================================ 3d necessity filter (D1)
if not exists("rq3d_necessity.json"):
    X, y, year, _ = load_bgh("top")
    itr, val = year <= 81, (year >= 82) & (year <= 84)
    TH = 0.005
    runs = []

    def val_auc(Xa, seed, drop=None):
        cols = [c for c in Xa.columns if c != drop]
        m = gbm(seed).fit(Xa.loc[itr, cols], y[itr])
        return m, auc(m, Xa.loc[val, cols], y[val])

    for seed in range(5):
        rng = np.random.default_rng(seed)
        for a in [0.65, 0.70, 0.80]:
            lvl = X["lvl"]
            Xa = X.assign(leak=y * np.sqrt(2) * norm.ppf(a) + rng.normal(size=len(y)),
                          decoy=lvl + rng.normal(size=len(y)) * 0.1 * lvl.std())
            m, base = val_auc(Xa, seed)
            sv = shap_lgb(m, Xa.loc[val].sample(5000, random_state=seed))
            top5 = pd.Series(np.abs(sv).mean(0), Xa.columns).sort_values(ascending=False).index[:5].tolist()
            check = list(dict.fromkeys(top5 + ["leak", "decoy"]))
            loss = {f: base - val_auc(Xa, seed, drop=f)[1] for f in check}
            runs.append({"seed": seed, "leak_auc": a, "val_auc": base, "top5": top5, "loss": loss,
                         "leak_in_top5": "leak" in top5, "decoy_in_top5": "decoy" in top5,
                         "leak_necessary": loss["leak"] >= TH, "decoy_redundant": loss["decoy"] < TH,
                         "redundant_in_top5": [f for f in top5 if loss[f] < TH]})
    Rr = pd.DataFrame(runs)
    crit = {"K3.4": bool(Rr.leak_necessary.mean() >= 0.8 and Rr.decoy_redundant.mean() >= 0.8),
            "leak_necessary_rate": float(Rr.leak_necessary.mean()), "decoy_redundant_rate": float(Rr.decoy_redundant.mean()),
            "decoy_in_top5_rate": float(Rr.decoy_in_top5.mean()), "leak_in_top5_rate": float(Rr.leak_in_top5.mean()),
            "redundant_features_flagged": pd.Series([f for r in runs for f in r["redundant_in_top5"]]).value_counts().to_dict()}
    save("rq3d_necessity.json", {"criteria": crit, "runs": runs})
    log("3d criteria:", crit)
log("RQ3 done")
