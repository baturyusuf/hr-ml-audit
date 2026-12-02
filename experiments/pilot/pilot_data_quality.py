"""Pilot, part 2: explanations as a data-quality tool (tests T1, T2, T6 and T7, see README.md).

T1  real defect: do shifts in TreeSHAP attributions point to the features behind the 2020 absenteeism collapse?
T2  leakage: does SHAP find a direct leak and an interaction (XOR) leak that univariate screening misses?
T6  necessity filter: does drop-and-refit separate a unique-information leak from a redundant copy?
T7  baselines: does SHAP-based localisation beat non-XAI drift statistics on real and injected defects?

Run from the repository root:  python experiments/pilot/pilot_data_quality.py [T1 T2 T6 T7]
Output: experiments/pilot/results/dq_<test>.json
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm, wasserstein_distance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pilot_common import lgbm, load_bgh_top_rating, load_cc_split, save, shap_values

TARGET_ABS, TARGET_G1 = "abs_periodo_binario", "grupo_g1_periodo_binario"
ID_COLS = {"dataFim", "userId"}
N_TRAIN = 60000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def cc_frames(stem, target):
    """Train/test frames of a ready-made split; training rows are sampled down to N_TRAIN."""
    tr, te = load_cc_split(stem)
    feats = [c for c in tr.columns if c in te.columns and c != target and c not in ID_COLS]
    if len(tr) > N_TRAIN:
        tr = tr.sample(N_TRAIN, random_state=0)
    return tr, te, feats


def ks_scores(A, B):
    fa, fb = A.fillna(-1e9).to_numpy(), B.fillna(-1e9).to_numpy()
    return np.array([ks_2samp(fa[:, j], fb[:, j]).statistic for j in range(fa.shape[1])])


def wdist(A, B):
    return np.array([wasserstein_distance(A[:, j], B[:, j]) for j in range(A.shape[1])])


# ================================================================ T1 real defect
def t1_real_defect():
    """Three absenteeism splits in which LightGBM collapses, and one G1 split for comparison. Features are
    ranked by SHAP shift, input KS, adversarial-validation importance and at random; the top-k features of each
    ranking are dropped and the model is retrained (k = 1, 2, 3, 5, 10, 20)."""
    splits = [("featuresAbs_0", TARGET_ABS), ("featuresAbs_1", TARGET_ABS), ("featuresAbs_2", TARGET_ABS),
              ("grupoG1PeriodoBinario_0", TARGET_G1)]
    ks_grid = [1, 2, 3, 5, 10, 20]
    rng = np.random.RandomState(0)
    out = {}
    for stem, target in splits:
        tr, te, feats = cc_frames(stem, target)
        Xtr, Xte = tr[feats].astype(float), te[feats].astype(float)
        ytr, yte = tr[target].astype(int).to_numpy(), te[target].astype(int).to_numpy()
        m = lgbm().fit(Xtr, ytr)
        auc_gbm = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
        lr = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)).fit(Xtr, ytr)
        auc_lr = roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])
        a = Xtr.sample(min(5000, len(Xtr)), random_state=1)
        b = Xte.sample(min(5000, len(Xte)), random_state=1)
        shap_shift = pd.Series(wdist(shap_values(m, a), shap_values(m, b)), feats)
        ks = pd.Series(ks_scores(a, b), feats)
        A_ = pd.concat([a, b])
        adv = lgbm(n_estimators=200).fit(A_, np.r_[np.zeros(len(a)), np.ones(len(b))])
        adv_imp = pd.Series(np.abs(shap_values(adv, A_.sample(4000, random_state=2))).mean(0), feats)
        rankings = {"shap_shift": shap_shift, "input_ks": ks, "adversarial": adv_imp,
                    "random": pd.Series(rng.rand(len(feats)), feats)}
        curves = {}
        for name, score in rankings.items():
            order = score.sort_values(ascending=False).index.tolist()
            curve = {0: auc_gbm}
            for k in ks_grid:
                kept = [f for f in feats if f not in set(order[:k])]
                curve[k] = roc_auc_score(yte, lgbm().fit(Xtr[kept], ytr).predict_proba(Xte[kept])[:, 1])
            curves[name] = curve
        top = shap_shift.sort_values(ascending=False).head(5).index
        out[stem] = {"n_train": len(Xtr), "n_test": len(Xte), "n_features": len(feats), "auc_lightgbm": auc_gbm,
                     "auc_lr": auc_lr, "n_features_constant_in_test": int(sum(Xte[f].nunique() <= 1 < Xtr[f].nunique()
                                                                              for f in feats)),
                     "retrain_auc_after_dropping_top_k": curves,
                     "top5": {n: s.sort_values(ascending=False).head(5).round(4).to_dict() for n, s in rankings.items()},
                     "shap_shift_top5_train_vs_test_distinct_values": {f: [int(Xtr[f].nunique()), int(Xte[f].nunique())]
                                                                       for f in top}}
        log(f"T1 {stem}: LightGBM {auc_gbm:.3f}, LR {auc_lr:.3f}; after dropping the SHAP-shift top 5: "
            f"{curves['shap_shift'][5]:.3f}")
    # Criterion: on at least two collapsed splits (LightGBM AUC < LR AUC - 0.05), dropping the SHAP-shift top 5
    # raises AUC by >= 0.10, beats the KS ranking at k = 5 and is within 0.01 of the adversarial ranking.
    collapsed = [s for s, v in out.items() if v["auc_lightgbm"] < v["auc_lr"] - 0.05]
    per_split = {}
    for s in collapsed:
        c = out[s]["retrain_auc_after_dropping_top_k"]
        gain = c["shap_shift"][5] - c["shap_shift"][0]
        per_split[s] = {"gain": gain, "pass": bool(gain >= 0.10 and c["shap_shift"][5] > c["input_ks"][5]
                                                   and c["shap_shift"][5] >= c["adversarial"][5] - 0.01)}
    n_pass = sum(v["pass"] for v in per_split.values())
    save("dq_t1_real_defect.json", {"splits": out, "criterion": {"collapsed_splits": collapsed, "per_split": per_split,
                                                                 "pass": bool(len(collapsed) >= 2 and n_pass >= 2)}})


# ================================================================ T2 leakage
def t2_leakage():
    """BGH top rating (train <= 1984, test >= 1985), five repetitions. A direct leak with univariate AUC
    0.55-0.90, and an interaction leak: two features that are individually unrelated to the target but jointly
    encode it (XOR), with label-flip rates 0.4-0.1."""
    X, y, year = load_bgh_top_rating()
    tr, te = year <= 84, year >= 85
    N = len(y)

    def fit_rank(Xa, seed):
        m = lgbm(seed=seed).fit(Xa[tr], y[tr])
        auc = roc_auc_score(y[te], m.predict_proba(Xa[te])[:, 1])
        imp = pd.Series(np.abs(shap_values(m, Xa[te].sample(5000, random_state=seed))).mean(0), Xa.columns)
        imp = imp.sort_values(ascending=False)
        return auc, {f: i + 1 for i, f in enumerate(imp.index)}, imp

    def univariate_rank(Xa):
        s = {}
        for c in Xa.columns:
            v = Xa.loc[tr, c]
            v = v.fillna(v.median())
            s[c] = abs(roc_auc_score(y[tr], v) - 0.5) if v.nunique() > 1 else 0.0
        s = pd.Series(s).sort_values(ascending=False)
        return {f: i + 1 for i, f in enumerate(s.index)}, s

    # A natural candidate: the firm-wide salary increase of the year, which may be set after the rating.
    auc0, rank0, imp0 = fit_rank(X, 0)
    auc_wo, _, _ = fit_rank(X.drop(columns=["cosalinc"]), 0)
    uni0, _ = univariate_rank(X)
    natural = {"auc_all_features": auc0, "auc_without_cosalinc": auc_wo, "shap_rank_cosalinc": rank0["cosalinc"],
               "univariate_rank_cosalinc": uni0["cosalinc"], "shap_top5": imp0.head(5).round(4).to_dict()}
    direct, inter = [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for a in [0.55, 0.60, 0.65, 0.70, 0.80, 0.90]:
            Xa = X.assign(leak=y * np.sqrt(2) * norm.ppf(a) + rng.normal(size=N))
            auc, r, _ = fit_rank(Xa, seed)
            u, _ = univariate_rank(Xa)
            direct.append({"seed": seed, "leak_auc": a, "model_auc": auc, "shap_rank": r["leak"],
                           "univariate_rank": u["leak"]})
        for f in [0.40, 0.30, 0.20, 0.10]:
            a_ = rng.integers(0, 2, N)
            b_ = a_ ^ (y ^ (rng.random(N) < f).astype(int))
            Xa = X.assign(leakA=a_ + 0.3 * rng.normal(size=N), leakB=b_ + 0.3 * rng.normal(size=N))
            auc, r, _ = fit_rank(Xa, seed)
            u, _ = univariate_rank(Xa)
            inter.append({"seed": seed, "flip": f, "model_auc": auc, "shap_rank_A": r["leakA"],
                          "shap_rank_B": r["leakB"], "univariate_rank_A": u["leakA"], "univariate_rank_B": u["leakB"]})
        log(f"T2 repetition {seed} done")
    Dd, I = pd.DataFrame(direct), pd.DataFrame(inter)
    Dd["shap_hit"], Dd["univariate_hit"] = Dd.shap_rank <= 3, Dd.univariate_rank <= 3
    I["shap_hit"] = (I.shap_rank_A <= 5) & (I.shap_rank_B <= 5)
    I["univariate_hit"] = (I.univariate_rank_A <= 5) & (I.univariate_rank_B <= 5)
    ds = Dd.groupby("leak_auc")[["model_auc", "shap_hit", "univariate_hit"]].mean().reset_index()
    isum = I.groupby("flip")[["model_auc", "shap_hit", "univariate_hit"]].mean().reset_index()
    # Criterion 1: the SHAP hit rate (leak in the top 3) of the direct leak rises with its strength and lies
    # strictly between 0.2 and 0.8 at one level at least. Criterion 2: at flip rates <= 0.2 the SHAP hit rate
    # (both XOR features in the top 5) is >= 0.8 and that of univariate screening <= 0.2.
    c1 = bool(ds.sort_values("leak_auc").shap_hit.is_monotonic_increasing
              and ((ds.shap_hit > 0.2) & (ds.shap_hit < 0.8)).any())
    low = isum[isum.flip <= 0.2]
    c2 = bool((low.shap_hit >= 0.8).all() and (low.univariate_hit <= 0.2).all())
    result = "pass" if c1 and c2 else ("partial" if c1 or c2 else "fail")
    log(f"T2: direct {c1}, interaction {c2} -> {result}")
    save("dq_t2_leakage.json", {"natural_cosalinc": natural, "direct": ds.to_dict("records"),
                                "interaction": isum.to_dict("records"), "direct_runs": direct,
                                "interaction_runs": inter,
                                "criterion": {"direct_leak": c1, "interaction_leak": c2, "result": result}})


# ================================================================ T6 necessity filter
def t6_necessity():
    """BGH with two added features: a leak carrying unique information (univariate AUC 0.65 / 0.70 / 0.80) and
    a noisy copy of the hierarchical level (redundant). Each feature in the SHAP top 5 is dropped and the model
    retrained (train <= 1981, validation 1982-84); an AUC loss >= 0.005 marks it as necessary."""
    X, y, year = load_bgh_top_rating()
    itr, val = year <= 81, (year >= 82) & (year <= 84)

    def val_auc(Xa, seed, drop=None):
        cols = [c for c in Xa.columns if c != drop]
        m = lgbm(seed=seed).fit(Xa.loc[itr, cols], y[itr])
        return m, roc_auc_score(y[val], m.predict_proba(Xa.loc[val, cols])[:, 1])

    rows = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        for a in [0.65, 0.70, 0.80]:
            lvl = X["lvl"]
            Xa = X.assign(leak=y * np.sqrt(2) * norm.ppf(a) + rng.normal(size=len(y)),
                          copy_lvl=lvl + rng.normal(size=len(y)) * 0.1 * lvl.std())
            m, base = val_auc(Xa, seed)
            sv = shap_values(m, Xa.loc[val].sample(5000, random_state=seed))
            top5 = pd.Series(np.abs(sv).mean(0), Xa.columns).sort_values(ascending=False).index[:5].tolist()
            check = list(dict.fromkeys(top5 + ["leak", "copy_lvl", "cosalinc"]))
            loss = {f: base - val_auc(Xa, seed, drop=f)[1] for f in check}
            rows.append({"seed": seed, "leak_auc": a, "validation_auc": base, "shap_top5": top5,
                         "auc_loss_when_dropped": loss, "leak_necessary": loss["leak"] >= 0.005,
                         "copy_redundant": loss["copy_lvl"] < 0.005, "cosalinc_redundant": loss["cosalinc"] < 0.005,
                         "copy_in_shap_top5": "copy_lvl" in top5})
    R = pd.DataFrame(rows)
    summary = {c + "_rate": float(R[c].mean()) for c in ["leak_necessary", "copy_redundant", "cosalinc_redundant",
                                                         "copy_in_shap_top5"]}
    summary["pass"] = bool(summary["leak_necessary_rate"] >= 0.8 and summary["copy_redundant_rate"] >= 0.8)
    log("T6:", summary)
    save("dq_t6_necessity.json", {"summary": summary, "runs": rows})


# ================================================================ T7 XAI versus non-XAI localisation
MIN_ROWS, N_PER = 1000, 3000
XAI = ["shap_shift", "shap_excess_shift", "explanation_shift"]
NON_XAI = ["ks", "ks_x_importance", "psi_x_importance", "adversarial"]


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


def sample(X, n=N_PER, seed=0):
    return X.sample(min(n, len(X)), random_state=seed)


def all_rankings(m0, Xtr, ptr, Xcur):
    """Scores of every localisation method; all compare the last training period with the current period.
    SHAP excess shift subtracts the mean + 2 SD of the feature's period-to-period SHAP shifts in training."""
    feats = list(Xtr.columns)
    periods = [p for p in sorted(pd.unique(ptr)) if (ptr == p).sum() >= MIN_ROWS]
    ps = {p: shap_values(m0, sample(Xtr[ptr == p])) for p in periods}
    ref_X, cur_X = sample(Xtr[ptr == periods[-1]]), sample(Xcur)
    sr, sc = ps[periods[-1]], shap_values(m0, cur_X)
    raw = wdist(sr, sc)
    hist = np.array([wdist(ps[a], ps[b]) for a, b in zip(periods[:-1], periods[1:])])
    excess = raw - (hist.mean(0) + 2 * hist.std(0, ddof=1))
    gain = m0.booster_.feature_importance("gain")
    gain = gain / gain.sum()
    ks = ks_scores(ref_X, cur_X)
    psi_ = np.array([psi(ref_X.iloc[:, j], cur_X.iloc[:, j]) for j in range(len(feats))])
    yA = np.r_[np.zeros(len(ref_X)), np.ones(len(cur_X))]
    adv = lgbm(n_estimators=200).fit(pd.concat([ref_X, cur_X]), yA).booster_.feature_importance("gain")
    es = lgbm(n_estimators=200).fit(pd.DataFrame(np.vstack([sr, sc]), columns=feats), yA).booster_.feature_importance("gain")
    scores = {"shap_shift": raw, "shap_excess_shift": excess, "explanation_shift": es, "ks": ks,
              "ks_x_importance": ks * gain, "psi_x_importance": psi_ * gain, "adversarial": adv}
    return {k: pd.Series(v, feats) for k, v in scores.items()}


def precision(score, truth, k):
    return len(set(score.sort_values(ascending=False).index[:k]) & set(truth)) / k


def t7_baselines():
    """Three settings. (R) the four collapsed 2020 absenteeism splits; a feature is a culprit if resampling its
    test values from the last training period raises test AUC by >= 0.01 (precision at k = min(5, culprits)).
    (B) BGH and (G) 2020 G1 splits with three of the top-20 features set to 0 in the test period, re-drawn until
    AUC drops by >= 0.01 (precision at 3)."""
    rows = []
    for stem in ["featuresAbs_0", "featuresAbs_1", "featuresAbs_2", "featuresAbs_3"]:
        a, b, feats = cc_frames(stem, TARGET_ABS)
        Xtr, ytr = a[feats].astype(float).reset_index(drop=True), a[TARGET_ABS].astype(int).to_numpy()
        ptr = a.dataFim.astype(str).to_numpy()
        Xte, yte = b[feats].astype(float).reset_index(drop=True), b[TARGET_ABS].astype(int).to_numpy()
        m0 = lgbm().fit(Xtr, ytr)
        base = roc_auc_score(yte, m0.predict_proba(Xte)[:, 1])
        last = [p for p in sorted(pd.unique(ptr)) if (ptr == p).sum() >= MIN_ROWS][-1]
        pool = Xtr[ptr == last]
        rng = np.random.default_rng(0)
        restore_gain = {}
        for f in feats:
            Xr = Xte.copy()
            Xr[f] = rng.choice(pool[f].to_numpy(), len(Xr))
            restore_gain[f] = roc_auc_score(yte, m0.predict_proba(Xr)[:, 1]) - base
        restore_gain = pd.Series(restore_gain).sort_values(ascending=False)
        truth = restore_gain[restore_gain >= 0.01].index.tolist()
        k = min(5, len(truth))
        R = all_rankings(m0, Xtr, ptr, Xte)
        res = {"setting": "R_real_defect", "case": stem, "k": k, "n_culprits": len(truth), "culprits": truth[:10],
               "auc": base}
        res.update({n: (precision(r, truth, k) if k else None) for n, r in R.items()})
        rows.append(res)
        log(f"T7 R {stem}: AUC {base:.3f}, culprits {len(truth)}")

    def inject_runs(setting, name, Xtr, ytr, ptr, Xte, yte, cur_mask, seeds):
        pre_dead = [c for c in Xtr.columns if Xte[c].nunique(dropna=False) <= 1 < Xtr[c].nunique(dropna=False)]
        const = [c for c in Xtr.columns if Xtr[c].nunique(dropna=False) <= 1]
        Xtr, Xte = Xtr.drop(columns=pre_dead + const), Xte.drop(columns=pre_dead + const)
        m0 = lgbm().fit(Xtr, ytr)
        clean = roc_auc_score(yte, m0.predict_proba(Xte)[:, 1])
        imp = pd.Series(np.abs(shap_values(m0, sample(Xtr, 5000, 1))).mean(0), Xtr.columns).sort_values(ascending=False)
        top20 = imp.index[:20].tolist()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            for _ in range(50):
                kill = [str(c) for c in rng.choice(top20, 3, replace=False)]
                Xb = Xte.copy()
                Xb[kill] = 0.0
                broken = roc_auc_score(yte, m0.predict_proba(Xb)[:, 1])
                if clean - broken >= 0.01:
                    break
            else:
                log(f"T7 {setting} {name} repetition {seed}: no harmful set found, skipped")
                continue
            R = all_rankings(m0, Xtr, ptr, Xb[cur_mask])
            res = {"setting": setting, "case": f"{name}/repetition{seed}", "k": 3, "culprits": kill,
                   "auc_drop": clean - broken}
            res.update({n: precision(r, kill, 3) for n, r in R.items()})
            rows.append(res)
            log(f"T7 {setting} {name} repetition {seed}: AUC drop {clean - broken:.3f}")

    X, y, year = load_bgh_top_rating()
    tr, te = year <= 84, year >= 85
    inject_runs("B_bgh_injected", "BGH", X[tr].reset_index(drop=True), y[tr], year[tr], X[te].reset_index(drop=True),
                y[te], year[te] == 85, range(5))
    for stem in ["grupoG1PeriodoBinario_0", "grupoG1PeriodoBinario_1", "grupoG1PeriodoBinario_2"]:
        a, b, feats = cc_frames(stem, TARGET_G1)
        inject_runs("G_g1_injected", stem, a[feats].astype(float).reset_index(drop=True),
                    a[TARGET_G1].astype(int).to_numpy(), a.dataFim.astype(str).to_numpy(),
                    b[feats].astype(float).reset_index(drop=True), b[TARGET_G1].astype(int).to_numpy(),
                    np.ones(len(b), dtype=bool), [0, 1])

    # Criterion: one SHAP variant (the same in all settings) exceeds the best non-XAI method's mean precision
    # by >= 0.15 in at least two of the three settings.
    Dd = pd.DataFrame(rows)
    M = Dd.groupby("setting")[XAI + NON_XAI].mean()
    best_non_xai = M[NON_XAI].max(axis=1)
    margins = {v: (M[v] - best_non_xai).round(3).to_dict() for v in ["shap_shift", "shap_excess_shift"]}
    n_pass = {v: int(sum(x >= 0.15 for x in margins[v].values())) for v in margins}
    best = max(n_pass, key=n_pass.get)
    result = "pass" if n_pass[best] >= 2 else ("partial" if n_pass[best] == 1 else "fail")
    log("T7 mean precision:\n" + M.round(3).to_string() + f"\nT7: {result}")
    save("dq_t7_baselines.json", {"runs": rows, "mean_precision": M.round(4).to_dict("index"),
                                  "best_non_xai": M[NON_XAI].idxmax(axis=1).to_dict(),
                                  "criterion": {"margin_over_best_non_xai": margins, "settings_passed": n_pass,
                                                "result": result}})


TESTS = {"T1": t1_real_defect, "T2": t2_leakage, "T6": t6_necessity, "T7": t7_baselines}
if __name__ == "__main__":
    for t in (sys.argv[1:] or list(TESTS)):
        TESTS[t]()
