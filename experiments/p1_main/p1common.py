"""Proje 1 ana analizleri için ortak yükleyiciler, modeller ve ölçütler.

Kurallar: sonuç dosyalarına satır düzeyinde veri yazılmaz; yalnızca özet istatistikler.
"""
import datetime as _dt
import json
import os
import re
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BGH_DTA = os.path.join(ROOT, "data", "bgh_iza", "public", "BGH data for public use.dta")
BR_STORAGE = os.path.join(ROOT, "data", "brazil_callcenter", "Storage")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

TG = "grupo_g1_periodo_binario"
TA = "abs_periodo_binario"
CC_FILES = {
    "2020": os.path.join(BR_STORAGE, "1", "grupoG1PeriodoBinario_treino.parquet"),
    "2019": os.path.join(BR_STORAGE, "2019-04-22_2019-04-30", "grupoG1PeriodoBinario_treino.parquet"),
}
MIN_WEEK_ROWS = 1000
T0 = time.time()


def now():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(*a):
    print(f"[{now()} +{time.time() - T0:5.0f}s]", *a, flush=True)


def save(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_json_default)
    return path


def load_json(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def clean_name(c):
    return re.sub(r"[^0-9A-Za-z_]", "_", str(c))


def dedupe(df):
    df.columns = [clean_name(c) for c in df.columns]
    return df.loc[:, ~df.columns.duplicated()]


# ------------------------------------------------------------------ BGH
BGH_BASE = ["age", "edyrs", "lvl", "yratco", "yratlevl", "yratitle", "female", "white", "year", "cosalinc"]


def _bgh_frame():
    d = pd.read_stata(BGH_DTA)
    d = d[d.titleok == 1].sort_values(["randomid", "year"]).copy()
    g = d.groupby("randomid")
    gap_prev = d.year - g.year.shift(1)
    gap_next = g.year.shift(-1) - d.year
    d["lag_rating"] = g.rating.shift(1).where(gap_prev == 1)
    d["next_promoted"] = g.promoted.shift(-1).where(gap_next == 1)
    d["female"] = (d.sex == "F").astype(float)
    d["white"] = pd.to_numeric(d.racevar, errors="coerce")
    d["lvl"] = pd.to_numeric(d.level, errors="coerce")
    return d


def load_bgh(target="top", return_rating=False):
    """target='top': same-year top rating (rating==1) from attributes + last year's rating (pilot definition).
    target='promo': promotion next year (next year's PROMOTED > 0) from attributes + this year's rating.
    Returns X (DataFrame), y (int array), year (int array), groups (employee index, for GroupKFold only)
    and, if return_rating, the 1-5 rating array."""
    d = _bgh_frame()
    if target == "top":
        d = d[d.rating.notna()].copy()
        cols = BGH_BASE + ["lag_rating"]
        y = (d.rating == 1).astype(int).to_numpy()
    elif target == "promo":
        d = d[d.rating.notna() & d.next_promoted.notna()].copy()
        d["rating_now"] = pd.to_numeric(d.rating, errors="coerce")
        cols = BGH_BASE + ["lag_rating", "rating_now"]
        y = (d.next_promoted > 0).astype(int).to_numpy()
    else:
        raise ValueError(target)
    X = d[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    func = pd.get_dummies(d["function"], prefix="f", dtype=float)
    X = dedupe(pd.concat([X, func], axis=1)).reset_index(drop=True)
    year = d.year.astype(int).to_numpy()
    groups = pd.factorize(d.randomid)[0]
    if return_rating:
        return X, y, year, groups, pd.to_numeric(d.rating, errors="coerce").to_numpy()
    return X, y, year, groups


# ------------------------------------------------------------------ pre-registered datasets
D3_TRAIN = ["2019-02-14", "2019-02-21", "2019-02-28", "2019-03-14", "2019-03-31"]
D3_TEST = ["2019-04-14", "2019-04-21", "2019-04-30"]
D4_TRAIN = ["2020-02-14", "2020-02-21"]
D4_TEST = ["2020-03-07", "2020-03-14", "2020-03-21", "2020-03-31"]


def get_dataset(code):
    """Pre-registered splits (ANALYSIS_PLAN.md §1). Returns dict with train/test and tuning (inner/val) parts."""
    if code in ("D1", "D2"):
        if code == "D1":
            X, y, yr, g, rating = load_bgh("top", return_rating=True)
            tr, te = yr <= 84, yr >= 85
            inner, val = yr <= 82, (yr >= 83) & (yr <= 84)
        else:
            X, y, yr, g, rating = load_bgh("promo", return_rating=True)
            tr, te = yr <= 83, yr >= 85
            inner, val = yr <= 82, yr == 83
        R = lambda m: X[m].reset_index(drop=True)
        return {"code": code, "Xtr": R(tr), "ytr": y[tr], "ptr": yr[tr], "gtr": g[tr], "rtr": rating[tr],
                "Xte": R(te), "yte": y[te], "pte": yr[te], "rte": rating[te],
                "Xin": R(inner), "yin": y[inner], "rin": rating[inner], "Xval": R(val), "yval": y[val],
                "Xall": X, "yall": y, "gall": g, "pall": yr}
    if code == "D3":
        X, y, week = load_cc("2019")
        trm, tem = np.isin(week, D3_TRAIN), np.isin(week, D3_TEST)
        dead_tr = set(dead_features(X, trm))
        dead_te = set().union(*[set(dead_features(X, week == w)) for w in D3_TEST])
        keep = [c for c in X.columns if c not in dead_tr | dead_te]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(np.where(trm)[0], 30000, replace=False))
        inn = np.sort(np.random.default_rng(1).choice(np.where(np.isin(week, D3_TRAIN[:-1]))[0], 30000, replace=False))
        vl = np.sort(np.random.default_rng(2).choice(np.where(week == D3_TRAIN[-1])[0], 10000, replace=False))
        S = lambda ix: X.iloc[ix][keep].reset_index(drop=True)
        return {"code": code, "Xtr": S(idx), "ytr": y[idx], "ptr": week[idx],
                "Xte": X.loc[tem, keep].reset_index(drop=True), "yte": y[tem], "pte": week[tem],
                "Xin": S(inn), "yin": y[inn], "Xval": S(vl), "yval": y[vl],
                "dropped": {"dead_in_train_window": sorted(dead_tr), "dead_in_test_only": sorted(dead_te - dead_tr)}}
    if code == "D4":
        X, y, week = load_cc("2020")
        trm, tem = np.isin(week, D4_TRAIN), np.isin(week, D4_TEST)
        dead_tr = set(dead_features(X, trm)) | set().union(*[set(dead_features(X, week == w)) for w in D4_TRAIN])
        dead_te = set().union(*[set(dead_features(X, week == w)) for w in D4_TEST])
        keep = [c for c in X.columns if c not in dead_tr | dead_te]
        return {"code": code, "Xtr": X.loc[trm, keep].reset_index(drop=True), "ytr": y[trm], "ptr": week[trm],
                "Xte": X.loc[tem, keep].reset_index(drop=True), "yte": y[tem], "pte": week[tem],
                "dropped": {"dead_in_train": sorted(dead_tr), "dead_in_test_only": sorted(dead_te - dead_tr)}}
    raise ValueError(code)


# ------------------------------------------------------------------ models
def make_model(name, params=None, seed=0, n_jobs=8):
    p = dict(params or {})
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "LR":
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=p.get("C", 1.0), max_iter=5000))
    if name == "MLP":
        from sklearn.neural_network import MLPClassifier
        hl = {"64": (64,), "64-32": (64, 32), "128-64": (128, 64), "256-128": (256, 128)}[p.get("hidden", "64-32")]
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=hl, alpha=p.get("alpha", 1e-4),
                                           learning_rate_init=p.get("lr", 1e-3), batch_size=256,
                                           early_stopping=True, max_iter=200, random_state=seed))
    if name == "EBM":
        from interpret.glassbox import ExplainableBoostingClassifier
        return ExplainableBoostingClassifier(interactions=p.get("interactions", 10), random_state=seed, n_jobs=n_jobs)
    if name == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf", 1),
                                      max_features=p.get("max_features", "sqrt"), n_jobs=n_jobs, random_state=seed)
    if name == "LightGBM":
        import lightgbm as lgb
        base = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                    colsample_bytree=0.8, reg_lambda=0.0)
        base.update(p)
        return lgb.LGBMClassifier(subsample_freq=1, random_state=seed, verbose=-1, n_jobs=n_jobs, **base)
    if name == "XGBoost":
        import xgboost as xgb
        base = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=1, reg_lambda=1.0)
        base.update(p)
        return xgb.XGBClassifier(tree_method="hist", random_state=seed, n_jobs=n_jobs, eval_metric="logloss", **base)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        base = dict(iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3)
        base.update(p)
        return CatBoostClassifier(random_seed=seed, verbose=0, thread_count=n_jobs, allow_writing_files=False, **base)
    raise ValueError(name)


def suggest(trial, name):
    if name == "RF":
        md = trial.suggest_categorical("max_depth_none", [True, False])
        return {"max_depth": None if md else trial.suggest_int("max_depth", 4, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 100, log=True),
                "max_features": trial.suggest_float("max_features", 0.05, 0.6)}
    if name == "LightGBM":
        return {"num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "XGBoost":
        return {"max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "CatBoost":
        return {"depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "iterations": trial.suggest_int("iterations", 200, 1000),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True)}
    if name == "MLP":
        return {"hidden": trial.suggest_categorical("hidden", ["64", "64-32", "128-64", "256-128"]),
                "alpha": trial.suggest_float("alpha", 1e-5, 1e-2, log=True),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True)}
    raise ValueError(name)


def clean_params(name, p):
    p = dict(p)
    if name == "RF":
        p.pop("max_depth_none", None)
        p.setdefault("max_depth", None)
    return p


# ------------------------------------------------------------------ call centre
def load_cc(series="2020", target=TG):
    d = dedupe(pd.read_parquet(CC_FILES[series]))
    week = d.dataFim.astype(str).to_numpy()
    feats = [c for c in d.columns if c not in {TG, TA, "dataFim", "userId"}]
    X = d[feats].astype(float).reset_index(drop=True)
    y = d[target].astype(int).to_numpy()
    return X, y, week


def dead_features(X, mask=None):
    """Features that are constant (incl. all-NaN) within the rows selected by mask."""
    Z = X if mask is None else X.loc[mask]
    return [c for c in Z.columns if Z[c].nunique(dropna=False) <= 1]


def cc_split(series="2020", train_weeks=None, test_weeks=None, n_train=None, seed=0):
    """Returns dict with Xtr, ytr, wtr, Xte, yte, wte, dropped (dict of dead features).
    Features dead (constant) in the training window or in any test week are dropped and reported."""
    X, y, week = load_cc(series)
    trm = np.isin(week, train_weeks)
    tem = np.isin(week, test_weeks)
    dead_tr = set(dead_features(X, trm))
    dead_te = set()
    for w in test_weeks:
        dead_te |= set(dead_features(X, week == w))
    drop = sorted(dead_tr | dead_te)
    keep = [c for c in X.columns if c not in set(drop)]
    idx = np.where(trm)[0]
    if n_train is not None and len(idx) > n_train:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n_train, replace=False))
    return {"Xtr": X.iloc[idx][keep].reset_index(drop=True), "ytr": y[idx], "wtr": week[idx],
            "Xte": X.loc[tem, keep].reset_index(drop=True), "yte": y[tem], "wte": week[tem],
            "dropped": {"dead_in_train": sorted(dead_tr), "dead_in_test_only": sorted(dead_te - dead_tr)}}


# ------------------------------------------------------------------ metrics
def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in range(bins) if (b == k).any()))


def boot_ci(stat, n, B=1000, seed=0, alpha=0.05):
    """Percentile bootstrap with replacement. stat(idx) -> float or array."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(B)], dtype=float)
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return lo, hi, vals


def kendall_w(R):
    """R: (m raters, n items) of ranks."""
    R = np.asarray(R, float)
    m, n = R.shape
    S = ((R.sum(0) - R.sum(0).mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def topk(v, k):
    return set(np.argsort(-np.abs(np.asarray(v)))[:k].tolist())


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0
