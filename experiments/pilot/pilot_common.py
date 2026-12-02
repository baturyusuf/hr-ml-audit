"""Shared data loaders and model helpers for the pilot study.

Data paths follow the main analysis: data/bgh_iza/public/ and data/brazil_callcenter/Storage/ under the
repository root. Result files contain aggregate statistics only.
"""
import json
import os
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BGH_DTA = os.path.join(ROOT, "data", "bgh_iza", "public", "BGH data for public use.dta")
CC_STORAGE = os.path.join(ROOT, "data", "brazil_callcenter", "Storage")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def clean_name(c):
    return re.sub(r"[^0-9A-Za-z_]", "_", str(c))


def dedupe(df):
    """LightGBM-safe column names; drops columns whose cleaned names collide."""
    df.columns = [clean_name(c) for c in df.columns]
    return df.loc[:, ~df.columns.duplicated()]


def load_bgh_top_rating():
    """BGH: top rating (rating == 1) from same-year attributes and last year's rating.

    Returns X (DataFrame), y (int array) and year (int array) for rows with a rating."""
    d = pd.read_stata(BGH_DTA)
    d = d[d.titleok == 1].sort_values(["randomid", "year"]).copy()
    g = d.groupby("randomid")
    d["lag_rating"] = g.rating.shift(1)
    gap = d.year - g.year.shift(1)
    d.loc[gap != 1, "lag_rating"] = np.nan
    d["female"] = (d.sex == "F").astype(float)
    d["white"] = pd.to_numeric(d.racevar, errors="coerce")
    d["lvl"] = pd.to_numeric(d.level, errors="coerce")
    d = d[d.rating.notna()].copy()
    base = ["age", "edyrs", "lvl", "yratco", "yratlevl", "yratitle", "female", "white", "year", "cosalinc",
            "lag_rating"]
    X = d[base].apply(pd.to_numeric, errors="coerce").astype(float)
    func = pd.get_dummies(d["function"], prefix="f", dtype=float)
    X = dedupe(pd.concat([X, func], axis=1)).reset_index(drop=True)
    y = (d.rating == 1).astype(int).to_numpy()
    return X, y, d.year.to_numpy()


def load_cc_split(stem, part="1"):
    """A ready-made call-centre train/test split from the providers' repository (Storage/<part>/)."""
    tr = dedupe(pd.read_parquet(os.path.join(CC_STORAGE, part, f"{stem}_treino.parquet")))
    te = dedupe(pd.read_parquet(os.path.join(CC_STORAGE, part, f"{stem}_teste.parquet")))
    return tr, te


def lgbm(seed=0, n_estimators=300):
    """LightGBM with fixed settings; the pilot does not tune hyperparameters."""
    return lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                              verbose=-1, n_jobs=-1)


def shap_values(model, X):
    """Exact TreeSHAP values (log-odds scale) from LightGBM, without the bias column."""
    return np.asarray(model.predict(X, pred_contrib=True))[:, :-1]


def save(name, obj):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)
