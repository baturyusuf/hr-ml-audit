"""Stage 0: data audit. Yearly BGH summaries, weekly call-centre summaries and constant ("dead") features per week."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from p1common import BR_STORAGE, TG, dead_features, dedupe, load_bgh, load_cc, log, save

out = {}
for tgt in ["top", "promo"]:
    X, y, year, groups = load_bgh(tgt)
    per = pd.DataFrame({"year": year, "y": y}).groupby("year").y.agg(["size", "mean"])
    out[f"bgh_{tgt}"] = {"n": len(y), "n_employees": int(len(np.unique(groups))), "p": X.shape[1],
                         "pos_rate": float(y.mean()), "features": list(X.columns),
                         "missing_share": X.isna().mean().round(4)[X.isna().mean() > 0].to_dict(),
                         "per_year": {int(k): {"n": int(v["size"]), "pos_rate": round(float(v["mean"]), 4)} for k, v in per.iterrows()}}
    log(f"BGH {tgt}: n={len(y)} emp={len(np.unique(groups))} p={X.shape[1]} pos={y.mean():.3f}")
    log("   per year:", {int(k): (int(v['size']), round(float(v['mean']), 3)) for k, v in per.iterrows()})

for s in ["2020", "2019"]:
    X, y, week = load_cc(s)
    weeks = sorted(pd.unique(week))
    info = {}
    for w in weeks:
        m = week == w
        dd = dead_features(X, m)
        info[w] = {"n": int(m.sum()), "pos_rate": round(float(y[m].mean()), 4), "n_dead": len(dd)}
    allconst = dead_features(X)
    out[f"cc_{s}"] = {"n": len(y), "p": X.shape[1], "weeks": info, "n_constant_overall": len(allconst),
                      "sex_cols": [c for c in X.columns if c.startswith("sexo")],
                      "age_col_present": "idade" in X.columns,
                      "idade_summary": X["idade"].describe().round(2).to_dict() if "idade" in X.columns else None}
    log(f"CC {s}: n={len(y)} p={X.shape[1]} weeks={len(weeks)} const_overall={len(allconst)}")
    for w, v in info.items():
        log(f"   {w}: {v}")

# ready-made test files (used only in the data-quality analysis)
q = {}
for stem in ["grupoG1PeriodoBinario", "grupoG1PeriodoBinario_0", "grupoG1PeriodoBinario_1", "grupoG1PeriodoBinario_2",
             "featuresAbs", "featuresAbs_0", "featuresAbs_1", "featuresAbs_2", "featuresAbs_3"]:
    tr = dedupe(pd.read_parquet(os.path.join(BR_STORAGE, "1", f"{stem}_treino.parquet")))
    te = dedupe(pd.read_parquet(os.path.join(BR_STORAGE, "1", f"{stem}_teste.parquet")))
    common = [c for c in tr.columns if c in te.columns and c not in {"dataFim", "userId"}]
    d_te = [c for c in common if te[c].nunique(dropna=False) <= 1]
    d_tr_any = [c for c in common if tr[c].nunique(dropna=False) <= 1]
    q[stem] = {"n_train": len(tr), "n_test": len(te), "p_train": tr.shape[1], "p_test": te.shape[1],
               "n_common": len(common), "dead_in_test": len(d_te), "dead_in_train": len(d_tr_any),
               "dead_in_test_not_train": len(set(d_te) - set(d_tr_any)),
               "test_weeks": sorted(te.dataFim.astype(str).unique().tolist()) if "dataFim" in te.columns else None,
               "train_weeks": sorted(tr.dataFim.astype(str).unique().tolist())[-3:] if "dataFim" in tr.columns else None}
    log(f"ready-made {stem}: {q[stem]}")
out["ready_made_2020_files"] = q
save("s0_data_check.json", out)
log("done")
