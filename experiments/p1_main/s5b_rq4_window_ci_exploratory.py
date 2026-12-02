"""Exploratory (not pre-registered; added after the RQ4 results were known).
Question: does the variation of the race EO gap on BGH across training windows exceed sampling noise?
For each window: bootstrap 95% intervals of EO at the fixed threshold and at the matched selection rate, and the
variation of EO across five model seeds."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np

from p1common import load_bgh, load_json, log, make_model, save

PAR = load_json("rq1_params.json")["D1/LightGBM"]["params"]
X, y, year, _ = load_bgh("top")
te = year >= 85
Xte, yte = X[te].reset_index(drop=True), y[te]
w1, w0 = Xte["white"].to_numpy() == 1, Xte["white"].to_numpy() == 0


def eo(yh, ix=None):
    a, b, yy = (w1, w0, yte) if ix is None else (w1[ix], w0[ix], yte[ix])
    yh = yh if ix is None else yh[ix]
    return yh[a & (yy == 1)].mean() - yh[b & (yy == 1)].mean()


out = {}
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(yte), len(yte)) for _ in range(1000)]
for W in [79, 82, 83, 84]:
    tr = year <= W
    seeds = {}
    for s in range(5):
        m = make_model("LightGBM", PAR, s, 8).fit(X[tr], y[tr])
        p = m.predict_proba(Xte)[:, 1]
        yf = p >= np.quantile(m.predict_proba(X[tr])[:, 1], 1 - y[tr].mean())
        ym = p >= np.quantile(p, 1 - yte.mean())
        seeds[s] = (yf, ym)
    yf, ym = seeds[0]
    bf = np.array([eo(yf, ix) for ix in idx])
    bm = np.array([eo(ym, ix) for ix in idx])
    out[W] = {"EO_fixed": float(eo(yf)), "EO_fixed_ci": np.percentile(bf, [2.5, 97.5]).tolist(),
              "EO_matched": float(eo(ym)), "EO_matched_ci": np.percentile(bm, [2.5, 97.5]).tolist(),
              "EO_fixed_seeds": [float(eo(v[0])) for v in seeds.values()],
              "EO_matched_seeds": [float(eo(v[1])) for v in seeds.values()],
              "selection_rate_fixed_seeds": [float(v[0].mean()) for v in seeds.values()]}
    log(f"<= {W}: EO fixed {out[W]['EO_fixed']:+.3f} {np.round(out[W]['EO_fixed_ci'], 3)} seeds {np.round(out[W]['EO_fixed_seeds'], 3)} | "
        f"matched {out[W]['EO_matched']:+.3f} {np.round(out[W]['EO_matched_ci'], 3)} seeds {np.round(out[W]['EO_matched_seeds'], 3)}")
save("rq4_window_ci_exploratory.json", {"note": "Exploratory; not pre-registered.", "windows": out})
log("done")
