"""Exploratory analysis E2: does the instability of LIME and KernelSHAP depend on the sampling budget?
(EXPLORATORY_PLAN.md)"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from p1common import get_dataset, jaccard, load_json, log, make_model, save, topk

NJ = int(os.environ.get("NJOBS", "4"))
PAR = load_json("rq1_params.json")
LIME_N = [1000, 2000, 5000, 10000]
KS_N = [500, 1000, 2000, 4000]
mj = lambda A, B: float(np.mean([jaccard(topk(a, 5), topk(b, 5)) for a, b in zip(A, B)]))
res = {"note": "Exploratory; not pre-registered."}
for c in ["D1", "D3"]:
    D = get_dataset(c)
    Xtr, ytr, Xte = D["Xtr"], D["ytr"], D["Xte"]
    fts, p = list(Xtr.columns), Xtr.shape[1]
    med = Xtr.median()
    inst = Xte.sample(100, random_state=11)
    xi = inst.fillna(med).to_numpy()
    bg = Xtr.fillna(med).sample(min(3000, len(Xtr)), random_state=2).to_numpy()
    m = make_model("LightGBM", PAR[f"{c}/LightGBM"]["params"], 0, NJ).fit(Xtr, ytr)
    S = np.asarray(m.predict(inst, pred_contrib=True))[:, :-1]
    f = lambda Z: m.predict_proba(pd.DataFrame(Z, columns=fts))
    R = {"lime": {}}
    for n in LIME_N:
        t0 = time.time()
        runs = []
        for seed in (1, 2, 3):
            ex = LimeTabularExplainer(bg, feature_names=fts, mode="classification", random_state=seed)
            W = np.zeros((len(xi), p))
            for i, row in enumerate(xi):
                for j, w in ex.explain_instance(row, f, num_features=p, num_samples=n, labels=(1,)).as_map()[1]:
                    W[i, j] = w
            runs.append(W)
        R["lime"][n] = {"rerun_jaccard": float(np.mean([mj(runs[a], runs[b]) for a, b in [(0, 1), (0, 2), (1, 2)]])),
                        "vs_treeshap_jaccard": float(np.mean([mj(S, r) for r in runs])), "seconds": time.time() - t0}
        log(f"E2 {c} LIME n={n}: rerun J={R['lime'][n]['rerun_jaccard']:.3f} vs TreeSHAP J={R['lime'][n]['vs_treeshap_jaccard']:.3f} ({time.time() - t0:.0f}s)")
        save("e2_sample_size.json", {**res, c: R})
    if c == "D3":
        mp = make_model("MLP", PAR["D3/MLP"]["params"], 0, NJ).fit(Xtr, ytr)
        fm = lambda Z: mp.predict_proba(pd.DataFrame(Z, columns=fts))[:, 1]
        kbg = shap.kmeans(Xtr.fillna(med).sample(5000, random_state=3).to_numpy(), 50)
        xk = xi[:20]
        R["kernelshap"] = {}
        for n in KS_N:
            t0 = time.time()
            V = []
            for r in range(2):
                np.random.seed(200 + r)
                V.append(np.asarray(shap.KernelExplainer(fm, kbg).shap_values(xk, nsamples=n, silent=True)))
            R["kernelshap"][n] = {"rerun_jaccard": mj(V[0], V[1]), "seconds": time.time() - t0}
            log(f"E2 D3 KernelSHAP n={n}: rerun J={R['kernelshap'][n]['rerun_jaccard']:.3f} ({time.time() - t0:.0f}s)")
    res[c] = R
    save("e2_sample_size.json", res)
log("E2 done")
