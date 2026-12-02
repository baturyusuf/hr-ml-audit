"""Stage 3 / RQ2: reliability of explanations (ANALYSIS_PLAN.md §3).
TreeSHAP (LightGBM), KernelSHAP (MLP), LIME, EBM local contributions and linear SHAP for LR.
Stability, agreement and faithfulness (deletion and insertion). Intermediate results in cache/, summary in
results/rq2_results.json."""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wilcoxon

from p1common import HERE, get_dataset, jaccard, kendall_w, load_json, log, make_model, save, topk

NJ = int(os.environ.get("NJOBS", "12"))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
PAR = load_json("rq1_params.json")
DATASETS = os.environ.get("RQ2_DATASETS", "D1,D3").split(",")
N_INST = 200
N_KS = {"D1": 100, "D3": 40}
KS_NSAMP = {"D1": "auto", "D3": 1000}
K = 5


def shap_lgb(m, X):
    return np.asarray(m.predict(X, pred_contrib=True))[:, :-1]


def ranks_from(imp):
    return pd.Series(imp).rank().to_numpy()


def mean_pair_jac(A, B):
    return float(np.mean([jaccard(topk(a, K), topk(b, K)) for a, b in zip(A, B)]))


def mean_tau(A, B):
    return float(np.nanmean([kendalltau(np.abs(a), np.abs(b))[0] for a, b in zip(A, B)]))


def ebm_local(ebm, X, p):
    T = ebm.eval_terms(X)
    out = np.zeros((len(X), p))
    for t, feats in enumerate(ebm.term_features_):
        for f in feats:
            out[:, f] += T[:, t] / len(feats)
    return out


def ebm_global(ebm, p):
    imp = ebm.term_importances()
    out = np.zeros(p)
    for t, feats in enumerate(ebm.term_features_):
        for f in feats:
            out[f] += imp[t] / len(feats)
    return out


def lr_local(pipe, X, p):
    imp, sc, lr = pipe[0], pipe[1], pipe[2]
    Z = sc.transform(imp.transform(X))
    phi = Z * lr.coef_[0]
    out = phi[:, :p].copy()
    if getattr(imp, "indicator_", None) is not None:
        for j, f in enumerate(imp.indicator_.features_):
            out[:, f] += phi[:, p + j]
    return out


def curves(predict_pos, X_inst, attr, base_row, sign, Kmax):
    """Deletion & insertion areas (mean prob of the predicted class over k = 0..Kmax)."""
    n, p = X_inst.shape
    order = np.argsort(-(attr * sign[:, None]), axis=1)[:, :Kmax]
    dele, ins = [], []
    for k in range(Kmax + 1):
        D = X_inst.copy()
        I = np.tile(base_row, (n, 1))
        for i in range(n):
            idx = order[i, :k]
            D[i, idx] = base_row[idx]
            I[i, idx] = X_inst[i, idx]
        dele.append(D)
        ins.append(I)
    pd_ = predict_pos(np.vstack(dele)).reshape(Kmax + 1, n)
    pi_ = predict_pos(np.vstack(ins)).reshape(Kmax + 1, n)
    to_cls = lambda P: np.where(sign[None, :] > 0, P, 1 - P)
    dc, ic = to_cls(pd_), to_cls(pi_)
    return dc.mean(0), ic.mean(0), dc.mean(1).tolist(), ic.mean(1).tolist()


res = {}
for c in DATASETS:
    t_all = time.time()
    D = get_dataset(c)
    Xtr, ytr, Xte = D["Xtr"], D["ytr"], D["Xte"]
    fts = list(Xtr.columns)
    p = len(fts)
    R = {"p": p}
    ref = Xte.sample(2000, random_state=0)
    inst = Xte.sample(N_INST, random_state=1)
    lp = PAR[f"{c}/LightGBM"]["params"]

    # ---------- global stability: seeds and bootstrap refits
    seeds = [make_model("LightGBM", lp, s, NJ).fit(Xtr, ytr) for s in range(5)]
    G_seed = np.array([np.abs(shap_lgb(m, ref)).mean(0) for m in seeds])
    rng = np.random.default_rng(0)
    boots, G_boot = [], []
    for b in range(5):
        ix = rng.integers(0, len(ytr), len(ytr))
        mb = make_model("LightGBM", lp, 0, NJ).fit(Xtr.iloc[ix], ytr[ix])
        boots.append(mb)
        G_boot.append(np.abs(shap_lgb(mb, ref)).mean(0))
    G_boot = np.array(G_boot)
    R["W_seed"] = kendall_w([ranks_from(g) for g in G_seed])
    R["W_bootstrap"] = kendall_w([ranks_from(g) for g in G_boot])
    # restricted to the top-10 features (by seed-0 importance): the ranks that matter for reporting
    top10 = np.argsort(-G_seed[0])[:10]
    R["W_seed_top10"] = kendall_w([ranks_from(g[top10]) for g in G_seed])
    R["W_bootstrap_top10"] = kendall_w([ranks_from(g[top10]) for g in G_boot])
    R["global_top10_seed0"] = [fts[i] for i in top10]
    log(f"{c} W seed={R['W_seed']:.3f} boot={R['W_bootstrap']:.3f} | top10 seed={R['W_seed_top10']:.3f} boot={R['W_bootstrap_top10']:.3f}")

    # EBM bootstrap global importance
    ep = PAR[f"{c}/EBM"]["params"]
    G_ebm = []
    rng = np.random.default_rng(0)
    ebms = []
    for b in range(5):
        # Bootstrap as multinomial weights on unique rows: duplicated rows would leak into EBM's internal
        # early-stopping validation split and stop early stopping from ever triggering (deviation from the plan, see DEVIATIONS.md).
        ix = rng.integers(0, len(ytr), len(ytr))
        cnt = np.bincount(ix, minlength=len(ytr))
        keep = cnt > 0
        e = make_model("EBM", ep, 0, NJ).fit(Xtr[keep], ytr[keep], sample_weight=cnt[keep].astype(float))
        ebms.append(e)
        G_ebm.append(ebm_global(e, p))
    R["W_ebm_bootstrap"] = kendall_w([ranks_from(g) for g in G_ebm])
    log(f"{c} EBM W boot={R['W_ebm_bootstrap']:.3f}")

    # ---------- local: TreeSHAP across seeds
    S = [shap_lgb(m, inst) for m in seeds]
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    R["treeshap_cross_seed_jaccard"] = float(np.mean([mean_pair_jac(S[i], S[j]) for i, j in pairs]))
    Sb = [shap_lgb(m, inst) for m in boots]
    R["treeshap_cross_bootstrap_jaccard"] = float(np.mean([mean_pair_jac(Sb[i], Sb[j]) for i, j in pairs]))

    # ---------- LIME on LightGBM seed 0 (3 reruns)
    from lime.lime_tabular import LimeTabularExplainer
    med = Xtr.median()
    bg = Xtr.fillna(med).sample(min(3000, len(Xtr)), random_state=2).to_numpy()
    m0 = seeds[0]
    pred_lgb = lambda Z: m0.predict_proba(pd.DataFrame(Z, columns=fts))
    inst_np = inst.fillna(med).to_numpy()

    def lime_run(predict_fn, rows, seed):
        f = os.path.join(CACHE, f"rq2_{c}_lime_{predict_fn.__name__}_{seed}_{len(rows)}.npy")
        if os.path.exists(f):
            return np.load(f)
        ex = LimeTabularExplainer(bg, feature_names=fts, mode="classification", random_state=seed)
        W = np.zeros((len(rows), p))
        for i, row in enumerate(rows):
            e = ex.explain_instance(row, predict_fn, num_features=p, num_samples=2000, labels=(1,))
            for j, w in e.as_map()[1]:
                W[i, j] = w
        np.save(f, W)
        return W

    def lgb_fn(Z):
        return pred_lgb(Z)
    lgb_fn.__name__ = "lgb"
    t0 = time.time()
    L = [lime_run(lgb_fn, inst_np, s) for s in (1, 2, 3)]
    log(f"{c} LIME x3 on LightGBM: {time.time() - t0:.0f}s")
    R["lime_rerun_jaccard"] = float(np.mean([mean_pair_jac(L[i], L[j]) for i, j in [(0, 1), (0, 2), (1, 2)]]))
    R["treeshap_lime_jaccard"] = mean_pair_jac(S[0], L[0])
    R["treeshap_lime_tau"] = mean_tau(S[0], L[0])
    R["K2.2_margin"] = R["treeshap_cross_seed_jaccard"] - R["lime_rerun_jaccard"]
    log(f"{c} local: TreeSHAP seeds J={R['treeshap_cross_seed_jaccard']:.3f} boot J={R['treeshap_cross_bootstrap_jaccard']:.3f} "
        f"LIME reruns J={R['lime_rerun_jaccard']:.3f}; SHAP-LIME J={R['treeshap_lime_jaccard']:.3f} tau={R['treeshap_lime_tau']:.3f}")

    # ---------- EBM and LR local, cross-model agreement
    e0 = make_model("EBM", ep, 0, NJ).fit(Xtr, ytr)
    E_loc = ebm_local(e0, inst, p)
    lr = make_model("LR", PAR[f"{c}/LR"]["params"], 0, NJ).fit(Xtr, ytr)
    L_loc = lr_local(lr, inst, p)
    R["cross_model_local_jaccard"] = {"LGBM-EBM": mean_pair_jac(S[0], E_loc), "LGBM-LR": mean_pair_jac(S[0], L_loc),
                                      "EBM-LR": mean_pair_jac(E_loc, L_loc)}

    # ---------- MLP: KernelSHAP (2 reruns) and LIME
    import shap
    mp = make_model("MLP", PAR[f"{c}/MLP"]["params"], 0, NJ).fit(Xtr, ytr)
    nks = N_KS[c]
    inst_k = inst.iloc[:nks]
    kbg = shap.kmeans(Xtr.fillna(med).sample(min(5000, len(Xtr)), random_state=3).to_numpy(), 50)
    f_mlp = lambda Z: mp.predict_proba(pd.DataFrame(Z, columns=fts))[:, 1]
    KS = []
    t0 = time.time()
    for r in range(2):
        f = os.path.join(CACHE, f"rq2_{c}_kernelshap_{r}.npy")
        if os.path.exists(f):
            KS.append(np.load(f))
            continue
        np.random.seed(100 + r)
        kex = shap.KernelExplainer(f_mlp, kbg)
        V = np.asarray(kex.shap_values(inst_k.fillna(med).to_numpy(), nsamples=KS_NSAMP[c], silent=True))
        np.save(f, V)
        KS.append(V)
    log(f"{c} KernelSHAP x2 on MLP ({nks} inst): {time.time() - t0:.0f}s")

    def mlp_fn(Z):
        return mp.predict_proba(pd.DataFrame(Z, columns=fts))
    mlp_fn.__name__ = "mlp"
    LM = lime_run(mlp_fn, inst_k.fillna(med).to_numpy(), 1)
    R["kernelshap_rerun_jaccard"] = mean_pair_jac(KS[0], KS[1])
    R["kernelshap_lime_jaccard"] = mean_pair_jac(KS[0], LM)
    R["kernelshap_lime_tau"] = mean_tau(KS[0], LM)
    R["cross_model_local_jaccard"]["LGBM-MLP"] = mean_pair_jac(S[0][:nks], KS[0])
    G_models = {"LightGBM": np.abs(S[0]).mean(0), "EBM": np.abs(E_loc).mean(0), "LR": np.abs(L_loc).mean(0),
                "MLP": np.abs(KS[0]).mean(0)}
    R["cross_model_global_W"] = kendall_w([ranks_from(g) for g in G_models.values()])
    R["cross_model_global_top5"] = {k: [fts[i] for i in np.argsort(-v)[:5]] for k, v in G_models.items()}
    log(f"{c} KernelSHAP reruns J={R['kernelshap_rerun_jaccard']:.3f}; KS-LIME J={R['kernelshap_lime_jaccard']:.3f}; "
        f"cross-model local {R['cross_model_local_jaccard']}; global W={R['cross_model_global_W']:.3f}")

    # ---------- faithfulness: deletion / insertion
    base_row = med.reindex(fts).fillna(0).to_numpy()
    Kmax = min(10, p)
    pos_lgb = lambda Z: m0.predict_proba(pd.DataFrame(Z, columns=fts))[:, 1]
    Xi = inst_np.copy()
    sign = np.where(pos_lgb(Xi) >= 0.5, 1.0, -1.0)
    gl = np.tile(G_seed[0], (len(Xi), 1)) * sign[:, None]  # global order (same for every instance)
    F = {"TreeSHAP": curves(pos_lgb, Xi, S[0], base_row, sign, Kmax),
         "LIME": curves(pos_lgb, Xi, L[0], base_row, sign, Kmax),
         "global": curves(pos_lgb, Xi, gl, base_row, sign, Kmax)}
    rr = np.random.default_rng(7)
    rd = [curves(pos_lgb, Xi, rr.random((len(Xi), p)) * sign[:, None], base_row, sign, Kmax) for _ in range(5)]
    F["random"] = (np.mean([r[0] for r in rd], 0), np.mean([r[1] for r in rd], 0),
                   np.mean([r[2] for r in rd], 0).tolist(), np.mean([r[3] for r in rd], 0).tolist())
    CUR = {k: (v[2], v[3]) for k, v in F.items()}
    Xk = inst_k.fillna(med).to_numpy()
    sign_k = np.where(f_mlp(Xk) >= 0.5, 1.0, -1.0)
    FM = {"KernelSHAP": curves(f_mlp, Xk, KS[0], base_row, sign_k, Kmax), "LIME": curves(f_mlp, Xk, LM, base_row, sign_k, Kmax)}
    rd = [curves(f_mlp, Xk, rr.random((len(Xk), p)) * sign_k[:, None], base_row, sign_k, Kmax) for _ in range(5)]
    FM["random"] = (np.mean([r[0] for r in rd], 0), np.mean([r[1] for r in rd], 0),
                    np.mean([r[2] for r in rd], 0).tolist(), np.mean([r[3] for r in rd], 0).tolist())
    CURM = {k: (v[2], v[3]) for k, v in FM.items()}
    tests = {}
    for a, b in [("TreeSHAP", "LIME"), ("TreeSHAP", "random")]:
        tests[f"LGBM del {a}<{b}"] = wilcoxon(F[a][0], F[b][0], alternative="less").pvalue
        tests[f"LGBM ins {a}>{b}"] = wilcoxon(F[a][1], F[b][1], alternative="greater").pvalue
    for a, b in [("KernelSHAP", "LIME"), ("KernelSHAP", "random")]:
        tests[f"MLP del {a}<{b}"] = wilcoxon(FM[a][0], FM[b][0], alternative="less").pvalue
        tests[f"MLP ins {a}>{b}"] = wilcoxon(FM[a][1], FM[b][1], alternative="greater").pvalue
    R["faithfulness"] = {"LightGBM": {k: {"deletion_area": float(v[0].mean()), "insertion_area": float(v[1].mean())} for k, v in F.items()},
                         "MLP": {k: {"deletion_area": float(v[0].mean()), "insertion_area": float(v[1].mean())} for k, v in FM.items()},
                         "wilcoxon_p": tests, "Kmax": Kmax, "n_lgbm": len(Xi), "n_mlp": len(Xk),
                         "mean_curves_LightGBM": {k: {"deletion": CUR[k][0], "insertion": CUR[k][1]} for k in F},
                         "mean_curves_MLP": {k: {"deletion": CURM[k][0], "insertion": CURM[k][1]} for k in FM}}
    log(f"{c} faithfulness LGBM: " + "  ".join(f"{k}: del={v['deletion_area']:.3f} ins={v['insertion_area']:.3f}"
                                               for k, v in R["faithfulness"]["LightGBM"].items()))
    log(f"{c} faithfulness MLP: " + "  ".join(f"{k}: del={v['deletion_area']:.3f} ins={v['insertion_area']:.3f}"
                                              for k, v in R["faithfulness"]["MLP"].items()))
    R["seconds"] = time.time() - t_all
    res[c] = R
    save("rq2_results.json", res)

# ---------- criteria (Holm over the LightGBM Wilcoxon tests of both datasets)
if all(c in res for c in ["D1", "D3"]):
    k21 = all(res[c]["W_seed"] >= 0.8 and res[c]["W_bootstrap"] >= 0.8 for c in ["D1", "D3"])
    k22 = all(res[c]["K2.2_margin"] >= 0.15 for c in ["D1", "D3"])
    ps = {f"{c}/{k}": v for c in ["D1", "D3"] for k, v in res[c]["faithfulness"]["wilcoxon_p"].items() if k.startswith("LGBM")}
    keys = sorted(ps, key=ps.get)
    m = len(keys)
    holm, running = {}, 0.0
    for i, kk in enumerate(keys):
        running = max(running, min(1.0, (m - i) * ps[kk]))
        holm[kk] = running
    k23 = all(v < 0.01 for v in holm.values())
    res["criteria"] = {"K2.1": k21, "K2.2": k22, "K2.3": k23, "holm_p": holm}
    save("rq2_results.json", res)
    log("RQ2 criteria:", res["criteria"])
log("RQ2 done")
