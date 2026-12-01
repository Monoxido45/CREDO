"""P15, block C, stage 2: choose the inference-time dropout rate on D_tr only, by the rule of
Section 2.2 (the P11 tuning stage of consolidated_run.py, applied to the rate instead of gamma).

For each split and training fraction of the stage-1 run (p15_generators.py: same split, same nested
subsample of D_tr), split the subsample into D_fit/D_tune (75/25, as tuning_stage), fit the QNN
on D_fit without dropout, draw a dropout bank on D_tune at each rate (B = 1000), and evaluate CREDO
(fixed gamma = 0.2, and adaptive gamma(x) at the default constants, gamma model fitted on D_fit)
by two-fold conformalization on D_tune: mean interval score, coverage, and coverage in the
quarter of D_tune points with the largest k-NN radius (CREDO's own support score). Rule, per
variant: among the rates with that coverage >= 0.9, the one with the smallest interval score; if
none, the rate with the largest coverage there. The chosen rate is then read off the stage-1 test
results (p15_analysis.py -selection).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p15_rate_selection.py -dataset protein -splits 0 1 2 3 4
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import consolidated_run as cr  # noqa: E402
from p15_generators import FRACTIONS, OUT, RATES, set_dropout_rate  # noqa: E402
from credo.credal_cp import CredalCPRegressor  # noqa: E402


def run(dataset, i, fractions, rates):
    data = pd.read_csv(os.path.join(cr.REPO, "data", f"{dataset}.csv"))
    seed = int(cr.generate_seeds(cr.SEED_INITIAL, cr.N_REP_SEEDS)[i])
    X, y = data.drop(columns=["target"]).to_numpy(), data["target"].to_numpy()
    X_trc, Xte, y_trc, yte = train_test_split(X, y, test_size=cr.PROP_TEST, random_state=seed)
    Xtr_all, Xca, ytr_all, yca = train_test_split(X_trc, y_trc, test_size=1 - cr.PROP_TRAIN,
                                                  random_state=seed)
    bs, _ = cr.batch_sizes(dataset, data.shape[0])
    order = np.random.default_rng(seed).permutation(len(ytr_all))  # as p15_generators / P10
    rows = []
    for frac in fractions:
        t0 = time.time()
        idx = order[: math.ceil(frac * len(ytr_all))]
        Xtr, ytr = Xtr_all[idx], ytr_all[idx]
        # tuning_stage, with the rate in place of the gamma configuration
        Xfit, Xtune, yfit, ytune = train_test_split(Xtr, ytr, test_size=cr.TUNE_FRACTION,
                                                    random_state=seed)
        torch.manual_seed(10_000 + i)
        torch.cuda.manual_seed(10_000 + i)
        net = cr.CredoQNN(input_size=Xfit.shape[1], alpha=cr.ALPHA, dropout=cr.CREDO_DROPOUT,
                          hidden_layers=cr.HIDDEN, use_gpu=True, undo_crossing=True)
        net.fit(Xfit, yfit, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
                lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
                fit_random_state=i, dropout_during_fit=False)
        gm = CredalCPRegressor(nc_type="Quantile", base_model=net, alpha=cr.ALPHA,
                               adaptive_gamma=True, gamma=cr.GAMMA, is_fitted=True)
        gm.fit_gamma(Xfit, heuristic="log", k=None)
        dist = cr.knn_last_distance(gm, Xtune)
        g_var = {"credo_fixed": np.full(len(ytune), cr.GAMMA),
                 "credo_adaptive": cr.gamma_from_distance(gm, dist, cr.GAMMA_MIN, cr.GAMMA_MAX,
                                                          cr.TAU_GAMMA)}
        perm = np.random.default_rng(seed % (2**32 - 1)).permutation(len(ytune))
        halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
        base = {"dataset": dataset, "split": i, "fraction": frac, "n_train": len(ytr),
                "n_tune": len(ytune)}
        res = []
        for p in rates:
            set_dropout_rate(net, p)
            lo, up = net.predict(Xtune, n_mc=cr.B_DROPOUT)
            srt = (np.sort(lo, axis=1), np.sort(up, axis=1))
            for method, g_all in g_var.items():
                mis, cov, sparse_cov = [], [], []
                for cal, ev in [(halves[0], halves[1]), (halves[1], halves[0])]:
                    lo_ev, up_ev, _ = cr.credo_interval((srt[0][cal], srt[1][cal]),
                                                        (srt[0][ev], srt[1][ev]),
                                                        g_all[cal], g_all[ev], ytune[cal])
                    y_ev = ytune[ev]
                    inside = (lo_ev <= y_ev) & (y_ev <= up_ev)
                    score = (up_ev - lo_ev) + 2 / cr.ALPHA * ((lo_ev - y_ev) * (y_ev < lo_ev)
                                                              + (y_ev - up_ev) * (y_ev > up_ev))
                    sparse = dist[ev] >= np.quantile(dist[ev], 0.75)
                    mis.append(score.mean())
                    cov.append(inside.mean())
                    sparse_cov.append(inside[sparse].mean())
                res.append({**base, "method": method, "rate": p, "tune_mis": float(np.mean(mis)),
                            "tune_cov": float(np.mean(cov)),
                            "tune_sparse_q4_cov": float(np.mean(sparse_cov))})
            del lo, up, srt
        for method in g_var:
            cand = [r for r in res if r["method"] == method]
            feas = [r for r in cand if r["tune_sparse_q4_cov"] >= 1 - cr.ALPHA]
            pick = (min(feas, key=lambda r: r["tune_mis"]) if feas
                    else max(cand, key=lambda r: r["tune_sparse_q4_cov"]))
            for r in cand:
                r["selected"] = r is pick
                r["any_feasible"] = bool(feas)
        rows += res
        del net
        print(f"{dataset} split {i} fraction {frac}: {time.time() - t0:.0f} s; chosen "
              + ", ".join(f"{r['method']}={r['rate']}" for r in res if r["selected"]), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-dataset", required=True)
    ap.add_argument("-splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("-fractions", type=float, nargs="+", default=FRACTIONS)
    ap.add_argument("-rates", type=float, nargs="+", default=RATES)
    a = ap.parse_args()
    out = os.path.join(OUT, "selection")
    os.makedirs(out, exist_ok=True)
    for i in a.splits:
        path = os.path.join(out, f"{a.dataset}_split{i}.csv")
        if os.path.exists(path):
            continue
        pd.DataFrame(run(a.dataset, i, a.fractions, a.rates)).to_csv(path, index=False)
