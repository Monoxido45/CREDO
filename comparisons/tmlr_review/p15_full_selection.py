"""P15, block C, option (b): inference-time dropout rate chosen on D_tr, all 15 datasets x 50 splits.

The decision rule was fixed before the run.
Per dataset and S2 split:

1. Refit the S2 network (consolidated_run.run_split, production mode: same seed, same call order,
   no dropout in training). Check: its CQR must reproduce S2's exactly, so that every new output
   is paired with the S2 outputs (same network, same splits).
2. Choose the rate on D_tr only, by the stage-2 rule (p15_rate_selection.py): D_fit/D_tune is the
   S2 tuning-stage split (75/25 of D_tr, same seed), QNN on D_fit; for each rate in RATES a bank on
   D_tune, two-fold conformalization, and among the rates with coverage >= 0.9 in the quarter of
   D_tune with the largest own k-NN radius the smallest interval score (if none, the largest
   coverage there); separately for fixed and adaptive CREDO. Check: at rate 0.1 the D_tune
   metrics must reproduce S2's tuning table (same network, same first bank).
3. Banks at the new rates (0.05, 0.025, 0.01; B = 1000) on the calibration and test points;
   CREDO fixed and adaptive, UACQR-S/P on each. Rate 0.1 is S2's (read from the S2 file).
4. The selected variant: credo_{fixed,adaptive}_dropsel_* at each one's chosen rate, and
   uacqr{s,p}_dropsel_* on the draws of the rate chosen for adaptive CREDO (matched comparison).

Output: results/tmlr_review/P15/full/<dataset>/split_<i>.npz (new keys only; the analysis reads
them next to S2's file).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p15_full_selection.py -dataset concrete -splits 0 1
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import consolidated_run as cr  # noqa: E402
from p15_generators import OUT, set_dropout_rate, uacqr_on  # noqa: E402
from uacqr import uacqr  # noqa: E402
from credo.credal_cp import CredalCPRegressor  # noqa: E402

RATES = [0.1, 0.05, 0.025, 0.01]  # selection grid (stage 2); 0.1 first, as S2's tuning bank
NEW_RATES = [0.05, 0.025, 0.01]
FULL = os.path.join(OUT, "full")


def tag(p):
    return "dropout" if p == 0.1 else "dropout_r" + f"{p:g}".replace("0.", "")


def credo_arrays(banks, kind, Xtr, ytr, Xca, yca, Xte):
    """CREDO at the defaults on a dropout bank, with the per-point outputs S2 stores."""
    cp = CredalCPRegressor(nc_type="Quantile", base_model=cr.DropoutBankCredo(banks), alpha=cr.ALPHA,
                           adaptive_gamma=(kind == "adaptive"), gamma=cr.GAMMA, is_fitted=True)
    cp.fit(Xtr, ytr, nn_type="MC_Dropout", base_model_type="QNN", heuristic_gamma="log", k=None)
    if kind == "adaptive":
        cp.calibrate(Xca, yca, N_samples_MC=cr.B_DROPOUT, gamma_max=cr.GAMMA_MAX,
                     gamma_min=cr.GAMMA_MIN, tau=cr.TAU_GAMMA)
    else:
        cp.calibrate(Xca, yca, N_samples_MC=cr.B_DROPOUT)
    pred, alea, epis = cp.predict(Xte, disentangle=True)
    return {"lower": pred[:, 0], "upper": pred[:, 1], "tau": np.float64(cp.cutoff),
            "ell": pred[:, 0] + cp.cutoff, "u": pred[:, 1] - cp.cutoff,
            "UA": np.asarray(alea), "UE": np.asarray(epis),
            "gamma": np.asarray(cp.gamma_quantiles, dtype=float)}


def choose_rate(Xtr, ytr, seed, i, bs):
    """Stage-2 rule on S2's tuning split; returns the table and the chosen rate per variant."""
    Xfit, Xtune, yfit, ytune = train_test_split(Xtr, ytr, test_size=cr.TUNE_FRACTION,
                                                random_state=seed)
    torch.manual_seed(10_000 + i)
    torch.cuda.manual_seed(10_000 + i)
    net = cr.CredoQNN(input_size=Xfit.shape[1], alpha=cr.ALPHA, dropout=cr.CREDO_DROPOUT,
                      hidden_layers=cr.HIDDEN, use_gpu=True, undo_crossing=True)
    net.fit(Xfit, yfit, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
            lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
            fit_random_state=i, dropout_during_fit=False)
    gm = CredalCPRegressor(nc_type="Quantile", base_model=net, alpha=cr.ALPHA, adaptive_gamma=True,
                           gamma=cr.GAMMA, is_fitted=True)
    gm.fit_gamma(Xfit, heuristic="log", k=None)
    dist = cr.knn_last_distance(gm, Xtune)
    g_var = {"credo_fixed": np.full(len(ytune), cr.GAMMA),
             "credo_adaptive": cr.gamma_from_distance(gm, dist, cr.GAMMA_MIN, cr.GAMMA_MAX,
                                                      cr.TAU_GAMMA)}
    perm = np.random.default_rng(seed % (2**32 - 1)).permutation(len(ytune))
    halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    rows = []
    for p in RATES:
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
            rows.append({"method": method, "rate": p, "mis": float(np.mean(mis)),
                         "cov": float(np.mean(cov)), "sparse_q4_cov": float(np.mean(sparse_cov))})
    chosen, feasible = {}, {}
    for method in g_var:
        cand = [r for r in rows if r["method"] == method]
        feas = [r for r in cand if r["sparse_q4_cov"] >= 1 - cr.ALPHA]
        pick = (min(feas, key=lambda r: r["mis"]) if feas
                else max(cand, key=lambda r: r["sparse_q4_cov"]))
        chosen[method], feasible[method] = pick["rate"], bool(feas)
    return rows, chosen, feasible


def run_split(dataset, i):
    T = {}
    s2 = dict(np.load(os.path.join(cr.OUT_ROOT, dataset, f"split_{i}.npz"), allow_pickle=True))
    data = pd.read_csv(os.path.join(cr.REPO, "data", f"{dataset}.csv"))
    seed = int(cr.generate_seeds(cr.SEED_INITIAL, cr.N_REP_SEEDS)[i])
    X, y = data.drop(columns=["target"]), data["target"]
    X_trc, X_test, y_trc, y_test = train_test_split(X, y, test_size=cr.PROP_TEST, random_state=seed)
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_trc, y_trc, test_size=1 - cr.PROP_TRAIN, random_state=seed)
    bs, _ = cr.batch_sizes(dataset, data.shape[0])
    Xtr, ytr = X_train.to_numpy(), y_train.to_numpy()
    Xca, yca = X_calib.to_numpy(), y_calib.to_numpy()
    Xte, yte = X_test.to_numpy(), y_test.to_numpy()
    assert np.array_equal(yte, s2["y_test"]) and np.array_equal(yca, s2["y_calib"])

    # 1. the S2 network: same seed and call order as consolidated_run.run_split (production)
    torch.manual_seed(i)
    torch.cuda.manual_seed(i)
    _ = uacqr(cr.competitor_qnn_params(bs, B=cr.B_EPOCH), q_lower=cr.ALPHA / 2 * 100,
              q_upper=(1 - cr.ALPHA / 2) * 100, model_type="neural_net", B=cr.B_EPOCH,
              random_state=i, uacqrs_agg="std", bootstrapping_for_uacqrp=False)
    t = time.time()
    net = cr.CredoQNN(input_size=Xtr.shape[1], alpha=cr.ALPHA, dropout=cr.CREDO_DROPOUT,
                      hidden_layers=cr.HIDDEN, use_gpu=True, undo_crossing=True)
    net.fit(Xtr, ytr, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
            lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
            fit_random_state=i, dropout_during_fit=False, epoch_model_tracking=True,
            min_saved_models=cr.B_EPOCH + 1, max_saved_models=1000)
    T["net_fit"] = time.time() - t
    ep = cr.EpochAdapter(net)
    det = {cr.array_key(Xs): ep.predict(Xs) for Xs in (Xca, Xte)}
    net.saved_models = []  # epoch states are not needed here

    # 2. rate chosen on D_tr
    t = time.time()
    tuning, chosen, feasible = choose_rate(Xtr, ytr, seed, i, bs)
    T["rate_selection"] = time.time() - t
    s2_tun = json.loads(str(s2["tuning_table"]))
    s2_fix = next(r for r in s2_tun if r["kind"] == "fixed" and r["gamma_or_gmin"] == cr.GAMMA)
    s2_ad = next(r for r in s2_tun if r["kind"] == "adaptive" and r["gamma_or_gmin"] == cr.GAMMA_MIN
                 and r["gmax"] == cr.GAMMA_MAX and r["tau"] == cr.TAU_GAMMA)
    mine = {r["method"]: r for r in tuning if r["rate"] == 0.1}
    check_tuning = max(abs(s2_fix[k] - mine["credo_fixed"][k]) + abs(s2_ad[k] - mine["credo_adaptive"][k])
                       for k in ["mis", "cov", "sparse_q4_cov"])

    # 3. banks at the new rates; rate 0.1 is S2's
    out = {}
    check_cqr = []
    for p in NEW_RATES:
        t = time.time()
        set_dropout_rate(net, p)
        b = cr.Banks()
        b.put("dropout", Xca, net.predict(Xca, n_mc=cr.B_DROPOUT))
        b.put("dropout", Xte, net.predict(Xte, n_mc=cr.B_DROPOUT))
        for Xs in (Xca, Xte):
            b.put("det", Xs, det[cr.array_key(Xs)])
        for kind in ["fixed", "adaptive"]:
            for k, v in credo_arrays(b, kind, Xtr, ytr, Xca, yca, Xte).items():
                out[f"credo_{kind}_{tag(p)}_{k}"] = v
        pu = uacqr_on(cr.DropoutBankUACQR(b), cr.B_DROPOUT, bs, i, Xca, yca, Xte)
        check_cqr.append(max(np.max(np.abs(pu["CQR"][0] - s2["cqr_lower"])),
                             np.max(np.abs(pu["CQR"][1] - s2["cqr_upper"]))))
        for m, key in [("UACQR-S", "uacqrs"), ("UACQR-P", "uacqrp")]:
            out[f"{key}_{tag(p)}_lower"], out[f"{key}_{tag(p)}_upper"] = pu[m]
        del b, pu
        T[f"rate_{p}"] = time.time() - t
    del net

    # 4. the selected variant
    def src(key):
        return s2 if key in s2 else out
    fields = ["lower", "upper", "tau", "ell", "u", "UA", "UE", "gamma"]
    for kind in ["fixed", "adaptive"]:
        tg = tag(chosen[f"credo_{kind}"])
        for f in fields:
            k = f"credo_{kind}_{tg}_{f}"
            out[f"credo_{kind}_dropsel_{f}"] = src(k)[k]
    tg = tag(chosen["credo_adaptive"])
    for key in ["uacqrs", "uacqrp"]:
        for f in ["lower", "upper"]:
            out[f"{key}_dropsel_{f}"] = src(f"{key}_{tg}_{f}")[f"{key}_{tg}_{f}"]
    out["chosen_rate_credo_fixed"] = np.float64(chosen["credo_fixed"])
    out["chosen_rate_credo_adaptive"] = np.float64(chosen["credo_adaptive"])
    out["rate_feasible_credo_fixed"] = np.bool_(feasible["credo_fixed"])
    out["rate_feasible_credo_adaptive"] = np.bool_(feasible["credo_adaptive"])
    out["rate_tuning_table"] = np.array(json.dumps(tuning))
    out["check_cqr_maxabs"] = np.float64(max(check_cqr))
    out["check_tuning_maxabs"] = np.float64(check_tuning)
    out["meta"] = np.array(json.dumps({"dataset": dataset, "split": i, "seed": seed, "seconds": T,
                                       "rates": RATES, "new_rates": NEW_RATES}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-dataset", required=True)
    ap.add_argument("-splits", type=int, nargs="+", default=list(range(cr.N_REP_SEEDS)))
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    os.makedirs(os.path.join(FULL, a.dataset), exist_ok=True)
    for i in a.splits:
        path = os.path.join(FULL, a.dataset, f"split_{i}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            out = run_split(a.dataset, i)
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        print(f"{a.dataset} split {i}: {time.time() - t0:.0f} s; chosen fixed "
              f"{out['chosen_rate_credo_fixed']:g}, adaptive {out['chosen_rate_credo_adaptive']:g}; "
              f"checks cqr {out['check_cqr_maxabs']:.2e}, tuning {out['check_tuning_maxabs']:.2e}",
              flush=True)


if __name__ == "__main__":
    main()
