"""S1 diagnostic: marginal coverage of CREDO and CQR under re-partitions of calibration and test.

For a few splits of one dataset, fit the models exactly as ``comparisons/credo_comparisons.py``
does with the ``run_experiments.sh`` defaults. Then pool the calibration and test points and
re-partition the pool R times, keeping the two sizes, without retraining. Given the training set,
the pooled points are exchangeable, so for an envelope map fixed by the training set the mean
coverage over re-partitions must be at least ceil((n+1)(1-alpha))/(n+1), up to Monte Carlo error.

Each pooled point gets M independent replicates of three sets of dropout endpoint draws:
  cal1000  -- B = 1000, as ``CredalCPRegressor.calibrate`` uses (``N_samples_MC=n_MCMC``);
  test500  -- B = 500,  as ``CredalCPRegressor.predict`` uses (its default ``n_samples``);
  test1000 -- B = 1000, an independent replicate, for the matched-B variants.
Variants: calibration envelopes always use cal1000. Test envelopes use test500 ("pipeline") or
test1000 ("matchedB"). In each re-partition every point uses a randomly chosen replicate for
the role it plays, so the mean over re-partitions also averages over dropout masks. The threshold is either the code's ``np.quantile(s, ceil((n+1)(1-a))/n)``
("npq") or the exact ceil((n+1)(1-a))-th order statistic ("exact").

Adaptive CREDO reuses the fixed-CREDO network (the pipeline fits a second network with the same
seed and data). Its gamma(x) comes from ``CredalCPRegressor.fit_gamma``/``compute_gamma``.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/s1_coverage_diagnostic.py -dataset electric -splits 0 1 2
  python comparisons/tmlr_review/s1_coverage_diagnostic.py -summarize
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARISONS = os.path.dirname(HERE)
REPO = os.path.dirname(COMPARISONS)
sys.path.insert(0, COMPARISONS)

from uacqr import uacqr  # noqa: E402
from credo.credal_cp import CredalCPRegressor  # noqa: E402
from credo.utils import average_coverage  # noqa: E402

# Settings of the submitted run (credo_comparisons.py defaults + run_experiments.sh).
ALPHA = 0.1
GAMMA = 0.2
GAMMA_MIN = 0.1
GAMMA_MAX = 0.9
TAU_GAMMA = 1.0
CREDO_DROPOUT = 0.1
HIDDEN = [64, 64, 32]
N_MCMC = 1000          # B used in CredalCPRegressor.calibrate
N_PRED_DEFAULT = 500   # B used in CredalCPRegressor.predict (default n_samples)
SEED_INITIAL = 125
N_REP_SEEDS = 50
PROP_TEST = 0.2
PROP_TRAIN = 0.7
METHOD_ORDER = ["credo", "credo_adaptive", "cqr", "cqrr", "uacqrs", "uacqrp", "epic"]

OUT_RAW = os.path.join(REPO, "results", "tmlr_review", "S1")
OUT_SUMMARY = os.path.join(REPO, "paper_results", "tmlr_review", "S1")


def generate_seeds(seed_initial, n_rep):
    # identical to credo_comparisons.generate_seeds
    np.random.seed(seed_initial)
    return np.random.randint(0, 2**31 - 1, size=n_rep)


def batch_size_for(dataset, n):
    # identical to credo_comparisons.run_experiment
    bs = 32
    if n > 10000:
        bs = 125
    if dataset == "WEC":
        bs = 250
    return bs


def competitor_qnn_params(batch_size, B=100):
    # identical to credo_comparisons.make_competitor_qnn_params for base_model="qnn"
    return {
        "lr": 1e-3, "epochs": 2000, "batch_size": batch_size, "dropout": 0.0,
        "epoch_model_tracking": False, "normalize": True, "weight_decay": 1e-6,
        "hidden_layers": HIDDEN, "batch_norm": True, "gamma": 0.99, "step_size": 10,
        "verbose": False, "undo_quantile_crossing": True, "use_gpu": True, "patience": 50,
        "validation_fraction": 0.2, "min_saved_models": min(B + 1, 1000), "max_saved_models": 1000,
    }


def rowwise_quantile(samples, q):
    """np.quantile(samples[i], q[i]) for every row, with numpy's default linear interpolation."""
    s = np.sort(samples, axis=1)
    B = s.shape[1]
    h = (B - 1) * np.asarray(q)
    lo = np.floor(h).astype(int)
    hi = np.minimum(lo + 1, B - 1)
    frac = h - lo
    rows = np.arange(s.shape[0])
    return s[rows, lo] + frac * (s[rows, hi] - s[rows, lo])


def thresholds(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    npq = np.quantile(scores, k / n)              # as in CredalCPRegressor.calibrate
    exact = np.partition(scores, k - 1)[k - 1]    # k-th order statistic, as in uacqr.calibrate
    return npq, exact, k


def run_split(dataset, i, R, M, verbose=True):
    t0 = time.time()
    data = pd.read_csv(os.path.join(REPO, "data", f"{dataset}.csv"))
    seed = generate_seeds(SEED_INITIAL, N_REP_SEEDS)[i]
    X = data.drop(columns=["target"])
    y = data["target"]
    X_trc, X_test, y_trc, y_test = train_test_split(X, y, test_size=PROP_TEST, random_state=seed)
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_trc, y_trc, test_size=1 - PROP_TRAIN, random_state=seed)
    bs = batch_size_for(dataset, data.shape[0])

    # --- CQR through the UACQR object, as in fit_methods -------------------------------------
    t = time.time()
    uq = uacqr(competitor_qnn_params(bs, B=100), q_lower=ALPHA / 2 * 100,
               q_upper=(1 - ALPHA / 2) * 100, model_type="neural_net", B=100, random_state=i,
               uacqrs_agg="std", bootstrapping_for_uacqrp=False)
    uq.fit(X_train, y_train)
    uq.calibrate(X_calib, y_calib)
    pred = uq.predict_uacqr(X_test)
    cover_cqr_orig = average_coverage(pred["CQR"]["upper"], pred["CQR"]["lower"], y_test.to_numpy())
    time_uacqr = time.time() - t

    Xtr, ytr = X_train.to_numpy(), y_train.to_numpy()
    Xca, yca = X_calib.to_numpy(), y_calib.to_numpy()
    Xte, yte = X_test.to_numpy(), y_test.to_numpy()
    X_pool = np.vstack([Xca, Xte])
    y_pool = np.concatenate([yca, yte])
    n_cal, n_test = len(yca), len(yte)

    cqr_lo = np.asarray(uq.cqr_base_model.predict(X_pool)[0]).reshape(-1)
    cqr_hi = np.asarray(uq.cqr_base_model.predict(X_pool)[-1]).reshape(-1)
    del uq
    # the pooled CQR predictions must reproduce the original-partition CQR coverage
    s_cal = np.maximum(cqr_lo[:n_cal] - yca, yca - cqr_hi[:n_cal])
    tau_cqr = thresholds(s_cal, ALPHA)[1]
    check = np.mean((cqr_lo[n_cal:] - tau_cqr <= yte) & (yte <= cqr_hi[n_cal:] + tau_cqr))
    assert np.isclose(check, cover_cqr_orig), (check, cover_cqr_orig)

    # --- fixed CREDO, fit + calibrate + predict exactly as fit_methods -------------------------
    t = time.time()
    cp = CredalCPRegressor(nc_type="Quantile", base_model="QNN", alpha=ALPHA,
                           adaptive_gamma=False, gamma=GAMMA)
    cp.fit(Xtr, ytr, weight_decay=1e-6, step_size=10, gamma=0.99, hidden_layers=HIDDEN,
           dropout=CREDO_DROPOUT, dropout_during_fit=False, epochs=2000, patience=50, lr=1e-3,
           batch_size=bs, verbose=0, random_seed_fit=i)
    time_credo_fit = time.time() - t
    cp.calibrate(Xca, yca, N_samples_MC=N_MCMC)
    # Emulate the submitted code (before the S1 fix): B = 500 at test time and the interpolated
    # threshold np.quantile(s, k/n) instead of the exact order statistic.
    n_c = len(cp.nc_scores)
    old_cutoff = np.quantile(cp.nc_scores, math.ceil((n_c + 1) * (1 - ALPHA)) / n_c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = cp.predict(Xte, n_samples=N_PRED_DEFAULT)
    shift = old_cutoff - cp.cutoff
    cover_credo_orig = average_coverage(p[:, 1] + shift, p[:, 0] - shift, yte)

    # --- adaptive gamma(x), from the training set only ----------------------------------------
    ad = CredalCPRegressor(nc_type="Quantile", base_model=cp.base_model, alpha=ALPHA,
                           adaptive_gamma=True, gamma=GAMMA, is_fitted=True)
    ad.fit_gamma(Xtr, heuristic="log", k=None)
    gamma_x = ad.compute_gamma(X_pool, gamma_max=GAMMA_MAX, tau=TAU_GAMMA, gamma_min=GAMMA_MIN)

    # --- fresh, independent endpoint draws for the whole pool ---------------------------------
    # M independent replicates per point and mode. In each re-partition, every point draws one
    # replicate for the role it plays, so the average over re-partitions also averages over the
    # dropout masks, as the pipeline's fresh draws do.
    t = time.time()
    N = n_cal + n_test
    env = {(kind, mode): (np.empty((M, N)), np.empty((M, N)))
           for kind in ["fixed", "adaptive"] for mode in ["cal1000", "test500", "test1000"]}
    for m in range(M):
        for mode, B in [("cal1000", N_MCMC), ("test500", N_PRED_DEFAULT), ("test1000", N_MCMC)]:
            qlo, qhi = cp.base_model.predict(X_pool, n_mc=B)
            env[("fixed", mode)][0][m] = np.quantile(qlo, GAMMA / 2, axis=1)
            env[("fixed", mode)][1][m] = np.quantile(qhi, 1 - GAMMA / 2, axis=1)
            env[("adaptive", mode)][0][m] = rowwise_quantile(qlo, gamma_x / 2)
            env[("adaptive", mode)][1][m] = rowwise_quantile(qhi, 1 - gamma_x / 2)
            if m == 0 and mode == "cal1000":  # vectorized quantile == numpy, on a few rows
                for r in range(5):
                    assert np.isclose(env[("adaptive", mode)][0][0, r],
                                      np.quantile(qlo[r], gamma_x[r] / 2))
            del qlo, qhi
    time_draws = time.time() - t
    mean_env_width = {f"{kind}_{mode}": float(np.mean(v[1] - v[0])) for (kind, mode), v in env.items()}

    # --- re-partitions -------------------------------------------------------------------------
    rng = np.random.default_rng(20261124 + 1000 * i)
    variants = {}
    for kind in ["fixed", "adaptive"]:
        for test_mode, tag in [("test500", "pipeline"), ("test1000", "matchedB")]:
            for thr in ["npq", "exact"]:
                variants[f"credo_{kind}_{tag}_{thr}"] = (kind, test_mode, thr)
    cov = {name: np.empty(R) for name in list(variants) + ["cqr_exact"]}
    thr_gap = {f"credo_{kind}": np.empty(R) for kind in ["fixed", "adaptive"]}
    for r in range(R):
        perm = rng.permutation(N)
        ic, it = perm[:n_cal], perm[n_cal:]
        yc, yt = y_pool[ic], y_pool[it]
        mc = rng.integers(M, size=n_cal)   # replicate used by each calibration point
        mt = rng.integers(M, size=n_test)  # replicate used by each test point
        taus = {}
        for kind in ["fixed", "adaptive"]:
            clo, chi = env[(kind, "cal1000")]
            s = np.maximum(clo[mc, ic] - yc, yc - chi[mc, ic])
            taus[kind] = thresholds(s, ALPHA)
            thr_gap[f"credo_{kind}"][r] = taus[kind][0] - taus[kind][1]
        for name, (kind, test_mode, thr) in variants.items():
            tlo, thi = env[(kind, test_mode)]
            tau = taus[kind][0] if thr == "npq" else taus[kind][1]
            cov[name][r] = np.mean((tlo[mt, it] - tau <= yt) & (yt <= thi[mt, it] + tau))
        s = np.maximum(cqr_lo[ic] - yc, yc - cqr_hi[ic])
        tau = thresholds(s, ALPHA)[1]
        cov["cqr_exact"][r] = np.mean((cqr_lo[it] - tau <= yt) & (yt <= cqr_hi[it] + tau))

    k = math.ceil((n_cal + 1) * (1 - ALPHA))
    raw_path = os.path.join(REPO, "results", "raw", dataset, f"{dataset}_cover_qnn_raw.pkl")
    submitted = np.asarray(pickle.load(open(raw_path, "rb")), dtype=float)[i]
    out = {
        "dataset": dataset, "split": i, "seed": int(seed), "R": R, "M": M,
        "n_train": len(ytr), "n_cal": n_cal, "n_test": n_test,
        "target_k_over_n_plus_1": k / (n_cal + 1),
        "orig_cover_credo": float(cover_credo_orig), "submitted_cover_credo": float(submitted[0]),
        "orig_cover_cqr": float(cover_cqr_orig), "submitted_cover_cqr": float(submitted[2]),
        "mean_cover": {name: float(v.mean()) for name, v in cov.items()},
        "se_cover": {name: float(v.std(ddof=1) / np.sqrt(R)) for name, v in cov.items()},
        "mean_tau_npq_minus_exact": {name: float(v.mean()) for name, v in thr_gap.items()},
        "mean_gamma_x_pool": float(gamma_x.mean()),
        "mean_envelope_width": mean_env_width,
        "seconds": {"uacqr_fit_calib_pred": time_uacqr, "credo_fit": time_credo_fit,
                    "pool_draws": time_draws, "total": time.time() - t0},
    }
    os.makedirs(OUT_RAW, exist_ok=True)
    stem = os.path.join(OUT_RAW, f"{dataset}_split{i}")
    np.savez_compressed(stem + "_coverages.npz", **cov)
    with open(stem + ".json", "w") as f:
        json.dump(out, f, indent=2)
    if verbose:
        print(json.dumps({k_: out[k_] for k_ in ["dataset", "split", "orig_cover_credo",
                                                   "submitted_cover_credo", "orig_cover_cqr",
                                                   "submitted_cover_cqr", "seconds"]}, indent=1))
    return out


def summarize():
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT_RAW, "*_split*.json"))):
        o = json.load(open(path))
        for name, m in o["mean_cover"].items():
            rows.append({"dataset": o["dataset"], "split": o["split"], "variant": name,
                         "mean_cover": m, "se_cover": o["se_cover"][name],
                         "target": o["target_k_over_n_plus_1"], "n_cal": o["n_cal"], "M": o.get("M"),
                         "n_test": o["n_test"], "R": o["R"],
                         "orig_cover_credo": o["orig_cover_credo"],
                         "submitted_cover_credo": o["submitted_cover_credo"],
                         "orig_cover_cqr": o["orig_cover_cqr"],
                         "submitted_cover_cqr": o["submitted_cover_cqr"]})
    df = pd.DataFrame(rows)
    os.makedirs(OUT_SUMMARY, exist_ok=True)
    df.to_csv(os.path.join(OUT_SUMMARY, "coverage_repartition_by_split.csv"), index=False)
    # pooled over splits: mean of split means; SE combines within-split MC error and
    # between-split variation (splits are independent draws of the training set)
    agg = df.groupby(["dataset", "variant"]).agg(
        n_splits=("split", "nunique"), mean_cover=("mean_cover", "mean"),
        sd_between=("mean_cover", "std"), target=("target", "mean")).reset_index()
    agg["se"] = agg["sd_between"] / np.sqrt(agg["n_splits"])
    agg["gap_to_target_in_se"] = (agg["mean_cover"] - agg["target"]) / agg["se"]
    agg.to_csv(os.path.join(OUT_SUMMARY, "coverage_repartition_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(agg.round(5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-dataset", type=str)
    ap.add_argument("-splits", type=int, nargs="+", default=[0])
    ap.add_argument("-R", type=int, default=500)
    ap.add_argument("-M", type=int, default=40)
    ap.add_argument("-summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
    else:
        torch.backends.cudnn.benchmark = False
        for i in args.splits:
            run_split(args.dataset, i, args.R, args.M)
