"""S2 consolidated run: one shared QNN per split, every method, per-point outputs.

Main run of the revision. Per dataset x split (the
submission's seeds and splits):

1. Fit one QNN (CREDO's QuantileRegressionNN, dropout inactive during training, epoch states
   tracked) -- the same fit as ``fit_credo_qnn_backbone`` in ``credo_comparisons.py``.
2. Endpoint banks for the calibration and test points, computed once and shared by all methods:
   - dropout bank: B = 1000 inference-time-dropout draws per point;
   - epoch bank: the 100 epoch states UACQR uses (its code takes the last 101 states and
     overwrites the newest with +-inf);
   - the deterministic (best-validation) prediction.
3. Methods: CQR, CQR-r, UACQR-S/P on the epoch bank and on the dropout bank, CREDO fixed and
   adaptive on the dropout bank (default and every grid configuration) and on the epoch bank,
   EPIC.
4. P11 tuning stage (D_tr only): split D_tr into D_fit/D_tune (75/25), fit a QNN on D_fit,
   evaluate every gamma configuration by two-fold conformalization on D_tune, and record the
   selection.
5. Save per-point outputs to ``results/tmlr_review/S2/<dataset>/split_<i>.npz``.

Modes:
  production -- torch is seeded with the split index before the network is built, so every
                split is reproducible on its own (splits can run in any order and in parallel).
  validate   -- reproduces ``credo_comparisons.py --credo-first-qnn-backbone -n_rep 1`` (split 0)
                bit for bit for CQR, CQR-r, UACQR-S/P (epoch), EPIC and fixed CREDO: torch is
                seeded once with 125 at process start, as that script does, and no tuning stage.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/consolidated_run.py -dataset concrete -splits 0 1 2
  python comparisons/tmlr_review/consolidated_run.py -dataset concrete -splits 0 -mode validate
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARISONS = os.path.dirname(HERE)
REPO = os.path.dirname(COMPARISONS)
sys.path.insert(0, COMPARISONS)

from uacqr import uacqr  # noqa: E402
from epic import QuantileScore, EPIC_split  # noqa: E402
from outlier_detection import select_outlier_inlier_indices  # noqa: E402
from credo.credal_cp import CredalCPRegressor, conformal_threshold  # noqa: E402
from credo.epistemic_models import QuantileRegressionNN as CredoQNN  # noqa: E402
from credo.utils import scarcity_scores_knn, scarcity_scores_isolation_forest  # noqa: E402

# ---- settings of the submitted run (credo_comparisons.py defaults + run_experiments.sh) --------
ALPHA = 0.1
GAMMA = 0.2
GAMMA_MIN = 0.1
GAMMA_MAX = 0.9
TAU_GAMMA = 1.0
CREDO_DROPOUT = 0.1
HIDDEN = [64, 64, 32]
B_DROPOUT = 1000
B_EPOCH = 100
SEED_INITIAL = 125
N_REP_SEEDS = 50
PROP_TEST = 0.2
PROP_TRAIN = 0.7
MDN_PARAMS = {"num_components": 5, "dropout_rate": 0.5, "hidden_layers": [64, 64], "patience": 50,
              "epochs": 2000, "scale": True, "batch_size": 40, "normalize_y": True, "verbose": 0,
              "type": "gaussian"}
# gamma grids of appendix:gamma_ablation (comparisons/gamma_ablation.py defaults)
GAMMA_GRID = [0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75]
ADAPTIVE_GRID = [(gmin, gmax, tau) for gmin in [0.01, 0.05, 0.1]
                 for gmax in [0.5, 0.75, 0.9] for tau in [0.5, 1.0, 2.0]]
# P12: full dropout banks are kept for the sensitivity datasets of appendix:gamma_ablation
SENS_DATASETS = ["airfoil", "concrete", "winered", "winewhite", "meps19"]
N_SPLITS_KEEP_BANK = 15
TUNE_FRACTION = 0.25

OUT_ROOT = os.path.join(REPO, "results", "tmlr_review", "S2")


# ---- helpers copied from credo_comparisons.py (that module parses argv at import) -------------
def generate_seeds(seed_initial, n_rep):
    np.random.seed(seed_initial)
    return np.random.randint(0, 2**31 - 1, size=n_rep)


def batch_sizes(dataset, n):
    bs, mdn_bs = 32, 40
    if n > 10000:
        bs, mdn_bs = 125, 120
    if dataset == "WEC":
        bs, mdn_bs = 250, 250
    return bs, mdn_bs


def competitor_qnn_params(batch_size, B=100):
    return {
        "lr": 1e-3, "epochs": 2000, "batch_size": batch_size, "dropout": 0.0,
        "epoch_model_tracking": False, "normalize": True, "weight_decay": 1e-6,
        "hidden_layers": HIDDEN, "batch_norm": True, "gamma": 0.99, "step_size": 10,
        "verbose": False, "undo_quantile_crossing": True, "use_gpu": True, "patience": 50,
        "validation_fraction": 0.2, "min_saved_models": min(B + 1, 1000), "max_saved_models": 1000,
    }


def resolve_outlier_embedding(dataset, detector, embedding="tsne"):
    if dataset == "WEC" and detector == "isolation_forest" and embedding == "tsne":
        return "original"
    return embedding


class EpochAdapter:
    """credo_comparisons.CredoQNNUACQRAdapter: deterministic predictions and saved epoch states."""

    def __init__(self, model):
        self.model = model

    def predict(self, X, ensembling=None, use_mcdropout=False):
        X = np.asarray(X)
        if ensembling is None:
            lower, upper = self.model.predict(X, n_mc=1, use_mcdropout=False)
            return lower[:, 0], upper[:, 0]
        states = self.model.saved_models[-int(ensembling):]
        if len(states) < int(ensembling):
            raise RuntimeError("fewer saved training states than the UACQR ensemble requires")
        current_state = deepcopy(self.model.model.state_dict())
        lower_samples, upper_samples = [], []
        try:
            for state in states:
                self.model.model.load_state_dict(state)
                lower, upper = self.model.predict(X, n_mc=1, use_mcdropout=False)
                lower_samples.append(lower[:, 0])
                upper_samples.append(upper[:, 0])
        finally:
            self.model.model.load_state_dict(current_state)
            self.model.model.eval()
        return np.stack((np.stack(lower_samples, axis=1), np.stack(upper_samples, axis=1)), axis=0)


# ---- shared endpoint banks --------------------------------------------------------------------
def array_key(X):
    a = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    return hashlib.sha1(a.tobytes()).hexdigest() + str(a.shape)


class Banks:
    """Endpoint draws per point set (calibration, test), looked up by the content of X."""

    def __init__(self):
        self.dropout, self.epoch, self.det = {}, {}, {}

    def put(self, store, X, value):
        getattr(self, store)[array_key(X)] = value

    def get(self, store, X):
        return getattr(self, store)[array_key(X)]


class DropoutBankCredo(BaseEstimator):
    """Base model for CredalCPRegressor (QNN, MC_Dropout path) that serves the dropout bank.

    A BaseEstimator, so that CredalCPRegressor treats it as a fitted model (as the pipeline's QNN).
    """

    def __init__(self, banks):
        self.banks = banks

    def predict(self, X, n_mc=B_DROPOUT, use_mcdropout=True):
        lo, up = self.banks.get("dropout", X)
        assert lo.shape[1] == n_mc, (lo.shape, n_mc)
        return lo, up


class EpochBankCredo(BaseEstimator):
    """Base model for CredalCPRegressor (QNN, Ensemble path) that serves the epoch bank."""

    def __init__(self, banks):
        self.banks = banks

    def predict_ensemble(self, X):
        return self.banks.get("epoch", X)


class DropoutBankUACQR:
    """UACQR model that sees the dropout bank as its B ensemble members.

    UACQR asks for B+1 members and overwrites the last with +-inf, so a dummy column (the
    deterministic prediction) is appended; UACQR therefore uses exactly the B dropout draws.
    """

    def __init__(self, banks):
        self.banks = banks

    def predict(self, X, ensembling=None, use_mcdropout=False):
        lo_d, up_d = self.banks.get("det", X)
        if ensembling is None:
            return lo_d, up_d
        lo, up = self.banks.get("dropout", X)
        assert lo.shape[1] + 1 == int(ensembling), (lo.shape, ensembling)
        return np.stack((np.column_stack([lo, lo_d]), np.column_stack([up, up_d])), axis=0)


# ---- CREDO envelopes from a bank, vectorized (same arithmetic as CredalCPRegressor) ------------
def rowwise_quantile_sorted(s, q):
    """np.quantile(row, q[row]) with linear interpolation, for rows of an already sorted array."""
    B = s.shape[1]
    h = (B - 1) * np.broadcast_to(np.asarray(q, dtype=float), (s.shape[0],))
    lo = np.floor(h).astype(int)
    hi = np.minimum(lo + 1, B - 1)
    frac = h - lo
    r = np.arange(s.shape[0])
    return s[r, lo] + frac * (s[r, hi] - s[r, lo])


def credo_interval(sorted_cal, sorted_test, g_cal, g_test, y_cal):
    """Envelope at trimming levels g (per point), signed score, exact threshold, test interval."""
    lc = rowwise_quantile_sorted(sorted_cal[0], g_cal / 2)
    uc = rowwise_quantile_sorted(sorted_cal[1], 1 - g_cal / 2)
    tau = conformal_threshold(np.maximum(lc - y_cal, y_cal - uc), ALPHA)
    lt = rowwise_quantile_sorted(sorted_test[0], g_test / 2)
    ut = rowwise_quantile_sorted(sorted_test[1], 1 - g_test / 2)
    return lt - tau, ut + tau, tau


def knn_last_distance(gamma_model, X):
    """Distance to the k-th nearest training point, as CredalCPRegressor.compute_gamma uses."""
    return gamma_model.gamma_model.kneighbors(gamma_model.scaler_x.transform(X))[0][:, -1]


def gamma_from_distance(gamma_model, dist, gmin, gmax, tau, eps=1e-5):
    """CredalCPRegressor.compute_gamma from precomputed k-NN distances (same arithmetic)."""
    q_lo, q_hi = np.log1p(gamma_model.q_lo_gamma), np.log1p(gamma_model.q_hi_gamma)
    scarce = (np.log1p(dist) - q_lo) / (q_hi - q_lo + eps)
    gmin = max(gmin, 0.01)
    return gmax - (gmax - gmin) * gamma_model.sigma(scarce / tau)


# ---- P11 tuning stage ---------------------------------------------------------------------------
def tuning_stage(Xtr, ytr, seed, i, bs):
    """Evaluate every gamma configuration on D_tune with a QNN fit on D_fit (D_tr only)."""
    t0 = time.time()
    Xfit, Xtune, yfit, ytune = train_test_split(Xtr, ytr, test_size=TUNE_FRACTION, random_state=seed)
    torch.manual_seed(10_000 + i)
    torch.cuda.manual_seed(10_000 + i)
    net = CredoQNN(input_size=Xfit.shape[1], alpha=ALPHA, dropout=CREDO_DROPOUT, hidden_layers=HIDDEN,
                   use_gpu=True, undo_crossing=True)
    net.fit(Xfit, yfit, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
            lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
            fit_random_state=i, dropout_during_fit=False)
    lo, up = net.predict(Xtune, n_mc=B_DROPOUT)
    srt = (np.sort(lo, axis=1), np.sort(up, axis=1))
    gm = CredalCPRegressor(nc_type="Quantile", base_model=net, alpha=ALPHA, adaptive_gamma=True,
                           gamma=GAMMA, is_fitted=True)
    gm.fit_gamma(Xfit, heuristic="log", k=None)
    dist = knn_last_distance(gm, Xtune)
    rng = np.random.default_rng(seed % (2**32 - 1))
    perm = rng.permutation(len(ytune))
    halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]

    configs = [("fixed", g, None, None) for g in GAMMA_GRID] + \
              [("adaptive", gmin, gmax, tau) for gmin, gmax, tau in ADAPTIVE_GRID]
    rows = []
    for kind, a, b, c in configs:
        if kind == "fixed":
            g_all = np.full(len(ytune), a)
        else:
            g_all = gamma_from_distance(gm, dist, a, b, c)
        mis, cov, sparse_cov = [], [], []
        for cal, ev in [(halves[0], halves[1]), (halves[1], halves[0])]:
            lo_ev, up_ev, _ = credo_interval((srt[0][cal], srt[1][cal]), (srt[0][ev], srt[1][ev]),
                                             g_all[cal], g_all[ev], ytune[cal])
            y_ev = ytune[ev]
            inside = (lo_ev <= y_ev) & (y_ev <= up_ev)
            score = (up_ev - lo_ev) + 2 / ALPHA * ((lo_ev - y_ev) * (y_ev < lo_ev)
                                                   + (y_ev - up_ev) * (y_ev > up_ev))
            sparse = dist[ev] >= np.quantile(dist[ev], 0.75)
            mis.append(score.mean())
            cov.append(inside.mean())
            sparse_cov.append(inside[sparse].mean())
        rows.append({"kind": kind, "gamma_or_gmin": a, "gmax": b, "tau": c,
                     "mis": float(np.mean(mis)), "cov": float(np.mean(cov)),
                     "sparse_q4_cov": float(np.mean(sparse_cov))})
    sel = {}
    for kind in ["fixed", "adaptive"]:
        idx = [j for j, r in enumerate(rows) if r["kind"] == kind]
        feas = [j for j in idx if rows[j]["sparse_q4_cov"] >= 1 - ALPHA]
        if feas:
            sel[kind] = min(feas, key=lambda j: rows[j]["mis"])
        else:
            sel[kind] = max(idx, key=lambda j: rows[j]["sparse_q4_cov"])
    return rows, sel, time.time() - t0


# ---- one split ----------------------------------------------------------------------------------
def run_split(dataset, i, mode):
    T = {}
    data = pd.read_csv(os.path.join(REPO, "data", f"{dataset}.csv"))
    seed = int(generate_seeds(SEED_INITIAL, N_REP_SEEDS)[i])
    X = data.drop(columns=["target"])
    y = data["target"]
    X_trc, X_test, y_trc, y_test = train_test_split(X, y, test_size=PROP_TEST, random_state=seed)
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_trc, y_trc, test_size=1 - PROP_TRAIN, random_state=seed)
    bs, mdn_bs = batch_sizes(dataset, data.shape[0])
    Xtr, ytr = X_train.to_numpy(), y_train.to_numpy()
    Xca, yca = X_calib.to_numpy(), y_calib.to_numpy()
    Xte, yte = X_test.to_numpy(), y_test.to_numpy()

    if mode == "production":
        torch.manual_seed(i)
        torch.cuda.manual_seed(i)

    # 1. shared network (as fit_credo_qnn_backbone), after the UACQR object as in fit_methods
    uq = uacqr(competitor_qnn_params(bs, B=B_EPOCH), q_lower=ALPHA / 2 * 100,
               q_upper=(1 - ALPHA / 2) * 100, model_type="neural_net", B=B_EPOCH, random_state=i,
               uacqrs_agg="std", bootstrapping_for_uacqrp=False)
    t = time.time()
    net = CredoQNN(input_size=Xtr.shape[1], alpha=ALPHA, dropout=CREDO_DROPOUT, hidden_layers=HIDDEN,
                   use_gpu=True, undo_crossing=True)
    net.fit(Xtr, ytr, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
            lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
            fit_random_state=i, dropout_during_fit=False, epoch_model_tracking=True,
            min_saved_models=B_EPOCH + 1, max_saved_models=1000)
    T["net_fit"] = time.time() - t
    T["net_epochs_saved"] = len(net.saved_models)

    # 2. UACQR (CQR, CQR-r, UACQR-S/P) on the epoch states -- as the pipeline
    ep = EpochAdapter(net)
    uq.nn_model, uq.cqr_base_model, uq.models_B = ep, ep, []
    uq.modeled_quantiles = [ALPHA / 2, 1 - ALPHA / 2]
    t = time.time()
    uq.calibrate(X_calib, y_calib)
    T["uacqr_epoch_calibrate"] = time.time() - t
    t = time.time()
    pred_ep = uq.predict_uacqr(X_test)
    T["uacqr_epoch_predict"] = time.time() - t

    # 3. EPIC on the same network
    t = time.time()
    epic = EPIC_split(QuantileScore, uq, alpha=ALPHA, is_fitted=True, base_model_type="Quantile")
    epic.fit(Xtr, ytr)
    epic.calib(Xca, yca, num_components=MDN_PARAMS["num_components"],
               dropout_rate=MDN_PARAMS["dropout_rate"], hidden_layers=MDN_PARAMS["hidden_layers"],
               patience=MDN_PARAMS["patience"], epochs=MDN_PARAMS["epochs"],
               normalize_y=MDN_PARAMS["normalize_y"], scale=MDN_PARAMS["scale"], batch_size=mdn_bs,
               verbose=MDN_PARAMS["verbose"], type=MDN_PARAMS["type"], ensemble=False)
    T["epic_calibrate"] = time.time() - t
    t = time.time()
    pred_epic = epic.predict(Xte)
    T["epic_predict"] = time.time() - t
    del epic

    # 4. banks (dropout draws in the pipeline's order: calibration, then test)
    banks = Banks()
    t = time.time()
    lo_c, up_c = net.predict(Xca, n_mc=B_DROPOUT)
    T["dropout_bank_calib"] = time.time() - t
    t = time.time()
    lo_t, up_t = net.predict(Xte, n_mc=B_DROPOUT)
    T["dropout_bank_test"] = time.time() - t
    banks.put("dropout", Xca, (lo_c, up_c))
    banks.put("dropout", Xte, (lo_t, up_t))
    for Xs in (Xca, Xte):
        banks.put("det", Xs, ep.predict(Xs))
        e = ep.predict(Xs, ensembling=B_EPOCH + 1)
        banks.put("epoch", Xs, (e[0][:, :B_EPOCH], e[1][:, :B_EPOCH]))  # the states UACQR uses

    out = {"y_test": yte, "y_calib": yca}

    # 5. CREDO (default configurations) on the dropout bank and on the epoch bank
    for gen in ["dropout", "epoch"]:
        for kind in ["fixed", "adaptive"]:
            cp = CredalCPRegressor(
                nc_type="Quantile",
                base_model=DropoutBankCredo(banks) if gen == "dropout" else EpochBankCredo(banks),
                alpha=ALPHA, adaptive_gamma=(kind == "adaptive"), gamma=GAMMA, is_fitted=True)
            cp.fit(Xtr, ytr, nn_type="MC_Dropout" if gen == "dropout" else "Ensemble",
                   base_model_type="QNN", heuristic_gamma="log", k=None)
            t = time.time()
            if kind == "adaptive":
                cp.calibrate(Xca, yca, N_samples_MC=B_DROPOUT, gamma_max=GAMMA_MAX,
                             gamma_min=GAMMA_MIN, tau=TAU_GAMMA)
            else:
                cp.calibrate(Xca, yca, N_samples_MC=B_DROPOUT)
            pred, alea, epis = cp.predict(Xte, disentangle=True)
            T[f"credo_{kind}_{gen}_calib_predict_from_bank"] = time.time() - t
            name = f"credo_{kind}_{gen}"
            out[f"{name}_lower"], out[f"{name}_upper"] = pred[:, 0], pred[:, 1]
            out[f"{name}_tau"] = np.float64(cp.cutoff)
            out[f"{name}_ell"], out[f"{name}_u"] = pred[:, 0] + cp.cutoff, pred[:, 1] - cp.cutoff
            out[f"{name}_UA"], out[f"{name}_UE"] = np.asarray(alea), np.asarray(epis)
            out[f"{name}_gamma"] = np.asarray(cp.gamma_quantiles, dtype=float)
            if kind == "adaptive" and gen == "dropout":
                gamma_model = cp
                out["credo_knn_dist_test"] = knn_last_distance(cp, Xte)
                out["credo_knn_k"] = np.int64(cp.gamma_model.n_neighbors)
                out["credo_gamma_calib"] = cp.compute_gamma(Xca, gamma_max=GAMMA_MAX, tau=TAU_GAMMA,
                                                            gamma_min=GAMMA_MIN)

    # 6. UACQR-S/P on the dropout bank (exactly the draws CREDO uses)
    uq_d = uacqr(competitor_qnn_params(bs, B=B_DROPOUT), q_lower=ALPHA / 2 * 100,
                 q_upper=(1 - ALPHA / 2) * 100, model_type="neural_net", B=B_DROPOUT,
                 random_state=i, uacqrs_agg="std", bootstrapping_for_uacqrp=False)
    ad = DropoutBankUACQR(banks)
    uq_d.nn_model, uq_d.cqr_base_model, uq_d.models_B = ad, ad, []
    uq_d.modeled_quantiles = [ALPHA / 2, 1 - ALPHA / 2]
    t = time.time()
    uq_d.calibrate(X_calib, y_calib)
    T["uacqr_dropout_calibrate"] = time.time() - t
    t = time.time()
    pred_dr = uq_d.predict_uacqr(X_test)
    T["uacqr_dropout_predict"] = time.time() - t
    for m in ["CQR", "CQR-r"]:  # the deterministic base is the same network: identical intervals
        assert np.allclose(np.asarray(pred_dr[m]["lower"]), np.asarray(pred_ep[m]["lower"]))

    for key, src, m in [("cqr", pred_ep, "CQR"), ("cqrr", pred_ep, "CQR-r"),
                        ("uacqrs_epoch", pred_ep, "UACQR-S"), ("uacqrp_epoch", pred_ep, "UACQR-P"),
                        ("uacqrs_dropout", pred_dr, "UACQR-S"), ("uacqrp_dropout", pred_dr, "UACQR-P")]:
        out[f"{key}_lower"] = np.asarray(src[m]["lower"], dtype=float)
        out[f"{key}_upper"] = np.asarray(src[m]["upper"], dtype=float)
    out["epic_lower"], out["epic_upper"] = pred_epic[:, 0], pred_epic[:, 1]

    # 7. CREDO on the dropout bank for every gamma configuration (P11, ablations on 15 datasets)
    t = time.time()
    dist_c, dist_t = knn_last_distance(gamma_model, Xca), knn_last_distance(gamma_model, Xte)
    assert np.allclose(gamma_from_distance(gamma_model, dist_t, GAMMA_MIN, GAMMA_MAX, TAU_GAMMA),
                       out["credo_adaptive_dropout_gamma"])
    sc = (np.sort(lo_c, axis=1), np.sort(up_c, axis=1))
    st = (np.sort(lo_t, axis=1), np.sort(up_t, axis=1))
    grid_lower, grid_upper, grid_tau, grid_names = [], [], [], []
    for g in GAMMA_GRID:
        lo_g, up_g, tau = credo_interval(sc, st, np.full(len(yca), g), np.full(len(yte), g), yca)
        grid_lower.append(lo_g); grid_upper.append(up_g); grid_tau.append(tau)
        grid_names.append(f"fixed_{g}")
    for gmin, gmax, tau_g in ADAPTIVE_GRID:
        gc = gamma_from_distance(gamma_model, dist_c, gmin, gmax, tau_g)
        gt = gamma_from_distance(gamma_model, dist_t, gmin, gmax, tau_g)
        lo_g, up_g, tau = credo_interval(sc, st, gc, gt, yca)
        grid_lower.append(lo_g); grid_upper.append(up_g); grid_tau.append(tau)
        grid_names.append(f"adaptive_{gmin}_{gmax}_{tau_g}")
    T["credo_grid_from_bank"] = time.time() - t
    j_fix, j_ad = grid_names.index(f"fixed_{GAMMA}"), grid_names.index(
        f"adaptive_{GAMMA_MIN}_{GAMMA_MAX}_{TAU_GAMMA}")
    # internal check: the vectorized grid reproduces CredalCPRegressor at the defaults
    assert np.allclose(grid_lower[j_fix], out["credo_fixed_dropout_lower"])
    assert np.allclose(grid_upper[j_ad], out["credo_adaptive_dropout_upper"])
    out["grid_names"] = np.array(grid_names)
    out["grid_lower"] = np.asarray(grid_lower, dtype=np.float32)
    out["grid_upper"] = np.asarray(grid_upper, dtype=np.float32)
    out["grid_tau"] = np.asarray(grid_tau)

    # 8. scarcity scores and outlier/inlier indices, as fit_methods computes them
    t = time.time()
    out["scarcity_knn"] = scarcity_scores_knn(Xtr, Xte, k=None, heuristic="log")
    out["scarcity_iforest"] = scarcity_scores_isolation_forest(
        Xtr, Xte, n_estimators=200, max_samples="auto", max_features=1.0, bootstrap=False,
        random_state=i)
    T["scarcity_scores"] = time.time() - t
    iforest_max_samples = 2048 if dataset == "WEC" else "auto"
    for det in ["lof", "isolation_forest"]:
        t = time.time()
        o_idx, in_idx = select_outlier_inlier_indices(
            Xte, yte, outlier_detector=det, outlier_embedding=resolve_outlier_embedding(dataset, det),
            contamination=0.05, inlier_size=0.2, n_neighbors=15, n_components=2,
            tsne_random_state=120, iforest_n_estimators=200, iforest_max_samples=iforest_max_samples,
            iforest_max_features=1.0, iforest_bootstrap=False, random_state=i)
        out[f"outlier_idx_{det}"] = np.asarray(o_idx)
        out[f"inlier_idx_{det}"] = np.asarray(in_idx)
        T[f"outliers_{det}"] = time.time() - t

    # 9. P11 tuning stage (production only)
    if mode == "production":
        rows, sel, T["tuning_stage"] = tuning_stage(Xtr, ytr, seed, i, bs)
        out["tuning_table"] = np.array(json.dumps(rows))
        name_of = {j: (f"fixed_{r['gamma_or_gmin']}" if r["kind"] == "fixed" else
                       f"adaptive_{r['gamma_or_gmin']}_{r['gmax']}_{r['tau']}")
                   for j, r in enumerate(rows)}
        out["tuned_fixed_config"] = np.array(name_of[sel["fixed"]])
        out["tuned_adaptive_config"] = np.array(name_of[sel["adaptive"]])

    # 10. full dropout banks for P12 (sensitivity datasets, first splits only)
    if mode == "production" and dataset in SENS_DATASETS and i < N_SPLITS_KEEP_BANK:
        np.savez_compressed(
            os.path.join(OUT_ROOT, dataset, f"bank_{i}.npz"),
            lo_c=lo_c.astype(np.float32), up_c=up_c.astype(np.float32),
            lo_t=lo_t.astype(np.float32), up_t=up_t.astype(np.float32),
            gamma_calib=out["credo_gamma_calib"], gamma_test=out["credo_adaptive_dropout_gamma"])

    out["meta"] = np.array(json.dumps({
        "dataset": dataset, "split": i, "seed": seed, "mode": mode, "n_train": len(ytr),
        "n_calib": len(yca), "n_test": len(yte), "batch_size": bs, "B_dropout": B_DROPOUT,
        "B_epoch": B_EPOCH, "seconds": T, "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-dataset", required=True)
    ap.add_argument("-splits", type=int, nargs="+", default=list(range(N_REP_SEEDS)))
    ap.add_argument("-mode", choices=["production", "validate"], default="production")
    ap.add_argument("-overwrite", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT_ROOT, args.dataset), exist_ok=True)
    if args.mode == "validate":
        assert args.splits == [0], "validate mode reproduces split 0 of a fresh process"
        torch.manual_seed(SEED_INITIAL)
        torch.cuda.manual_seed(SEED_INITIAL)
    torch.backends.cudnn.benchmark = False
    for i in args.splits:
        suffix = "" if args.mode == "production" else "_validate"
        path = os.path.join(OUT_ROOT, args.dataset, f"split_{i}{suffix}.npz")
        if os.path.exists(path) and not args.overwrite:
            print(f"{path} exists; skipping")
            continue
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            out = run_split(args.dataset, i, args.mode)
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        print(f"{args.dataset} split {i} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
