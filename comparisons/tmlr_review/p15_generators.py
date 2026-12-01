"""P15, block C, stage 1: endpoint-generator diagnostics on protein and WEC.

Same design as the P10 diagnostic
(p10_training_size.py, Appendix C.7): the calibration and test sets of a split stay fixed and
the shared QNN is trained on nested subsamples of D_tr (10/25/50/100%). For each fit:

(a) C13, oracle check of the inference-time dropout rate. The network is trained without dropout,
    as in the paper (same seed as P10, so the network should match P10's), and dropout banks
    are drawn at each rate in RATES (B = 1000, calibration first, then test, as in S2). On every
    bank: CREDO fixed and adaptive, UACQR-S/P (the matched comparison of Table 1). On the epoch
    bank: CREDO fixed and adaptive, CQR, CQR-r, UACQR-S/P. The rates are compared on the test
    set, so this is a diagnostic of whether any rate removes the growth of the width cost with
    n; it is not a selection rule.
(b) C14, classical MC dropout. A second network is trained WITH dropout at TRAIN_RATE and its
    dropout bank is drawn at the same rate (B = 1000). CQR and CQR-r (eval-mode prediction),
    CREDO fixed and adaptive, UACQR-S/P on that bank.

Test-set metrics per method: mean width, coverage and interval score, overall and in the
least-supported quarter (Q4: test points whose scarcity score exceeds its 75% quantile) under
the Isolation Forest and kNN scores of S2, both fitted on the training subsample actually used.
Rows go to results/tmlr_review/P15/<dataset>_split<i>.csv; per-point intervals (float32) and
the scarcity scores to <dataset>_split<i>.npz.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p15_generators.py -dataset protein -splits 0 1 2 3 4
  python comparisons/tmlr_review/p15_generators.py -dataset concrete -splits 0 -fractions 1.0 -check
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import consolidated_run as cr  # noqa: E402
from uacqr import uacqr  # noqa: E402  (consolidated_run puts comparisons/ on the path)
from credo.credal_cp import CredalCPRegressor  # noqa: E402
from credo.utils import (interval_score_loss, scarcity_scores_isolation_forest,  # noqa: E402
                         scarcity_scores_knn)

FRACTIONS = [0.1, 0.25, 0.5, 1.0]
RATES = [0.1, 0.05, 0.025, 0.01]  # 0.1 first, so that its bank uses the RNG state P10 used
TRAIN_RATE = 0.1
OUT = os.path.join(cr.REPO, "results", "tmlr_review", "P15")


def set_dropout_rate(net, p):
    for m in net.model.modules():
        if isinstance(m, nn.Dropout):
            m.p = p


def fit_net(Xtr, ytr, bs, seed, dropout_during_fit, epoch_tracking):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    net = cr.CredoQNN(input_size=Xtr.shape[1], alpha=cr.ALPHA, dropout=cr.CREDO_DROPOUT,
                      hidden_layers=cr.HIDDEN, use_gpu=True, undo_crossing=True)
    kw = dict(min_saved_models=cr.B_EPOCH + 1, max_saved_models=1000) if epoch_tracking else {}
    net.fit(Xtr, ytr, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
            lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
            fit_random_state=seed, dropout_during_fit=dropout_during_fit,
            epoch_model_tracking=epoch_tracking, **kw)
    return net


def credo(banks, gen, kind, Xtr, ytr, Xca, yca, Xte):
    """CREDO at the paper's defaults on a bank, as consolidated_run step 5."""
    cp = CredalCPRegressor(
        nc_type="Quantile",
        base_model=cr.DropoutBankCredo(banks) if gen == "dropout" else cr.EpochBankCredo(banks),
        alpha=cr.ALPHA, adaptive_gamma=(kind == "adaptive"), gamma=cr.GAMMA, is_fitted=True)
    cp.fit(Xtr, ytr, nn_type="MC_Dropout" if gen == "dropout" else "Ensemble",
           base_model_type="QNN", heuristic_gamma="log", k=None)
    if kind == "adaptive":
        cp.calibrate(Xca, yca, N_samples_MC=cr.B_DROPOUT, gamma_max=cr.GAMMA_MAX,
                     gamma_min=cr.GAMMA_MIN, tau=cr.TAU_GAMMA)
    else:
        cp.calibrate(Xca, yca, N_samples_MC=cr.B_DROPOUT)
    pred, ua, ue = cp.predict(Xte, disentangle=True)
    return pred[:, 0], pred[:, 1], {"tau": float(cp.cutoff), "UA": float(np.mean(ua)),
                                    "UE": float(np.mean(ue))}


def uacqr_on(model, B, bs, i, Xca, yca, Xte):
    """UACQR (CQR, CQR-r, UACQR-S/P) on a fitted adapter, as consolidated_run steps 2 and 6."""
    uq = uacqr(cr.competitor_qnn_params(bs, B=B), q_lower=cr.ALPHA / 2 * 100,
               q_upper=(1 - cr.ALPHA / 2) * 100, model_type="neural_net", B=B, random_state=i,
               uacqrs_agg="std", bootstrapping_for_uacqrp=False)
    uq.nn_model, uq.cqr_base_model, uq.models_B = model, model, []
    uq.modeled_quantiles = [cr.ALPHA / 2, 1 - cr.ALPHA / 2]
    uq.calibrate(Xca, yca)
    pred = uq.predict_uacqr(Xte)
    return {m: (np.asarray(pred[m]["lower"], dtype=float), np.asarray(pred[m]["upper"], dtype=float))
            for m in ["CQR", "CQR-r", "UACQR-S", "UACQR-P"]}


def metrics(lo, up, y, q4):
    """UACQR intervals can be infinite: as the pipeline does for UACQR, the metrics use the
    finite intervals only, and the share of infinite ones is recorded."""
    fin = np.isfinite(lo) & np.isfinite(up)
    score = interval_score_loss(up, lo, y, cr.ALPHA)
    cov = (lo <= y) & (y <= up)
    out = {"width": float(np.mean((up - lo)[fin])), "cover": float(np.mean(cov[fin])),
           "interval_score": float(np.mean(score[fin])), "share_infinite": float(1 - fin.mean())}
    for s, m in q4.items():
        m = m & fin
        out[f"q4_cover_{s}"] = float(np.mean(cov[m]))
        out[f"q4_interval_score_{s}"] = float(np.mean(score[m]))
        out[f"q4_width_{s}"] = float(np.mean((up - lo)[m]))
    return out


def run(dataset, i, fractions, rates):
    data = pd.read_csv(os.path.join(cr.REPO, "data", f"{dataset}.csv"))
    seed = int(cr.generate_seeds(cr.SEED_INITIAL, cr.N_REP_SEEDS)[i])
    X, y = data.drop(columns=["target"]).to_numpy(), data["target"].to_numpy()
    X_trc, Xte, y_trc, yte = train_test_split(X, y, test_size=cr.PROP_TEST, random_state=seed)
    Xtr_all, Xca, ytr_all, yca = train_test_split(X_trc, y_trc, test_size=1 - cr.PROP_TRAIN,
                                                  random_state=seed)
    bs, _ = cr.batch_sizes(dataset, data.shape[0])
    order = np.random.default_rng(seed).permutation(len(ytr_all))  # nested subsamples, as P10
    rows, arrays = [], {"y_test": yte}
    for frac in fractions:
        t0 = time.time()
        idx = order[: math.ceil(frac * len(ytr_all))]
        Xtr, ytr = Xtr_all[idx], ytr_all[idx]
        tag = f"f{frac}"
        s_if = scarcity_scores_isolation_forest(
            Xtr, Xte, n_estimators=200, max_samples="auto", max_features=1.0, bootstrap=False,
            random_state=i)
        s_knn = scarcity_scores_knn(Xtr, Xte, k=None, heuristic="log")
        q4 = {"iforest": s_if > np.quantile(s_if, 0.75), "knn": s_knn > np.quantile(s_knn, 0.75)}
        arrays[f"{tag}_scarcity_iforest"], arrays[f"{tag}_scarcity_knn"] = s_if, s_knn
        base = {"dataset": dataset, "split": i, "fraction": frac, "n_train": len(ytr)}

        def add(network, generator, rate, method, lo, up, extra=None):
            rows.append({**base, "network": network, "generator": generator, "rate": rate,
                         "method": method, **metrics(lo, up, yte, q4), **(extra or {})})
            key = f"{tag}_{network}_{generator}_{rate}_{method}"
            arrays[f"{key}_lower"] = lo.astype(np.float32)
            arrays[f"{key}_upper"] = up.astype(np.float32)

        # (a) network trained without dropout (the paper's), as P10 (same seed)
        t = time.time()
        net = fit_net(Xtr, ytr, bs, i, dropout_during_fit=False, epoch_tracking=True)
        t_fit_a = time.time() - t
        ep = cr.EpochAdapter(net)
        eb = cr.Banks()
        for Xs in (Xca, Xte):
            eb.put("det", Xs, ep.predict(Xs))
            e = ep.predict(Xs, ensembling=cr.B_EPOCH + 1)
            eb.put("epoch", Xs, (e[0][:, :cr.B_EPOCH], e[1][:, :cr.B_EPOCH]))
        pe = uacqr_on(ep, cr.B_EPOCH, bs, i, Xca, yca, Xte)
        for m, key in [("CQR", "cqr"), ("CQR-r", "cqrr")]:
            add("nodrop", "none", np.nan, key, *pe[m])
        for m, key in [("UACQR-S", "uacqrs"), ("UACQR-P", "uacqrp")]:
            add("nodrop", "epoch", np.nan, key, *pe[m])
        for kind in ["fixed", "adaptive"]:
            lo, up, ex = credo(eb, "epoch", kind, Xtr, ytr, Xca, yca, Xte)
            add("nodrop", "epoch", np.nan, f"credo_{kind}", lo, up, ex)
        for p in rates:
            set_dropout_rate(net, p)
            b = cr.Banks()
            b.put("dropout", Xca, net.predict(Xca, n_mc=cr.B_DROPOUT))
            b.put("dropout", Xte, net.predict(Xte, n_mc=cr.B_DROPOUT))
            for Xs in (Xca, Xte):
                b.put("det", Xs, eb.get("det", Xs))
            for kind in ["fixed", "adaptive"]:
                lo, up, ex = credo(b, "dropout", kind, Xtr, ytr, Xca, yca, Xte)
                add("nodrop", "dropout", p, f"credo_{kind}", lo, up, ex)
            pd_ = uacqr_on(cr.DropoutBankUACQR(b), cr.B_DROPOUT, bs, i, Xca, yca, Xte)
            assert np.allclose(pd_["CQR"][0], pe["CQR"][0])  # same deterministic base
            for m, key in [("UACQR-S", "uacqrs"), ("UACQR-P", "uacqrp")]:
                add("nodrop", "dropout", p, key, *pd_[m])
            del b, pd_
        set_dropout_rate(net, cr.CREDO_DROPOUT)
        del net, ep, eb

        # (b) network trained with dropout (classical MC dropout), inference at the same rate
        t = time.time()
        net = fit_net(Xtr, ytr, bs, 1000 + i, dropout_during_fit=True, epoch_tracking=False)
        t_fit_b = time.time() - t
        set_dropout_rate(net, TRAIN_RATE)
        b = cr.Banks()
        b.put("dropout", Xca, net.predict(Xca, n_mc=cr.B_DROPOUT))
        b.put("dropout", Xte, net.predict(Xte, n_mc=cr.B_DROPOUT))
        for Xs in (Xca, Xte):
            lo1, up1 = net.predict(Xs, n_mc=1, use_mcdropout=False)
            b.put("det", Xs, (lo1[:, 0], up1[:, 0]))
        pd_ = uacqr_on(cr.DropoutBankUACQR(b), cr.B_DROPOUT, bs, i, Xca, yca, Xte)
        for m, key in [("CQR", "cqr"), ("CQR-r", "cqrr")]:
            add("mcdrop", "none", np.nan, key, *pd_[m])
        for m, key in [("UACQR-S", "uacqrs"), ("UACQR-P", "uacqrp")]:
            add("mcdrop", "dropout", TRAIN_RATE, key, *pd_[m])
        for kind in ["fixed", "adaptive"]:
            lo, up, ex = credo(b, "dropout", kind, Xtr, ytr, Xca, yca, Xte)
            add("mcdrop", "dropout", TRAIN_RATE, f"credo_{kind}", lo, up, ex)
        del net, b, pd_
        for r in rows:
            if r["fraction"] == frac:
                r.update({"seconds_fit_nodrop": t_fit_a, "seconds_fit_mcdrop": t_fit_b})
        print(f"{dataset} split {i} fraction {frac}: {time.time() - t0:.0f} s "
              f"(fits {t_fit_a:.0f} + {t_fit_b:.0f} s)", flush=True)
    return rows, arrays


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-dataset", required=True)
    ap.add_argument("-splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("-fractions", type=float, nargs="+", default=FRACTIONS)
    ap.add_argument("-rates", type=float, nargs="+", default=RATES)
    ap.add_argument("-check", action="store_true", help="write to P15/check (validation runs)")
    a = ap.parse_args()
    out = os.path.join(OUT, "check") if a.check else OUT
    os.makedirs(out, exist_ok=True)
    for i in a.splits:
        path = os.path.join(out, f"{a.dataset}_split{i}.csv")
        if os.path.exists(path):
            continue
        rows, arrays = run(a.dataset, i, a.fractions, a.rates)
        np.savez_compressed(path.replace(".csv", ".npz"), **arrays)
        pd.DataFrame(rows).to_csv(path, index=False)
