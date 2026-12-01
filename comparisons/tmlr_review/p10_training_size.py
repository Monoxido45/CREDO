"""P10 diagnostic: does the endpoint dispersion shrink as the training set grows?

For a few splits of a dataset, keep the calibration and test sets of the split fixed and train
the shared QNN (as in consolidated_run.py) on nested subsamples of D_tr (10/25/50/100%). For each
fit, record CREDO's mean width, coverage, U_A, U_E, tau and envelope width, for the dropout
generator (B = 1000) and the epoch generator (B = 100), and CQR's width.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p10_training_size.py -dataset WEC -splits 0 1 2 3 4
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
from credo.credal_cp import CredalCPRegressor, conformal_threshold  # noqa: E402

FRACTIONS = [0.1, 0.25, 0.5, 1.0]
OUT = os.path.join(cr.REPO, "results", "tmlr_review", "S2", "p10_training_size")


def run(dataset, i):
    data = pd.read_csv(os.path.join(cr.REPO, "data", f"{dataset}.csv"))
    seed = int(cr.generate_seeds(cr.SEED_INITIAL, cr.N_REP_SEEDS)[i])
    X, y = data.drop(columns=["target"]).to_numpy(), data["target"].to_numpy()
    X_trc, Xte, y_trc, yte = train_test_split(X, y, test_size=cr.PROP_TEST, random_state=seed)
    Xtr_all, Xca, ytr_all, yca = train_test_split(X_trc, y_trc, test_size=1 - cr.PROP_TRAIN,
                                                  random_state=seed)
    bs, _ = cr.batch_sizes(dataset, data.shape[0])
    order = np.random.default_rng(seed).permutation(len(ytr_all))  # nested subsamples
    rows = []
    for frac in FRACTIONS:
        t0 = time.time()
        idx = order[: math.ceil(frac * len(ytr_all))]
        Xtr, ytr = Xtr_all[idx], ytr_all[idx]
        torch.manual_seed(i)
        torch.cuda.manual_seed(i)
        net = cr.CredoQNN(input_size=Xtr.shape[1], alpha=cr.ALPHA, dropout=cr.CREDO_DROPOUT,
                          hidden_layers=cr.HIDDEN, use_gpu=True, undo_crossing=True)
        net.fit(Xtr, ytr, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000,
                lr=1e-3, batch_size=bs, patience=50, verbose=0, split_random_state=0,
                fit_random_state=i, dropout_during_fit=False, epoch_model_tracking=True,
                min_saved_models=cr.B_EPOCH + 1, max_saved_models=1000)
        banks = cr.Banks()
        ep = cr.EpochAdapter(net)
        for Xs in (Xca, Xte):
            banks.put("dropout", Xs, net.predict(Xs, n_mc=cr.B_DROPOUT))
            banks.put("det", Xs, ep.predict(Xs))
            e = ep.predict(Xs, ensembling=cr.B_EPOCH + 1)
            banks.put("epoch", Xs, (e[0][:, :cr.B_EPOCH], e[1][:, :cr.B_EPOCH]))
        # CQR on the same network
        lo_c, up_c = banks.get("det", Xca)
        lo_t, up_t = banks.get("det", Xte)
        tau = conformal_threshold(np.maximum(lo_c - yca, yca - up_c), cr.ALPHA)
        base = {"dataset": dataset, "split": i, "fraction": frac, "n_train": len(ytr)}
        rows.append({**base, "method": "cqr", "width": np.mean(up_t - lo_t + 2 * tau),
                     "cover": np.mean((lo_t - tau <= yte) & (yte <= up_t + tau)), "tau": tau})
        for gen in ["dropout", "epoch"]:
            for kind in ["fixed", "adaptive"]:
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
                env = (pred[:, 1] - cp.cutoff) - (pred[:, 0] + cp.cutoff)
                rows.append({**base, "method": f"credo_{kind}_{gen}",
                             "width": np.mean(pred[:, 1] - pred[:, 0]),
                             "cover": np.mean((pred[:, 0] <= yte) & (yte <= pred[:, 1])),
                             "tau": float(cp.cutoff), "envelope_width": np.mean(env),
                             "UA": np.mean(ua), "UE": np.mean(ue),
                             "epistemic_share": np.mean(ue) / np.mean(env)})
        print(f"{dataset} split {i} fraction {frac}: {time.time() - t0:.0f} s", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-dataset", required=True)
    ap.add_argument("-splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for i in a.splits:
        path = os.path.join(OUT, f"{a.dataset}_split{i}.csv")
        if os.path.exists(path):
            continue
        pd.DataFrame(run(a.dataset, i)).to_csv(path, index=False)
