"""P12: clean wall-clock timings, one process at a time (the S2 run had five datasets in parallel).

Modes:
  stages  -- run consolidated_run.run_split sequentially for a few production splits (default
             15-17, which store no endpoint banks) and keep the per-stage times it records
             (meta.seconds). Nothing is written under results/tmlr_review/S2.
  b_scaling -- fit the shared QNN on split 0 and time the dropout draws for B in {50, ..., 1000}
             on the test points (median of 3 repetitions), and the 100-state epoch ensemble.

Outputs go to results/tmlr_review/P12/timing/ (local). Thread settings follow run_s2.sh.

Usage (from the CREDO directory):
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python comparisons/tmlr_review/p12_timing.py -mode stages -datasets <15>
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python comparisons/tmlr_review/p12_timing.py -mode b_scaling -datasets <15>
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

OUT = os.path.join(cr.REPO, "results", "tmlr_review", "P12", "timing")
B_VALUES = [50, 100, 250, 500, 1000]


def stages(dataset, splits):
    cr.OUT_ROOT = OUT  # run_split writes banks only for splits < 15 of the sensitivity datasets
    rows = []
    for i in splits:
        assert i >= cr.N_SPLITS_KEEP_BANK, "use splits >= 15 (no bank files)"
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            out = cr.run_split(dataset, i, "production")
        meta = json.loads(str(out["meta"]))
        rows.append({"dataset": dataset, "split": i, "total": time.time() - t0, "n_train": meta["n_train"],
                     "n_calib": meta["n_calib"], "n_test": meta["n_test"], "device": meta["device"],
                     **meta["seconds"]})
    return rows


def b_scaling(dataset, i=0, reps=3):
    data = pd.read_csv(os.path.join(cr.REPO, "data", f"{dataset}.csv"))
    seed = int(cr.generate_seeds(cr.SEED_INITIAL, cr.N_REP_SEEDS)[i])
    X, y = data.drop(columns=["target"]).to_numpy(), data["target"].to_numpy()
    X_trc, Xte, y_trc, _ = train_test_split(X, y, test_size=cr.PROP_TEST, random_state=seed)
    Xtr, _, ytr, _ = train_test_split(X_trc, y_trc, test_size=1 - cr.PROP_TRAIN, random_state=seed)
    bs, _ = cr.batch_sizes(dataset, data.shape[0])
    torch.manual_seed(i)
    torch.cuda.manual_seed(i)
    net = cr.CredoQNN(input_size=Xtr.shape[1], alpha=cr.ALPHA, dropout=cr.CREDO_DROPOUT,
                      hidden_layers=cr.HIDDEN, use_gpu=True, undo_crossing=True)
    net.fit(Xtr, ytr, weight_decay=1e-6, scheduler_step=10, scheduler_gamma=0.99, epochs=2000, lr=1e-3,
            batch_size=bs, patience=50, verbose=0, split_random_state=0, fit_random_state=i,
            dropout_during_fit=False, epoch_model_tracking=True, min_saved_models=cr.B_EPOCH + 1,
            max_saved_models=1000)
    net.predict(Xte[:10], n_mc=10)  # warm-up
    rows = []
    for B in B_VALUES:
        ts = []
        for _ in range(reps):
            t = time.time()
            net.predict(Xte, n_mc=B)
            ts.append(time.time() - t)
        rows.append({"dataset": dataset, "n_test": len(Xte), "generator": "dropout", "B": B,
                     "seconds": float(np.median(ts))})
    ep = cr.EpochAdapter(net)
    ts = []
    for _ in range(reps):
        t = time.time()
        ep.predict(Xte, ensembling=cr.B_EPOCH + 1)
        ts.append(time.time() - t)
    rows.append({"dataset": dataset, "n_test": len(Xte), "generator": "epoch", "B": cr.B_EPOCH,
                 "seconds": float(np.median(ts))})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-mode", choices=["stages", "b_scaling"], required=True)
    ap.add_argument("-datasets", nargs="+", required=True)
    ap.add_argument("-splits", type=int, nargs="+", default=[15, 16, 17])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    for ds in a.datasets:
        path = os.path.join(OUT, f"{a.mode}_{ds}.csv")
        if os.path.exists(path):
            print(f"{path} exists; skipping")
            continue
        rows = stages(ds, a.splits) if a.mode == "stages" else b_scaling(ds)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{a.mode} {ds} done", flush=True)
