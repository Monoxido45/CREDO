"""P12: computational cost and the number of endpoint samples B.

Analyses (-analysis):
  timing        -- per dataset, medians over splits of the wall-clock times recorded by the S2 run
                   (meta.seconds), grouped as training / calibration / prediction per 1,000 test
                   points. Caveat: the S2 run had five datasets in parallel on one GPU, so absolute
                   times include contention; p12_timing.py gives a clean sequential measurement.
  b_sensitivity -- CREDO fixed and adaptive with B in {50, 100, 250, 500, 1000} endpoint draws, from
                   the dropout banks stored for the five sensitivity datasets (splits 0-14): the
                   first B draws of every point (draws are i.i.d.), the same B at calibration and
                   test, the stored gamma(x). All P5-P7 metrics; means (2 SE) and paired differences
                   to B = 1000. At B = 1000 the intervals reproduce the stored ones (float32 banks).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p12_analysis.py -analysis timing -datasets <15> -out paper_results/tmlr_review/P12
  python comparisons/tmlr_review/p12_analysis.py -analysis b_sensitivity -out paper_results/tmlr_review/P12
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s2_metrics import load  # noqa: E402
from s2_analysis import S2, all_metrics, metric_rows, split_files  # noqa: E402

SENS_DATASETS = ["airfoil", "concrete", "winered", "winewhite", "meps19"]
N_BANK_SPLITS = 15
B_VALUES = [50, 100, 250, 500, 1000]
GAMMA = 0.2


# ---- timing ---------------------------------------------------------------------------------------
def timing_rows(dataset):
    rows = []
    for path in split_files(dataset):
        meta = json.loads(str(load(path)["meta"]))
        t, per_k = meta["seconds"], 1000.0 / meta["n_test"]
        base = {"dataset": dataset, "split": meta["split"], "n_train": meta["n_train"],
                "n_calib": meta["n_calib"], "n_test": meta["n_test"]}
        rows.append({**base, "component": "QNN training (shared)", "train": t["net_fit"],
                     "calibrate": np.nan, "predict_per_1000": np.nan})
        for kind in ["fixed", "adaptive"]:
            # the conformal step from the bank is timed jointly (calibration + test prediction)
            conf = t[f"credo_{kind}_dropout_calib_predict_from_bank"]
            rows.append({**base, "component": f"CREDO ({kind}), dropout B=1000",
                         "train": 0.0, "calibrate": t["dropout_bank_calib"] + conf,
                         "predict_per_1000": t["dropout_bank_test"] * per_k})
        rows.append({**base, "component": "CREDO dropout draws only (calib + test)",
                     "train": 0.0, "calibrate": t["dropout_bank_calib"],
                     "predict_per_1000": t["dropout_bank_test"] * per_k})
        rows.append({**base, "component": "CQR, CQR-r, UACQR-S/P (epoch ensemble, jointly)",
                     "train": 0.0, "calibrate": t["uacqr_epoch_calibrate"],
                     "predict_per_1000": t["uacqr_epoch_predict"] * per_k})
        rows.append({**base, "component": "EPICScore (MDN fit in calibration)", "train": 0.0,
                     "calibrate": t["epic_calibrate"], "predict_per_1000": t["epic_predict"] * per_k})
        if "tuning_stage" in t:
            rows.append({**base, "component": "CREDO tuning stage (D_fit/D_tune, all configurations)",
                         "train": t["tuning_stage"], "calibrate": np.nan, "predict_per_1000": np.nan})
        rows.append({**base, "component": "device", "train": np.nan, "calibrate": np.nan,
                     "predict_per_1000": np.nan, "device": meta.get("device", "")})
    return rows


def timing(datasets):
    per = pd.DataFrame([r for ds in datasets for r in timing_rows(ds)])
    per = per[per["component"] != "device"].drop(columns=["device"], errors="ignore")
    summ = per.groupby(["dataset", "component"], sort=False)[
        ["n_train", "n_test", "train", "calibrate", "predict_per_1000"]].median().reset_index()
    return per, summ


# ---- B sensitivity --------------------------------------------------------------------------------
def b_sensitivity_split(dataset, i):
    import consolidated_run as cr  # imported here: it loads torch and the baselines
    d = load(os.path.join(S2, dataset, f"split_{i}.npz"))
    bank = load(os.path.join(S2, dataset, f"bank_{i}.npz"))
    yca = d["y_calib"]
    d = dict(d)
    names, keys, check = [], [], {}
    for B in B_VALUES:
        sc = (np.sort(bank["lo_c"][:, :B].astype(float), axis=1), np.sort(bank["up_c"][:, :B].astype(float), axis=1))
        st = (np.sort(bank["lo_t"][:, :B].astype(float), axis=1), np.sort(bank["up_t"][:, :B].astype(float), axis=1))
        for kind in ["fixed", "adaptive"]:
            if kind == "fixed":
                gc, gt = np.full(len(yca), GAMMA), np.full(len(d["y_test"]), GAMMA)
            else:
                gc, gt = bank["gamma_calib"], bank["gamma_test"]
            lo, up, tau = cr.credo_interval(sc, st, gc, gt, yca)
            key = f"credo_{kind}_B{B}"
            d[f"{key}_lower"], d[f"{key}_upper"] = lo, up
            names.append(f"CREDO ({kind}), B={B}")
            keys.append(key)
            if B == 1000:  # the stored intervals (float64 draws) vs the float32 bank
                ref = d[f"credo_{kind}_dropout_upper"]
                check[kind] = float(np.max(np.abs(up - ref)) / np.mean(np.abs(ref)))
    df = pd.DataFrame(metric_rows(dataset, i, names, all_metrics(d, keys)))
    df["variant"] = df["method"].str.extract(r"\((\w+)\)")[0]
    df["B"] = df["method"].str.extract(r"B=(\d+)")[0].astype(int)
    return df, check


def b_sensitivity():
    parts, checks = [], []
    for ds in SENS_DATASETS:
        for i in range(N_BANK_SPLITS):
            df, check = b_sensitivity_split(ds, i)
            parts.append(df)
            checks.append({"dataset": ds, "split": i, **{f"max_rel_diff_B1000_{k}": v for k, v in check.items()}})
    per = pd.concat(parts, ignore_index=True)
    g = per.groupby(["dataset", "variant", "B", "metric"], sort=False)["value"]
    summ = pd.DataFrame({"mean": g.mean(), "two_se": 2 * g.std(ddof=1) / np.sqrt(g.count()),
                         "n_splits": g.count()}).reset_index()
    ref = per[per["B"] == 1000].set_index(["dataset", "split", "variant", "metric"])["value"]
    per["diff_to_B1000"] = per["value"].to_numpy() - ref.loc[
        list(zip(per["dataset"], per["split"], per["variant"], per["metric"]))].to_numpy()
    gd = per.groupby(["dataset", "variant", "B", "metric"], sort=False)["diff_to_B1000"]
    summ["mean_diff_to_B1000"] = gd.mean().to_numpy()
    summ["two_se_diff_to_B1000"] = (2 * gd.std(ddof=1) / np.sqrt(gd.count())).to_numpy()
    return per, summ, pd.DataFrame(checks)


# ---- clean sequential timings (p12_timing.py) ---------------------------------------------------------
TIMING_DIR = os.path.join(os.path.dirname(S2), "P12", "timing")


def timing_clean(datasets):
    """Medians over the timed splits of each stage (seconds), and the dropout-draw time against B."""
    st = pd.concat([pd.read_csv(os.path.join(TIMING_DIR, f"stages_{ds}.csv")) for ds in datasets], ignore_index=True)
    st["credo_draws"] = st["dropout_bank_calib"] + st["dropout_bank_test"]
    st["uacqr_family_epoch"] = st["uacqr_epoch_calibrate"] + st["uacqr_epoch_predict"]
    st["epic"] = st["epic_calibrate"] + st["epic_predict"]
    cols = ["n_train", "n_calib", "n_test", "net_fit", "credo_draws",
            "credo_fixed_dropout_calib_predict_from_bank", "credo_adaptive_dropout_calib_predict_from_bank",
            "uacqr_family_epoch", "epic", "tuning_stage", "total"]
    stages = st.groupby("dataset", sort=False)[cols].median().reset_index()
    stages.insert(1, "n_splits", st.groupby("dataset", sort=False).size().to_numpy())
    stages.insert(2, "device", st.groupby("dataset", sort=False)["device"].first().to_numpy())
    bs = pd.concat([pd.read_csv(os.path.join(TIMING_DIR, f"b_scaling_{ds}.csv")) for ds in datasets], ignore_index=True)
    return stages, bs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-analysis", choices=["timing", "b_sensitivity", "timing_clean"], required=True)
    ap.add_argument("-datasets", nargs="+", default=None)
    ap.add_argument("-out", default=None)
    a = ap.parse_args()
    if a.analysis == "timing":
        per, summ = timing(a.datasets)
        res = {"timing_s2_per_split": per, "timing_s2": summ}
    elif a.analysis == "timing_clean":
        summ, bs = timing_clean(a.datasets)
        res = {"timing_clean": summ, "time_vs_B": bs}
    else:
        per, summ, checks = b_sensitivity()
        res = {"b_sensitivity_per_split": per, "b_sensitivity": summ, "b_sensitivity_check": checks}
        print("max relative difference to the stored intervals at B=1000:",
              checks.drop(columns=["dataset", "split"]).max().to_dict())
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for k, v in res.items():
            v.to_csv(os.path.join(a.out, f"{k}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(summ.round(4).head(60).to_string(index=False))
