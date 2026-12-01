"""P10: why CREDO's intervals are wider on large datasets.

Analyses (-analysis):
  training_size -- summary of the training-size diagnostic (results/tmlr_review/S2/p10_training_size/:
                   nested 10/25/50/100% subsamples of D_tr, calibration and test sets fixed). Per
                   dataset x method x fraction: means over splits (2 SE) of width, coverage, tau,
                   envelope width, U_A, U_E and epistemic share; the width ratio to CQR on the same
                   fit; and U_E relative to the 10% fit of the same split.
  width_vs_n    -- per dataset, from the S2 split files: width ratios of every CREDO variant to CQR
                   and to UACQR-P (same generator, and the main-comparison pair), mean U_E (also as a
                   fraction of CQR's width), epistemic share, and tau relative to the envelope width;
                   plus UACQR-P(dropout)/UACQR-P(epoch). Writes a figure of these against n_train.

The epistemic share is mean(U_E) / mean(u - l), the definition used in the diagnostic script.
Widths follow the pipeline (s2_metrics.pipeline_metrics): UACQR widths use the test points where
both UACQR intervals of the same generator are finite.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p10_analysis.py -analysis training_size -out paper_results/tmlr_review/P10
  python comparisons/tmlr_review/p10_analysis.py -analysis width_vs_n -datasets <15> -out paper_results/tmlr_review/P10 \
      -fig out/figures/tmlr_review/P10
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s2_metrics import load, pipeline_metrics  # noqa: E402
from s2_analysis import S2, split_files  # noqa: E402

CREDO_KEYS = [f"credo_{kind}_{gen}" for gen in ["dropout", "epoch"] for kind in ["fixed", "adaptive"]]
SUMMARY_COLS = ["n_train", "width", "cover", "tau", "envelope_width", "UA", "UE", "epistemic_share",
                "width_ratio_cqr", "UE_rel_10pct"]


def mean_2se(g, cols):
    m = g[cols].mean()
    se = g[cols].std(ddof=1) / np.sqrt(g[cols].notna().sum())
    return pd.concat([m, (2 * se).add_suffix("_2se")])


def training_size():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(S2, "p10_training_size", "*.csv")))],
                   ignore_index=True)
    cqr = df[df["method"] == "cqr"].set_index(["dataset", "split", "fraction"])["width"]
    df["width_ratio_cqr"] = df["width"].to_numpy() / cqr.loc[
        list(zip(df["dataset"], df["split"], df["fraction"]))].to_numpy()
    base = df[df["fraction"] == df["fraction"].min()].set_index(["dataset", "split", "method"])["UE"]
    df["UE_rel_10pct"] = df["UE"].to_numpy() / base.loc[
        list(zip(df["dataset"], df["split"], df["method"]))].to_numpy()
    out = df.groupby(["dataset", "method", "fraction"]).apply(lambda g: mean_2se(g, SUMMARY_COLS))
    out.insert(0, "n_splits", df.groupby(["dataset", "method", "fraction"]).size())
    return df, out.reset_index()


def width_vs_n(datasets):
    rows = []
    for ds in datasets:
        for path in split_files(ds):
            d = load(path)
            meta = json.loads(str(d["meta"]))
            r = {"dataset": ds, "split": meta["split"], "n_train": meta["n_train"]}
            for gen in ["dropout", "epoch"]:
                keys = ["cqr", f"uacqrp_{gen}"] + [f"credo_{k}_{gen}" for k in ["fixed", "adaptive"]]
                w = pipeline_metrics(d, keys, uacqr_pair=(f"uacqrs_{gen}", f"uacqrp_{gen}"))["length"]
                r["width_cqr"] = w[0]
                r[f"width_uacqrp_{gen}"] = w[1]
                for k, wk in zip(keys[2:], w[2:]):
                    r[f"width_{k}"] = wk
            for k in CREDO_KEYS:
                gen = k.rsplit("_", 1)[1]
                env = np.mean(d[f"{k}_u"] - d[f"{k}_ell"])
                ue = np.mean(d[f"{k}_UE"])
                r[f"ratio_cqr_{k}"] = r[f"width_{k}"] / r["width_cqr"]
                r[f"ratio_uacqrp_same_gen_{k}"] = r[f"width_{k}"] / r[f"width_uacqrp_{gen}"]
                r[f"UE_{k}"] = ue
                r[f"UE_over_cqr_width_{k}"] = ue / r["width_cqr"]
                r[f"epistemic_share_{k}"] = ue / env
                r[f"tau_over_envelope_{k}"] = float(d[f"{k}_tau"]) / env
            for kind in ["fixed", "adaptive"]:  # the main comparison: CREDO on dropout vs UACQR-P on epochs
                r[f"ratio_uacqrp_main_credo_{kind}_dropout"] = (r[f"width_credo_{kind}_dropout"]
                                                                / r["width_uacqrp_epoch"])
            r["ratio_uacqrp_dropout_over_epoch"] = r["width_uacqrp_dropout"] / r["width_uacqrp_epoch"]
            rows.append(r)
    per = pd.DataFrame(rows)
    cols = [c for c in per.columns if c not in ("dataset", "split")]
    summ = per.groupby("dataset", sort=False).apply(lambda g: mean_2se(g, cols))
    summ.insert(0, "n_splits", per.groupby("dataset", sort=False).size())
    return per, summ.reset_index().sort_values("n_train")


SERIES = [  # key, label, color (the submitted figures' CREDO colors), marker, filled
    ("credo_fixed_dropout", "CREDO (fixed), dropout", "#0072B2", "o", True),
    ("credo_adaptive_dropout", "CREDO (adaptive), dropout", "#009E73", "o", True),
    ("credo_fixed_epoch", "CREDO (fixed), epoch ensemble", "#0072B2", "s", False),
    ("credo_adaptive_epoch", "CREDO (adaptive), epoch ensemble", "#009E73", "s", False),
]
PANELS = [("ratio_cqr", "Width / CQR width", 1.0),
          ("UE_over_cqr_width", r"Mean $\hat U_E$ / CQR width", None),
          ("epistemic_share", "Epistemic share", None),
          ("tau_over_envelope", r"$\hat\tau$ / envelope width", 0.0)]


def plot_width_vs_n(summ, out_dir):
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
                         "legend.fontsize": 12})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(5.0 * len(PANELS), 4.4))
    n = summ["n_train"].to_numpy()
    for ax, (prefix, title, ref) in zip(axes, PANELS):
        for j, (key, label, color, marker, filled) in enumerate(SERIES):
            y, e = summ[f"{prefix}_{key}"].to_numpy(), summ[f"{prefix}_{key}_2se"].to_numpy()
            x = n * (1.04 if j % 2 else 0.96)  # small offset so that error bars do not overlap
            ax.errorbar(x, y, yerr=e, fmt=marker, ms=7, color=color, mfc=color if filled else "white",
                        mew=1.6, elinewidth=1.0, capsize=0, label=label)
        if ref is not None:
            ax.axhline(ref, color="#555555", lw=0.8, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel(r"$n_{\mathrm{train}}$")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=4)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "p10_width_vs_n.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-analysis", choices=["training_size", "width_vs_n"], required=True)
    ap.add_argument("-datasets", nargs="+", default=None)
    ap.add_argument("-out", default=None)
    ap.add_argument("-fig", default=None, help="output directory for the width_vs_n figure")
    a = ap.parse_args()
    if a.analysis == "training_size":
        per, summ = training_size()
        name = "training_size"
    else:
        per, summ = width_vs_n(a.datasets)
        name = "width_vs_n"
        if a.fig:
            print("figure:", plot_width_vs_n(summ, a.fig))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        per.to_csv(os.path.join(a.out, f"{name}_per_split.csv"), index=False)
        summ.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        show = [c for c in summ.columns if not c.endswith("_2se")]
        print(summ[show].round(3).to_string(index=False))
