"""Summaries of the P15 stage-1 run (p15_generators.py) on protein and WEC.

Per dataset x training fraction x variant (network, generator, rate, method), over the splits:
- width ratio to CQR on the network trained without dropout (the paper's network), per split
  then averaged;
- coverage, overall and in the IF and kNN Q4, as mean and 2 SE, and whether the Q4 coverage
  meets the 90% target (one-sided one-sample t-test of H0: E[coverage] >= 0.9 at 5%, as the P5
  rule but without the Holm adjustment, which depends on the set of methods compared);
- interval score, overall and in the IF Q4, as a ratio to CQR's;
- tau and U_E for CREDO.
Also checks the rate-0.1 rows of the no-dropout network against the P10 run (same seeds).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p15_analysis.py -out paper_results/tmlr_review/P15
  python comparisons/tmlr_review/p15_analysis.py -selection -out paper_results/tmlr_review/P15
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN = os.path.join(REPO, "results", "tmlr_review", "P15")
P10 = os.path.join(REPO, "results", "tmlr_review", "S2", "p10_training_size")
TARGET = 0.9
KEYS = ["dataset", "fraction", "network", "generator", "rate", "method"]


def load():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(IN, "*_split*.csv")))])
    d["rate"] = d["rate"].fillna(-1)  # NaN keys break groupby
    ref = d[(d.network == "nodrop") & (d.method == "cqr")].set_index(["dataset", "split", "fraction"])
    idx = pd.MultiIndex.from_frame(d[["dataset", "split", "fraction"]])
    for c in ["width", "interval_score", "q4_interval_score_iforest", "q4_width_iforest"]:
        d[f"{c}_ratio"] = d[c].to_numpy() / ref.loc[idx, c].to_numpy()
    return d


def meets(x):
    x = np.asarray(x, dtype=float)
    if np.all(x >= TARGET) or len(x) < 2:
        return bool(np.mean(x) >= TARGET)
    return bool(stats.ttest_1samp(x, TARGET, alternative="less").pvalue >= 0.05)


def summary(d):
    rows = []
    for k, g in d.groupby(KEYS, sort=False):
        r = dict(zip(KEYS, k))
        r["n_splits"] = len(g)
        r["n_train"] = int(g.n_train.iloc[0])
        for c in ["width_ratio", "interval_score_ratio", "q4_interval_score_iforest_ratio",
                  "q4_width_iforest_ratio", "cover", "q4_cover_iforest", "q4_cover_knn", "tau", "UE",
                  "share_infinite"]:
            if c in g and g[c].notna().any():
                r[c] = g[c].mean()
                r[f"{c}_2se"] = 2 * g[c].std(ddof=1) / np.sqrt(len(g))
        r["q4_iforest_meets"] = meets(g.q4_cover_iforest)
        r["q4_knn_meets"] = meets(g.q4_cover_knn)
        rows.append(r)
    s = pd.DataFrame(rows)
    s["rate"] = s["rate"].replace(-1, np.nan)
    return s


def p10_check(d):
    """Rate 0.1 on the no-dropout network should reproduce P10 (same seeds and subsamples)."""
    files = sorted(glob.glob(os.path.join(P10, "*_split*.csv")))
    if not files:
        return None
    p = pd.concat([pd.read_csv(f) for f in files])
    p = p[p.method.isin(["cqr", "credo_fixed_dropout", "credo_adaptive_dropout"])].copy()
    p["method"] = p.method.str.replace("_dropout", "")
    q = d[(d.network == "nodrop") & (d.generator.isin(["none", "dropout"])) &
          ((d.rate == 0.1) | (d.method == "cqr"))]
    m = p.merge(q, on=["dataset", "split", "fraction", "method"], suffixes=("_p10", "_p15"))
    m["width_rel_diff"] = m.width_p15 / m.width_p10 - 1
    m["cover_diff"] = m.cover_p15 - m.cover_p10
    return m[["dataset", "split", "fraction", "method", "width_p10", "width_p15", "width_rel_diff",
              "cover_p10", "cover_p15", "cover_diff"]]


def selection(d):
    """Stage 2: the test results (stage 1) of the rate chosen on D_tr, per split, for CREDO and,
    on the same draws, UACQR-P; averaged over splits like summary()."""
    files = sorted(glob.glob(os.path.join(IN, "selection", "*_split*.csv")))
    sel = pd.concat([pd.read_csv(f) for f in files])
    chosen = sel[sel.selected][["dataset", "split", "fraction", "method", "rate", "any_feasible"]]
    drop = d[(d.network == "nodrop") & (d.generator == "dropout")]
    rows = []
    for _, c in chosen.iterrows():
        for m in [c.method, "uacqrp"]:
            r = drop[(drop.dataset == c.dataset) & (drop.split == c.split) &
                     (drop.fraction == c.fraction) & (drop.method == m) &
                     np.isclose(drop.rate, c.rate)]
            assert len(r) == 1, (c.to_dict(), m)
            rows.append({**r.iloc[0].to_dict(), "selected_for": c.method,
                         "any_feasible": c.any_feasible})
    t = pd.DataFrame(rows)
    t["method"] = np.where(t.method == "uacqrp", "uacqrp_at_" + t.selected_for, t.method)
    t["generator"] = "dropout_selected"
    s = summary(t.drop(columns=["selected_for"]).assign(rate=-1))
    rates = chosen.groupby(["dataset", "fraction", "method"]).rate.agg(
        lambda x: " ".join(f"{v:g}" for v in x)).rename("chosen_rates").reset_index()
    feas = chosen.groupby(["dataset", "fraction", "method"]).any_feasible.mean().reset_index()
    return s, sel, rates.merge(feas, on=["dataset", "fraction", "method"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-out", required=True)
    ap.add_argument("-selection", action="store_true", help="stage 2 (rate chosen on D_tr)")
    a = ap.parse_args()
    out = os.path.join(REPO, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(out, exist_ok=True)
    d = load()
    if a.selection:
        s, sel, rates = selection(d)
        s.to_csv(os.path.join(out, "selection_summary.csv"), index=False)
        sel.to_csv(os.path.join(out, "selection_tuning.csv"), index=False)
        rates.to_csv(os.path.join(out, "selection_rates.csv"), index=False)
        pd.set_option("display.width", 250)
        print(rates.to_string(index=False))
        print(s[["dataset", "fraction", "method", "width_ratio", "interval_score_ratio",
                 "q4_cover_iforest", "q4_iforest_meets", "q4_cover_knn", "q4_knn_meets", "cover"]]
              .round(3).to_string(index=False))
        sys.exit(0)
    s = summary(d)
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    chk = p10_check(d)
    if chk is not None:
        chk.to_csv(os.path.join(out, "p10_check.csv"), index=False)
        print("P10 check: max |width rel diff| = %.4f, max |cover diff| = %.4f"
              % (chk.width_rel_diff.abs().max(), chk.cover_diff.abs().max()))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["fraction", "network", "generator", "rate", "method", "width_ratio",
            "interval_score_ratio", "q4_interval_score_iforest_ratio", "q4_cover_iforest",
            "q4_cover_iforest_2se", "q4_iforest_meets", "q4_cover_knn", "q4_knn_meets", "cover", "tau"]
    for ds, g in s.groupby("dataset"):
        print(f"\n=== {ds} ===")
        print(g[g.method.isin(["cqr", "credo_adaptive", "credo_fixed", "uacqrp"])][cols]
              .round(3).to_string(index=False))
