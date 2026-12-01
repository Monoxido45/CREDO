"""P14: analyses from the stored S2 outputs, no new model runs.

Analyses (-analysis):
  quartiles   -- coverage of the seven main methods (and of the four methods of the matched
                 design on each generator) in each quarter of the test points ranked by
                 the Isolation Forest scarcity score (Q1 = most supported, Q4 = least supported),
                 with the same bins as the pipeline (coverage_by_score_quantile, 4 bins); per
                 dataset and method: mean per quarter over splits, and the lowest quarter mean.
  unadjusted  -- the coverage marks of P5 without the Holm adjustment across methods: each method
                 gets its own one-sided one-sample t-test of H0: E[coverage] >= 1 - alpha.
                 Reads the P5 per-split table (results/tmlr_review/P5/per_split_metrics.csv).
  share       -- epistemic share U_E / (U_A + U_E) on outliers vs the 20% most central inliers
                 (as decomp_boxplots.py) for adaptive and fixed CREDO on both generators; with
                 fixed gamma, U_E reflects only the dispersion of the draws.
  empty       -- number of empty CREDO intervals (lower > upper) per dataset and variant.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p14_analysis.py -analysis quartiles -out paper_results/tmlr_review/P14
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s2_metrics import load, pipeline_metrics  # noqa: E402
from s2_analysis import (GENERATORS, LEVEL, MAIN_METHODS, MATCHED_METHODS, REPO, TARGET,  # noqa: E402
                         holm, split_files)

DATASETS = ["qsar_fish_toxicity", "concrete", "airfoil", "winered", "communities", "star", "abalone",
            "winewhite", "cycle", "electric", "meps19", "superconductivity", "homes", "protein", "WEC"]
CREDO_KEYS = ["credo_adaptive_dropout", "credo_fixed_dropout", "credo_adaptive_epoch", "credo_fixed_epoch"]
COVERAGE = ["q4_coverage_iforest", "outlier_coverage_iforest", "outlier_coverage_lof", "q4_coverage_knn",
            "coverage"]


def quartiles(out):
    # main comparison, then the matched design of P9 (each generator with its own UACQR pair)
    designs = [("main", MAIN_METHODS, ("uacqrs_epoch", "uacqrp_epoch"))]
    designs += [(f"matched_{g}", MATCHED_METHODS[g], (f"uacqrs_{g}", f"uacqrp_{g}")) for g in GENERATORS]
    rows = []
    for ds in DATASETS:
        for path in split_files(ds):
            d = load(path)
            for design, methods, pair in designs:
                m = pipeline_metrics(d, list(methods.values()), uacqr_pair=pair)
                for name, row in zip(methods, m["scarcity_cover_isolation_forest"]):
                    rows.append({"design": design, "dataset": ds, "method": name,
                                 **{f"Q{j + 1}": row[j] for j in range(4)}})
    per = pd.DataFrame(rows)
    raw = os.path.join(REPO, "results", "tmlr_review", "P14")  # per-split table: local, not tracked
    os.makedirs(raw, exist_ok=True)
    per.to_csv(os.path.join(raw, "coverage_by_quarter_iforest_per_split.csv"), index=False)
    g = per.groupby(["design", "dataset", "method"], sort=False)[["Q1", "Q2", "Q3", "Q4"]]
    two_se = (2 * g.std(ddof=1) / np.sqrt(g.count())).add_suffix("_two_se")
    s = g.mean()
    s["Q1_Q3"] = s[["Q1", "Q2", "Q3"]].mean(axis=1)
    s["lowest_quarter"] = s[["Q1", "Q2", "Q3", "Q4"]].min(axis=1)
    s["lowest_is"] = s[["Q1", "Q2", "Q3", "Q4"]].idxmin(axis=1)
    s.join(two_se).reset_index().to_csv(os.path.join(out, "coverage_by_quarter_iforest.csv"), index=False)
    summ = s.groupby(["design", "method"], sort=False).agg(
        Q1_Q3_min=("Q1_Q3", "min"), Q1_Q3_max=("Q1_Q3", "max"),
        Q1_min=("Q1", "min"), Q1_max=("Q1", "max"),
        lowest_min=("lowest_quarter", "min"), lowest_median=("lowest_quarter", "median"),
        lowest_max=("lowest_quarter", "max"),
        lowest_is_Q4=("lowest_is", lambda v: int((v == "Q4").sum())))
    summ.reset_index().to_csv(os.path.join(out, "coverage_by_quarter_summary.csv"), index=False)
    print(summ.round(3).to_string())


def unadjusted(out):
    per = pd.read_csv(os.path.join(REPO, "results", "tmlr_review", "P5", "per_split_metrics.csv"))
    per = per[per.metric.isin(COVERAGE)]
    rows = []
    for (ds, metric, method), g in per.groupby(["dataset", "metric", "method"]):
        v = g["value"].dropna()
        p = stats.ttest_1samp(v, TARGET, alternative="less").pvalue
        rows.append({"dataset": ds, "metric": metric, "method": method, "n_splits": len(v),
                     "mean": v.mean(), "two_se": 2 * v.std(ddof=1) / np.sqrt(len(v)),
                     "p_unadjusted": p, "meets_target_unadjusted": bool(p >= LEVEL)})
    t = pd.DataFrame(rows)
    p5 = pd.read_csv(os.path.join(REPO, "paper_results", "tmlr_review", "P5", "marks_paired.csv"))
    p5 = p5[p5.metric.isin(COVERAGE)][["dataset", "metric", "method", "mark"]]
    t = t.merge(p5, on=["dataset", "metric", "method"], how="left")
    t["meets_target_holm"] = t["mark"].eq("meets_target")
    t.drop(columns="mark").to_csv(os.path.join(out, "coverage_marks_unadjusted.csv"), index=False)
    counts = t.groupby(["metric", "method"])[["meets_target_holm", "meets_target_unadjusted"]].sum()
    counts.reset_index().to_csv(os.path.join(out, "coverage_counts_unadjusted.csv"), index=False)
    print(counts.astype(int).to_string())


def share(out):
    rows = []
    for key in CREDO_KEYS:
        for det in ["lof", "isolation_forest"]:
            for ds in DATASETS:
                diffs = []
                for path in split_files(ds):
                    d = load(path)
                    sh = d[f"{key}_UE"] / (d[f"{key}_UA"] + d[f"{key}_UE"])
                    diffs.append(sh[d[f"outlier_idx_{det}"]].mean() - sh[d[f"inlier_idx_{det}"]].mean())
                diffs = np.asarray(diffs)
                rows.append({"variant": key, "detector": det, "dataset": ds, "n_splits": len(diffs),
                             "diff": diffs.mean(), "two_se_diff": 2 * diffs.std(ddof=1) / np.sqrt(len(diffs)),
                             "p_t": stats.ttest_1samp(diffs, 0.0, alternative="greater").pvalue,
                             "p_t_reverse": stats.ttest_1samp(diffs, 0.0, alternative="less").pvalue})
    t = pd.DataFrame(rows)
    for _, idx in t.groupby(["variant", "detector"]).groups.items():  # Holm across datasets
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p_t"].to_numpy())
        t.loc[idx, "p_holm_reverse"] = holm(t.loc[idx, "p_t_reverse"].to_numpy())
    t["verdict"] = np.where(t["p_holm"] < LEVEL, "outliers_higher",
                            np.where(t["p_holm_reverse"] < LEVEL, "inliers_higher", "no_difference"))
    t.to_csv(os.path.join(out, "epistemic_share_by_variant.csv"), index=False)
    counts = t.groupby(["variant", "detector"]).agg(
        outliers_higher=("verdict", lambda v: int((v == "outliers_higher").sum())),
        inliers_higher=("verdict", lambda v: int((v == "inliers_higher").sum())),
        median_diff=("diff", "median"))
    counts.reset_index().to_csv(os.path.join(out, "epistemic_share_counts.csv"), index=False)
    print(counts.round(3).to_string())


def empty(out):
    rows = []
    for ds in DATASETS:
        for key in CREDO_KEYS:
            n = e = 0
            for path in split_files(ds):
                d = load(path)
                lo, up = d[f"{key}_lower"], d[f"{key}_upper"]
                n += len(lo)
                e += int((lo > up).sum())
            rows.append({"dataset": ds, "variant": key, "test_points": n, "empty": e})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "empty_intervals.csv"), index=False)
    print(t[t["empty"] > 0].to_string(index=False))
    print(t.groupby("variant")[["test_points", "empty"]].sum().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-analysis", required=True, choices=["quartiles", "unadjusted", "share", "empty"])
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"quartiles": quartiles, "unadjusted": unadjusted, "share": share, "empty": empty}[a.analysis](a.out)


if __name__ == "__main__":
    main()
