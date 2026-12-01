"""P19: one coverage rule for every table, and the tuned-vs-default check as a paired comparison.

Coverage marks. The P5 rule Holm-adjusted the one-sided coverage tests across the methods shown
together, so the same run could get different marks in different tables (7 methods in the main
comparison, 4 per generator in the matched one, 9 in the tuned table). Here each method is tested on
its own: a one-sided one-sample t-test of H0: E[coverage] >= 0.9 across the 50 splits, and the
method meets the target when H0 is not rejected at level 0.05. The mark then depends only on the
method and is the same wherever the run appears. When no method of a comparison meets the target,
the one whose mean is closest is marked "closest_to_target" (P6), as before. Interval-score and
width marks (paired tests against the best method, Holm-adjusted within the comparison) and ILR
are copied unchanged from P5/P9.

  -analysis coverage  writes P19/marks_paired.csv (main comparison, 7 methods) and
                      P19/marks_paired_matched.csv (matched comparison, 4 methods per generator),
                      with the same columns as the P5/P9 files plus p_t_unadjusted,
                      p_wilcoxon_unadjusted and rule.
  -analysis tuned     writes P19/tuned_vs_default.csv: adaptive CREDO with the default constants
                      (the main-comparison run) against the configuration selected on D_tr (P11),
                      two-sided paired t-tests across splits, Holm-adjusted across datasets.

Inputs are tracked files only: P15/full/per_split_metrics_main9.csv (per-split metrics of the main
comparison; equal to the S2 outputs), P5/P9 marks (means and 2 x SE of the matched runs, from which
the one-sample t-test is exact), P16/per_split_metrics.csv (tuned runs), P11/selection.csv.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p19_marks.py -analysis coverage -out paper_results/tmlr_review/P19
  python comparisons/tmlr_review/p19_marks.py -analysis tuned -out paper_results/tmlr_review/P19
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_results", "tmlr_review")
TARGET, LEVEL = 0.9, 0.05
COVERAGE = ["coverage", "q4_coverage_iforest", "q4_coverage_knn", "outlier_coverage_iforest",
            "outlier_coverage_lof"]
MAIN = ["CREDO (fixed)", "CREDO (adaptive)", "CQR", "CQR-r", "UACQR-S", "UACQR-P", "EPICScore"]


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.empty_like(p)
    running = 0.0
    for rank, j in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[j]))
        out[j] = running
    return out


def p_from_summary(mean, two_se, n):
    """One-sided one-sample t-test of H0: E >= TARGET from the mean and 2 x SE (ddof = 1)."""
    se = two_se / 2.0
    if se == 0:
        return 1.0 if mean >= TARGET else 0.0
    return float(stats.t.cdf((mean - TARGET) / se, n - 1))


def closest(df, keys):
    """P6: within each comparison, mark the closest method when no method meets the target."""
    df = df.copy()
    for _, g in df.groupby(keys):
        if not (g["mark"] == "meets_target").any():
            j = (g["mean"] - TARGET).abs().idxmin()
            df.loc[j, "mark"] = "closest_to_target"
    return df


def coverage(out):
    # main comparison: from the per-split values (t-test and the Wilcoxon check)
    per = pd.read_csv(os.path.join(ROOT, "P15", "full", "per_split_metrics_main9.csv"))
    per = per[per["metric"].isin(COVERAGE) & per["method"].isin(MAIN)]
    p5 = pd.read_csv(os.path.join(ROOT, "P5", "marks_paired.csv"))
    rows = []
    for (ds, metric, method), g in per.groupby(["dataset", "metric", "method"]):
        v = g["value"].dropna().to_numpy()
        pt = float(stats.ttest_1samp(v, TARGET, alternative="less").pvalue)
        pw = float(stats.wilcoxon(v - TARGET, alternative="less").pvalue) if np.any(v != TARGET) else 1.0
        rows.append({"dataset": ds, "metric": metric, "method": method, "p_t_unadjusted": pt,
                     "p_wilcoxon_unadjusted": pw})
    new = pd.DataFrame(rows)
    cov = p5[p5["metric"].isin(COVERAGE)].drop(columns=["p_holm_t", "p_holm_wilcoxon", "mark",
                                                        "wilcoxon_agrees"])
    cov = cov.merge(new, on=["dataset", "metric", "method"], how="left", validate="one_to_one")
    assert cov["p_t_unadjusted"].notna().all()
    # the per-split means reproduce the P5 means
    chk = per.groupby(["dataset", "metric", "method"])["value"].mean().rename("m").reset_index()
    chk = chk.merge(cov[["dataset", "metric", "method", "mean"]])
    assert (chk["m"] - chk["mean"]).abs().max() < 1e-8
    cov["mark"] = np.where(cov["p_t_unadjusted"] >= LEVEL, "meets_target", "")
    cov["wilcoxon_agrees"] = (cov["p_wilcoxon_unadjusted"] >= LEVEL) == (cov["p_t_unadjusted"] >= LEVEL)
    cov = closest(cov, ["dataset", "metric"])
    cov["rule"] = "one-sample, unadjusted"
    rest = p5[~p5["metric"].isin(COVERAGE)].copy()
    rest["rule"] = "paired vs best, Holm within the comparison"
    main = pd.concat([cov, rest], ignore_index=True).sort_values(["dataset", "metric", "method"])
    main.to_csv(os.path.join(out, "marks_paired.csv"), index=False)

    # matched comparison: within each generator; the one-sample test is exact from mean and 2 x SE
    p9 = pd.read_csv(os.path.join(ROOT, "P9", "marks_paired_matched.csv"))
    cov9 = p9[p9["metric"].isin(COVERAGE)].copy()
    cov9["p_t_unadjusted"] = [p_from_summary(r["mean"], r["two_se"], r["n_splits"]) for _, r in cov9.iterrows()]
    cov9["p_wilcoxon_unadjusted"] = np.nan
    cov9["mark"] = np.where(cov9["p_t_unadjusted"] >= LEVEL, "meets_target", "")
    cov9["wilcoxon_agrees"] = np.nan
    cov9[["p_holm_t", "p_holm_wilcoxon"]] = np.nan
    cov9 = closest(cov9, ["dataset", "generator", "metric"])
    cov9["rule"] = "one-sample, unadjusted"
    rest9 = p9[~p9["metric"].isin(COVERAGE)].copy()
    rest9["rule"] = "paired vs best, Holm within the generator"
    matched = pd.concat([cov9, rest9], ignore_index=True).sort_values(["dataset", "generator", "metric", "method"])
    matched.to_csv(os.path.join(out, "marks_paired_matched.csv"), index=False)

    # consistency: a run that appears in both comparisons now has the same coverage mark
    a = main[main["metric"].isin(COVERAGE) & main["method"].str.startswith("CREDO")]
    b = matched[matched["metric"].isin(COVERAGE) & (matched["generator"] == "dropout")
                & matched["method"].str.startswith("CREDO")]
    j = a.merge(b, on=["dataset", "metric", "method"], suffixes=("_main", "_matched"))
    meets = lambda s: s == "meets_target"  # noqa: E731
    assert (meets(j["mark_main"]) == meets(j["mark_matched"])).all()

    # summaries
    c = main[main["metric"].isin(COVERAGE)]
    counts = c.assign(meets=c["mark"].eq("meets_target"), closest=c["mark"].eq("closest_to_target")) \
              .groupby(["metric", "method"])[["meets", "closest"]].sum().reset_index()
    counts.to_csv(os.path.join(out, "coverage_counts_main.csv"), index=False)
    c9 = matched[matched["metric"].isin(COVERAGE)]
    counts9 = c9.assign(meets=c9["mark"].eq("meets_target"), closest=c9["mark"].eq("closest_to_target")) \
                .groupby(["metric", "generator", "method"])[["meets", "closest"]].sum().reset_index()
    counts9.to_csv(os.path.join(out, "coverage_counts_matched.csv"), index=False)
    old = p5[p5["metric"].isin(COVERAGE)]
    marked_old = int(old["mark"].isin(["meets_target", "best", "not_worse", "closest_to_target"]).sum())
    print(counts.pivot(index="method", columns="metric", values="meets").to_string())
    print("\nclosest-to-target cells (main):", int(c["mark"].eq("closest_to_target").sum()),
          c[c["mark"] == "closest_to_target"][["dataset", "metric", "method"]].to_string(index=False))
    allm = main[main["mark"].isin(["meets_target", "best", "not_worse"])]
    print("\nWilcoxon agrees on", int(allm["wilcoxon_agrees"].astype(bool).sum()), "of", len(allm),
          "marked cases (main comparison; P5 had", marked_old, "marked coverage cells)")


def tuned(out):
    per = pd.read_csv(os.path.join(ROOT, "P15", "full", "per_split_metrics_main9.csv"))
    d = per[(per["method"] == "CREDO (adaptive)") & per["metric"].isin(["interval_score", "q4_coverage_iforest"])]
    d = d.pivot_table(index=["dataset", "split"], columns="metric", values="value")
    t = pd.read_csv(os.path.join(ROOT, "P16", "per_split_metrics.csv"))
    t = t[t["key"] == "credo_tuned_adaptive"].set_index(["dataset", "split"])[["mis", "q4_cov"]]
    j = d.join(t, how="inner")
    assert len(j) == len(d) == len(t) == 750
    sel = pd.read_csv(os.path.join(ROOT, "P11", "selection.csv"))
    sel = sel[sel["kind"] == "adaptive"].set_index("dataset")
    rows = []
    for ds, g in j.groupby(level=0):
        n = len(g)
        r = {"dataset": ds, "n_splits": n, "used_for_defaults": bool(sel.loc[ds, "used_for_defaults"])}
        for name, a, b in [("mis", "interval_score", "mis"), ("q4_cov", "q4_coverage_iforest", "q4_cov")]:
            x, y = g[a].to_numpy(), g[b].to_numpy()
            r[f"{name}_default"], r[f"{name}_tuned"] = x.mean(), y.mean()
            r[f"{name}_default_2se"] = 2 * x.std(ddof=1) / np.sqrt(n)
            r[f"{name}_tuned_2se"] = 2 * y.std(ddof=1) / np.sqrt(n)
            r[f"{name}_diff"] = (y - x).mean()
            r[f"{name}_p"] = float(stats.ttest_rel(y, x).pvalue)
        r["mis_change_pct"] = 100 * r["mis_diff"] / r["mis_default"]
        for v in ["default", "tuned"]:
            r[f"q4_cov_{v}_meets"] = p_from_summary(r[f"q4_cov_{v}"], r[f"q4_cov_{v}_2se"], n) >= LEVEL
        rows.append(r)
    res = pd.DataFrame(rows)
    for name in ["mis", "q4_cov"]:
        res[f"{name}_p_holm"] = holm(res[f"{name}_p"])
        res[f"{name}_significant"] = res[f"{name}_p_holm"] < LEVEL
    res.to_csv(os.path.join(out, "tuned_vs_default.csv"), index=False)
    cols = ["dataset", "mis_change_pct", "mis_significant", "q4_cov_diff", "q4_cov_significant",
            "q4_cov_default_meets", "q4_cov_tuned_meets"]
    print(res[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-analysis", required=True, choices=["coverage", "tuned"])
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"coverage": coverage, "tuned": tuned}[a.analysis](a.out)
