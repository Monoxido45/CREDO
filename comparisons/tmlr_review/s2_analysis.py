"""Per-split metrics from the S2 outputs and the analyses of the revision (P5, P7, P8, P9).

Two marking rules are available:
  - "paired" (P5, default): for width/score metrics, every method is compared with the best one
    (lowest mean) by a one-sided paired t-test on the per-split differences, with a Wilcoxon
    signed-rank test as a check; p-values are Holm-adjusted across methods within each
    dataset x metric, and a method is marked when it is not significantly worse at 5%.
    For coverage metrics, each method gets a one-sided one-sample t-test of
    H0: E[coverage] >= 1 - alpha (Holm across methods within dataset x metric); "meets target"
    means H0 is not rejected.
  - "ci_overlap" (the submitted rule, Appendix B.2): a method is marked when its mean +- 2 SE
    interval intersects that of the best method; for coverage, the method closest to the target
    is best when none reaches it.

Metrics (P7): coverage and interval score, marginally and inside the scarce groups (scarcity Q4
under the kNN and Isolation Forest scores) and the outlier groups (LOF, Isolation Forest); width;
ILR as a descriptive diagnostic (no marking).

Analyses (-analysis):
  main      -- the seven methods of the main comparison (P5 marks, P7 metrics)
  matched   -- P9: CREDO fixed/adaptive and UACQR-S/P on each endpoint generator (dropout, epoch),
               marks within each generator, and paired differences adaptive CREDO - UACQR-P
  alignment -- P8: Spearman correlations and Q4 overlap between CREDO's own kNN radius (the score
               behind gamma(x)) and the two diagnostic scarcity scores, on the test points
  k_table   -- P8/P4: k of gamma(x) (ceil(d log n_train)) and of the diagnostic kNN score
               (ceil(log(n_train + 1))) per dataset, from the data files and the split rule

Usage (from the CREDO directory):
  python comparisons/tmlr_review/s2_analysis.py -datasets electric cycle -out paper_results/tmlr_review/P5
  python comparisons/tmlr_review/s2_analysis.py -analysis matched -datasets electric -out <dir>
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s2_metrics import load, pipeline_metrics, subgroup_interval_scores  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
S2 = os.path.join(REPO, "results", "tmlr_review", "S2")
ALPHA = 0.1
TARGET = 1 - ALPHA
LEVEL = 0.05
TOL = 1e-12  # tolerance of the submitted interval_intersects

# main comparison: the submitted seven methods, now on one shared network (design B)
MAIN_METHODS = {
    "CREDO (fixed)": "credo_fixed_dropout",
    "CREDO (adaptive)": "credo_adaptive_dropout",
    "CQR": "cqr",
    "CQR-r": "cqrr",
    "UACQR-S": "uacqrs_epoch",
    "UACQR-P": "uacqrp_epoch",
    "EPICScore": "epic",
}
COVERAGE_METRICS = {  # metric name -> how to read it from pipeline_metrics
    "coverage": ("cover", None),
    "q4_coverage_knn": ("scarcity_cover", -1),
    "q4_coverage_iforest": ("scarcity_cover_isolation_forest", -1),
    "outlier_coverage_lof": ("cover_out", None),
    "outlier_coverage_iforest": ("cover_out_isolation_forest", None),
}
LOWER_IS_BETTER = {
    "interval_score": ("isl", None),
    "interval_score_q4_knn": ("isl_q4_knn", None),
    "interval_score_q4_iforest": ("isl_q4_iforest", None),
    "interval_score_outlier_lof": ("isl_out_lof", None),
    "interval_score_outlier_iforest": ("isl_out_iforest", None),
    "width": ("length", None),
}
DESCRIPTIVE = {"ilr_lof": ("ratio_out", None), "ilr_iforest": ("ratio_out_isolation_forest", None)}


def split_files(dataset):
    """Production split files, in split order (split_0_validate.npz is the pre-launch check)."""
    paths = [p for p in glob.glob(os.path.join(S2, dataset, "split_*.npz"))
             if re.fullmatch(r"split_\d+\.npz", os.path.basename(p))]
    return sorted(paths, key=lambda p: int(os.path.basename(p)[6:-4]))


# P9: the 2 x 4 matched design; UACQR's finite-interval filter uses the pair of the same generator
GENERATORS = ["dropout", "epoch"]
MATCHED_METHODS = {gen: {"CREDO (fixed)": f"credo_fixed_{gen}",
                         "CREDO (adaptive)": f"credo_adaptive_{gen}",
                         "UACQR-S": f"uacqrs_{gen}",
                         "UACQR-P": f"uacqrp_{gen}"} for gen in GENERATORS}


def per_split_metrics(dataset, methods=MAIN_METHODS, uacqr_pair=("uacqrs_epoch", "uacqrp_epoch"),
                      augment=None):
    """Long table: dataset, split, method, metric, value.

    ``augment(d)`` may add interval keys to a split's dict before the metrics (used by P11).
    """
    rows = []
    names, keys = list(methods), list(methods.values())
    for path in split_files(dataset):
        i = int(path.rsplit("_", 1)[1].split(".")[0])
        d = load(path)
        if augment is not None:
            d = augment(d)
        rows += metric_rows(dataset, i, names, all_metrics(d, keys, uacqr_pair))
    return pd.DataFrame(rows)


def all_metrics(d, keys, uacqr_pair=("uacqrs_epoch", "uacqrp_epoch")):
    """pipeline_metrics plus the P7 subgroup interval scores, for the interval keys ``keys``."""
    m = pipeline_metrics(d, keys, uacqr_pair=uacqr_pair)
    m.update(subgroup_interval_scores(d, keys, uacqr_pair=uacqr_pair))
    return m


def metric_rows(dataset, split, names, m):
    """Long-table rows (dataset, split, method, metric, value) from an ``all_metrics`` dict."""
    rows = []
    for metric, (field, col) in {**COVERAGE_METRICS, **LOWER_IS_BETTER, **DESCRIPTIVE}.items():
        vals = m[field] if col is None else m[field][:, col]
        for name, v in zip(names, vals):
            rows.append({"dataset": dataset, "split": split, "method": name, "metric": metric,
                         "value": float(v)})
    return rows


def holm(pvals):
    """Holm-adjusted p-values (step-down), same order as the input; NaNs are kept."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    running = 0.0
    for rank, j in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[j]))
        out[j] = running
    return out


def paired_marks(df):
    """P5 rule. Returns one row per dataset x metric x method."""
    out = []
    for (ds, metric), g in df.groupby(["dataset", "metric"]):
        w = g.pivot(index="split", columns="method", values="value")
        means = w.mean()
        se = w.std(ddof=1) / np.sqrt(w.notna().sum())
        n = int(w.notna().sum().min())
        if metric in COVERAGE_METRICS:
            p_t = [stats.ttest_1samp(w[c].dropna(), TARGET, alternative="less").pvalue
                   for c in w.columns]
            p_w = [stats.wilcoxon(w[c].dropna() - TARGET, alternative="less").pvalue
                   if np.any(w[c].dropna() != TARGET) else 1.0 for c in w.columns]
            adj_t, adj_w = holm(p_t), holm(p_w)
            meets = adj_t >= LEVEL
            # P6: if no method meets the target, the closest one (by mean) is "closest to target"
            closest = means.sub(TARGET).abs().idxmin() if not meets.any() else None
            for c, pt, pw, mk in zip(w.columns, adj_t, adj_w, meets):
                out.append({"dataset": ds, "metric": metric, "method": c, "n_splits": n,
                            "mean": means[c], "two_se": 2 * se[c], "p_holm_t": pt,
                            "p_holm_wilcoxon": pw, "mark": "meets_target" if mk else
                            ("closest_to_target" if c == closest else ""),
                            "wilcoxon_agrees": (pw >= LEVEL) == mk})
        elif metric in LOWER_IS_BETTER:
            best = means.idxmin()
            p_t, p_w = [], []
            for c in w.columns:
                if c == best:
                    p_t.append(np.nan); p_w.append(np.nan); continue
                d = (w[c] - w[best]).dropna()
                p_t.append(stats.ttest_rel(w[c][d.index], w[best][d.index], alternative="greater").pvalue)
                p_w.append(stats.wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) else 1.0)
            adj_t, adj_w = holm(p_t), holm(p_w)
            for c, pt, pw in zip(w.columns, adj_t, adj_w):
                mk = c == best or pt >= LEVEL
                out.append({"dataset": ds, "metric": metric, "method": c, "n_splits": n,
                            "mean": means[c], "two_se": 2 * se[c], "p_holm_t": pt,
                            "p_holm_wilcoxon": pw, "mark": ("best" if c == best else
                                                            "not_worse" if mk else ""),
                            "wilcoxon_agrees": True if c == best else ((pw >= LEVEL) == mk)})
        else:  # descriptive metrics: no marking (P7)
            for c in w.columns:
                out.append({"dataset": ds, "metric": metric, "method": c, "n_splits": n,
                            "mean": means[c], "two_se": 2 * se[c], "p_holm_t": np.nan,
                            "p_holm_wilcoxon": np.nan, "mark": "", "wilcoxon_agrees": True})
    return pd.DataFrame(out)


def ci_overlap_marks(df):
    """The submitted rule (Appendix B.2), kept for comparison."""
    out = []
    for (ds, metric), g in df.groupby(["dataset", "metric"]):
        w = g.pivot(index="split", columns="method", values="value")
        means, se2 = w.mean(), 2 * w.std(ddof=1) / np.sqrt(w.notna().sum())
        lo, hi = means - se2, means + se2
        if metric in COVERAGE_METRICS:
            # as plot_scarcity_q4_coverage_smis_selection.mark_cells: CI reaches the target; else
            # CIs intersecting the CI closest to the target
            reach = hi >= TARGET
            if reach.any():
                mark = reach
            else:
                dist = pd.Series(np.where((lo <= TARGET) & (TARGET <= hi), 0.0,
                                          np.minimum((lo - TARGET).abs(), (hi - TARGET).abs())),
                                 index=means.index)
                best = dist.idxmin()
                mark = (lo <= hi[best] + TOL) & (lo[best] <= hi + TOL)
        elif metric in LOWER_IS_BETTER:
            best = means.idxmin()
            mark = (lo <= hi[best] + TOL) & (lo[best] <= hi + TOL)
        else:  # submitted: higher ILR is better
            best = means.idxmax()
            mark = (lo <= hi[best] + TOL) & (lo[best] <= hi + TOL)
        for c in w.columns:
            out.append({"dataset": ds, "metric": metric, "method": c, "mean": means[c],
                        "two_se": se2[c], "mark_ci": bool(mark[c])})
    return pd.DataFrame(out)


def matched_metrics(dataset):
    """P9: per-split metrics of the 2 x 4 design, with a ``generator`` column."""
    parts = []
    for gen in GENERATORS:
        m = per_split_metrics(dataset, MATCHED_METHODS[gen], uacqr_pair=(f"uacqrs_{gen}", f"uacqrp_{gen}"))
        m.insert(1, "generator", gen)
        parts.append(m)
    return pd.concat(parts, ignore_index=True)


def matched_marks(df):
    """P5 marks computed within each generator (the four methods share the same draws)."""
    parts = []
    for gen, g in df.groupby("generator"):
        mk = paired_marks(g.drop(columns="generator"))
        mk.insert(1, "generator", gen)
        parts.append(mk)
    return pd.concat(parts, ignore_index=True)


def head_to_head(df, a="CREDO (adaptive)", b="UACQR-P", by=("generator",)):
    """Paired differences a - b across splits, per dataset x metric (x generator).

    Two-sided paired t-test on the per-split differences, Holm-adjusted across datasets within
    metric (x generator). ``verdict`` is "tie" when not significant at 5%; otherwise lower is
    better for scores and width, and for coverage and ILR it only reports which is higher (over-
    and under-coverage are not symmetric; whether a method meets the target is in the marks).
    """
    by = list(by)
    rows = []
    for key, g in df.groupby(["dataset", "metric"] + by):
        w = g.pivot(index="split", columns="method", values="value")
        if a not in w or b not in w:
            continue
        dd = (w[a] - w[b]).dropna()
        p = stats.ttest_rel(w[a][dd.index], w[b][dd.index]).pvalue if len(dd) > 1 and dd.std() > 0 else 1.0
        rec = dict(zip(["dataset", "metric"] + by, key if isinstance(key, tuple) else (key,)))
        rec.update({"n_splits": len(dd), "mean_a": w[a].mean(), "mean_b": w[b].mean(),
                    "mean_diff": dd.mean(), "two_se_diff": 2 * dd.std(ddof=1) / np.sqrt(len(dd)),
                    "p_t": p})
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["metric"] + by).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_t"].to_numpy())

    def verdict(r):
        if r["p_holm"] >= LEVEL:
            return "tie"
        if r["metric"] in LOWER_IS_BETTER:
            return "a_better" if r["mean_diff"] < 0 else "b_better"
        return "a_higher" if r["mean_diff"] > 0 else "b_higher"
    out["verdict"] = out.apply(verdict, axis=1)
    return out


# ---- P8: alignment between gamma(x)'s score and the diagnostic scarcity scores -------------------
def scarcity_alignment(dataset):
    """Per split: Spearman correlations on the test points and Q4 overlaps.

    ``credo_knn_dist_test`` is r_k(x) with CREDO's k; gamma(x) is a decreasing function of it, so
    rank statistics of r_k are those of -gamma(x). Q4 = test points above the 75% quantile.
    """
    rows = []
    for path in split_files(dataset):
        d = load(path)
        i = int(path.rsplit("_", 1)[1].split(".")[0])
        own, knn, ifo = d["credo_knn_dist_test"], d["scarcity_knn"], d["scarcity_iforest"]
        q4 = {n: s > np.quantile(s, 0.75) for n, s in [("own", own), ("knn", knn), ("iforest", ifo)]}
        rows.append({
            "dataset": dataset, "split": i, "k_gamma": int(d["credo_knn_k"]),
            "spearman_own_knn": stats.spearmanr(own, knn).statistic,
            "spearman_own_iforest": stats.spearmanr(own, ifo).statistic,
            "spearman_knn_iforest": stats.spearmanr(knn, ifo).statistic,
            "spearman_gamma_knn": stats.spearmanr(-d["credo_adaptive_dropout_gamma"], knn).statistic,
            "q4_overlap_own_knn": (q4["own"] & q4["knn"]).sum() / q4["own"].sum(),
            "q4_overlap_own_iforest": (q4["own"] & q4["iforest"]).sum() / q4["own"].sum(),
        })
    return pd.DataFrame(rows)


def k_table(datasets):
    """k of gamma(x) and of the diagnostic kNN score, from the data and the split rule (split 0).

    Split sizes do not depend on the seed, so one split gives n_train for all 50.
    """
    from sklearn.model_selection import train_test_split
    rows = []
    for ds in datasets:
        data = pd.read_csv(os.path.join(REPO, "data", f"{ds}.csv"))
        n, d = len(data), data.shape[1] - 1
        idx_trc, _ = train_test_split(np.arange(n), test_size=0.2, random_state=0)
        idx_tr, _ = train_test_split(idx_trc, test_size=1 - 0.7, random_state=0)
        n_tr = len(idx_tr)
        k = int(np.ceil(d * np.log(n_tr)))
        rows.append({"dataset": ds, "n": n, "d": d, "n_train": n_tr, "k_gamma": k,
                     "k_gamma_over_n_train": k / n_tr,
                     "k_diagnostic": int(np.ceil(np.log(n_tr + 1)))})
    return pd.DataFrame(rows)


# ---- P4: sign of U_E -------------------------------------------------------------------------------
def ue_sign(dataset):
    """Per CREDO variant: share of test points with U_E < 0 (over all splits), splits with any, the
    most negative U_E relative to the envelope width at that point, and the mean U_E share."""
    acc = {}
    for path in split_files(dataset):
        d = load(path)
        for kind in ["fixed", "adaptive"]:
            for gen in GENERATORS:
                k = f"credo_{kind}_{gen}"
                ue, env = d[f"{k}_UE"], d[f"{k}_u"] - d[f"{k}_ell"]
                a = acc.setdefault(k, {"n_points": 0, "n_neg": 0, "splits_with_neg": 0, "min_rel": 0.0})
                neg = ue < 0
                a["n_points"] += ue.size
                a["n_neg"] += int(neg.sum())
                a["splits_with_neg"] += int(neg.any())
                if neg.any():
                    a["min_rel"] = min(a["min_rel"], float(np.min(ue[neg] / env[neg])))
    n_splits = len(split_files(dataset))
    return pd.DataFrame([{"dataset": dataset, "variant": k, "n_splits": n_splits,
                          "share_points_negative": a["n_neg"] / a["n_points"],
                          "splits_with_negative": a["splits_with_neg"],
                          "most_negative_UE_over_envelope": a["min_rel"], "n_points": a["n_points"]}
                         for k, a in acc.items()])


def show(name, v):
    print(f"== {name}")
    with pd.option_context("display.width", 250, "display.max_rows", 2000, "display.max_columns", 40):
        print(v.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-datasets", nargs="+", required=True)
    ap.add_argument("-analysis", choices=["main", "matched", "alignment", "k_table", "ue_sign"],
                    default="main")
    ap.add_argument("-rule", choices=["paired", "ci_overlap", "both"], default="both")
    ap.add_argument("-out", default=None)
    a = ap.parse_args()
    res = {}
    if a.analysis == "main":
        df = pd.concat([per_split_metrics(d) for d in a.datasets], ignore_index=True)
        res["per_split_metrics"] = df
        if a.rule in ("paired", "both"):
            res["marks_paired"] = paired_marks(df)
        if a.rule in ("ci_overlap", "both"):
            res["marks_ci_overlap"] = ci_overlap_marks(df)
    elif a.analysis == "matched":
        df = pd.concat([matched_metrics(d) for d in a.datasets], ignore_index=True)
        res["per_split_metrics_matched"] = df
        res["marks_paired_matched"] = matched_marks(df)
        res["head_to_head_matched"] = head_to_head(df)
    elif a.analysis == "alignment":
        per = pd.concat([scarcity_alignment(d) for d in a.datasets], ignore_index=True)
        res["scarcity_alignment_per_split"] = per
        cols = [c for c in per.columns if c.startswith(("spearman", "q4_overlap"))]
        summ = per.groupby("dataset", sort=False)[cols].agg(["mean", "min", "max"])
        summ.columns = ["_".join(c) for c in summ.columns]
        summ.insert(0, "n_splits", per.groupby("dataset", sort=False).size())
        summ.insert(1, "k_gamma", per.groupby("dataset", sort=False)["k_gamma"].first())
        res["scarcity_alignment"] = summ.reset_index()
    elif a.analysis == "ue_sign":
        res["ue_sign"] = pd.concat([ue_sign(d) for d in a.datasets], ignore_index=True)
    else:
        res["k_table"] = k_table(a.datasets)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for k, v in res.items():
            v.to_csv(os.path.join(a.out, f"{k}.csv"), index=False)
    for k, v in res.items():
        if not k.startswith("per_split"):
            show(k, v)
