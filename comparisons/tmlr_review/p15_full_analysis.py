"""P15 option (b): analysis of p15_full_selection.py next to the S2 outputs, and the decision rule.

Decision rule (fixed before the run): adaptive
CREDO with the rate chosen on D_tr becomes the main CREDO if, over the 15 datasets x 50 splits,
  1. it meets the Q4 coverage target (P5 rule) on at least (count with rate 0.1) - 1 datasets,
     under the IF score and under the kNN score separately;
  2. its marginal interval score is not significantly worse than with rate 0.1 on any dataset
     (one-sided paired t-test, Holm across datasets, 5%) and significantly better on at least 4 of
     the 7 largest datasets;
  3. on the same draws it meets the IF Q4 target on more datasets than UACQR-P.

Marks for 1 use the main comparison with the two CREDO rows replaced by the selected variant
(the configuration it would have as the main CREDO); the 9-method set (both CREDO versions) is
reported as a check. Marks for 3 use the matched design on the selected draws.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p15_full_analysis.py -out paper_results/tmlr_review/P15/full
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_metrics  # noqa: E402
import s2_analysis as sa  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
FULL = os.path.join(REPO, "results", "tmlr_review", "P15", "full")
DATASETS = ["WEC", "protein", "homes", "superconductivity", "meps19", "electric", "cycle",
            "winewhite", "abalone", "star", "communities", "winered", "airfoil", "concrete",
            "qsar_fish_toxicity"]  # by size, largest first
LARGEST7 = DATASETS[:7]
NEW_TAGS = ["dropout_r05", "dropout_r025", "dropout_r01", "dropsel"]
# the new UACQR keys get UACQR's finite-interval filter, as the S2 ones
s2_metrics.UACQR_KEYS.update({f"uacqr{v}_{t}" for v in "sp" for t in NEW_TAGS})

SEL = {"CREDO (fixed, rate on D_tr)": "credo_fixed_dropsel",
       "CREDO (adaptive, rate on D_tr)": "credo_adaptive_dropsel"}
MAIN_SEL = {**{k: v for k, v in sa.MAIN_METHODS.items() if not k.startswith("CREDO")},
            "CREDO (fixed)": "credo_fixed_dropsel", "CREDO (adaptive)": "credo_adaptive_dropsel"}
MAIN_9 = {**sa.MAIN_METHODS, **SEL}
MATCHED_SEL = {"CREDO (fixed)": "credo_fixed_dropsel", "CREDO (adaptive)": "credo_adaptive_dropsel",
               "UACQR-S": "uacqrs_dropsel", "UACQR-P": "uacqrp_dropsel"}


_s2_split_files = sa.split_files


def split_files_done(dataset):
    """S2 split files that also have a P15 file (all 50 once the run is complete)."""
    return [p for p in _s2_split_files(dataset)
            if os.path.exists(os.path.join(FULL, dataset, os.path.basename(p)))]


sa.split_files = split_files_done  # per_split_metrics looks it up at call time


def augment(d):
    meta = json.loads(str(d["meta"]))
    path = os.path.join(FULL, meta["dataset"], f"split_{meta['split']}.npz")
    with np.load(path, allow_pickle=False) as f:
        new = {k: f[k] for k in f.files if k != "meta"}
    return {**d, **new}


def run_info(dataset):
    rows = []
    for path in sa.split_files(dataset):
        i = int(path.rsplit("_", 1)[1].split(".")[0])
        with np.load(os.path.join(FULL, dataset, f"split_{i}.npz"), allow_pickle=False) as f:
            rows.append({"dataset": dataset, "split": i,
                         "rate_fixed": float(f["chosen_rate_credo_fixed"]),
                         "rate_adaptive": float(f["chosen_rate_credo_adaptive"]),
                         "feasible_fixed": bool(f["rate_feasible_credo_fixed"]),
                         "feasible_adaptive": bool(f["rate_feasible_credo_adaptive"]),
                         "check_cqr": float(f["check_cqr_maxabs"]),
                         "check_tuning": float(f["check_tuning_maxabs"]),
                         "seconds": sum(json.loads(str(f["meta"]))["seconds"].values())})
    return pd.DataFrame(rows)


def meets_count(marks, method, metric):
    m = marks[(marks.method == method) & (marks.metric == metric)]
    return int((m.mark == "meets_target").sum()), sorted(m[m.mark == "meets_target"].dataset)


def paired_vs(df, a, b, metric):
    """Per dataset: one-sided paired t-tests of a - b (worse: greater; better: less), Holm."""
    rows = []
    for ds, g in df[df.metric == metric].groupby("dataset"):
        w = g.pivot(index="split", columns="method", values="value")
        dd = (w[a] - w[b]).dropna()
        same = len(dd) < 2 or dd.std() == 0
        rows.append({"dataset": ds, "mean_a": w[a].mean(), "mean_b": w[b].mean(),
                     "ratio": w[a].mean() / w[b].mean(), "mean_diff": dd.mean(),
                     "p_worse": 1.0 if same else stats.ttest_rel(w[a][dd.index], w[b][dd.index],
                                                                  alternative="greater").pvalue,
                     "p_better": 1.0 if same else stats.ttest_rel(w[a][dd.index], w[b][dd.index],
                                                                   alternative="less").pvalue})
    out = pd.DataFrame(rows)
    out["p_worse_holm"] = sa.holm(out.p_worse.to_numpy())
    out["p_better_holm"] = sa.holm(out.p_better.to_numpy())
    out["sig_worse"] = out.p_worse_holm < sa.LEVEL
    out["sig_better"] = out.p_better_holm < sa.LEVEL
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-out", required=True)
    ap.add_argument("-datasets", nargs="+", default=DATASETS)
    a = ap.parse_args()
    out = os.path.join(REPO, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)

    info = pd.concat([run_info(d) for d in a.datasets], ignore_index=True)
    info.to_csv(os.path.join(out, "run_info.csv"), index=False)
    print("splits:", len(info), "| max check_cqr:", info.check_cqr.max(),
          "| max check_tuning:", info.check_tuning.max())
    rates = info.groupby("dataset").agg(
        adaptive=("rate_adaptive", lambda x: " ".join(f"{v:g}:{c}" for v, c in
                                                      x.value_counts().sort_index().items())),
        fixed=("rate_fixed", lambda x: " ".join(f"{v:g}:{c}" for v, c in
                                                x.value_counts().sort_index().items())),
        feasible_adaptive=("feasible_adaptive", "mean"), feasible_fixed=("feasible_fixed", "mean"))
    rates = rates.reindex(a.datasets)
    rates.to_csv(os.path.join(out, "chosen_rates.csv"))
    print(rates.to_string())

    # main comparison: 9 methods (both CREDO versions); and the "main" configuration (7 methods)
    df9 = pd.concat([sa.per_split_metrics(d, MAIN_9, augment=augment) for d in a.datasets],
                    ignore_index=True)
    df9.to_csv(os.path.join(out, "per_split_metrics_main9.csv"), index=False)
    marks9 = sa.paired_marks(df9)
    marks9.to_csv(os.path.join(out, "marks_main9.csv"), index=False)
    df7 = df9[df9.method.isin([k for k in sa.MAIN_METHODS if not k.startswith("CREDO")]
                              + list(SEL))].copy()
    df7["method"] = df7.method.replace({"CREDO (fixed, rate on D_tr)": "CREDO (fixed)",
                                        "CREDO (adaptive, rate on D_tr)": "CREDO (adaptive)"})
    marks7 = sa.paired_marks(df7)
    marks7.to_csv(os.path.join(out, "marks_main_selected.csv"), index=False)
    df7o = df9[df9.method.isin(list(sa.MAIN_METHODS))]
    marks7o = sa.paired_marks(df7o)

    # matched design on the selected draws
    dfm = pd.concat([sa.per_split_metrics(d, MATCHED_SEL, uacqr_pair=("uacqrs_dropsel", "uacqrp_dropsel"),
                                          augment=augment) for d in a.datasets], ignore_index=True)
    dfm.to_csv(os.path.join(out, "per_split_metrics_matched_selected.csv"), index=False)
    marksm = sa.paired_marks(dfm)
    marksm.to_csv(os.path.join(out, "marks_matched_selected.csv"), index=False)
    h2h = sa.head_to_head(dfm.assign(generator="dropsel"))
    h2h.to_csv(os.path.join(out, "head_to_head_matched_selected.csv"), index=False)

    # decision rule
    print("\n== Rule 1: Q4 target met (P5 rule) ==")
    r1 = {}
    for metric in ["q4_coverage_iforest", "q4_coverage_knn"]:
        n01, l01 = meets_count(marks7o, "CREDO (adaptive)", metric)
        nsel, lsel = meets_count(marks7, "CREDO (adaptive)", metric)
        n9a, _ = meets_count(marks9, "CREDO (adaptive)", metric)
        n9s, _ = meets_count(marks9, "CREDO (adaptive, rate on D_tr)", metric)
        r1[metric] = nsel >= n01 - 1
        print(f"{metric}: rate 0.1 {n01}, chosen {nsel} (9-method set: {n9a} vs {n9s}); "
              f"lost {sorted(set(l01) - set(lsel))}, gained {sorted(set(lsel) - set(l01))}; "
              f"pass={r1[metric]}")
    for metric in ["q4_coverage_iforest", "q4_coverage_knn"]:
        for m in ["CQR", "CQR-r", "UACQR-S", "UACQR-P", "EPICScore", "CREDO (fixed)"]:
            print(f"   {metric} {m}: rate-0.1 set {meets_count(marks7o, m, metric)[0]}, "
                  f"selected set {meets_count(marks7, m, metric)[0]}")

    print("\n== Rule 2: marginal interval score, chosen vs rate 0.1 ==")
    pv = paired_vs(df9, "CREDO (adaptive, rate on D_tr)", "CREDO (adaptive)", "interval_score")
    pv = pv.set_index("dataset").reindex(a.datasets).reset_index()
    pv.to_csv(os.path.join(out, "rule2_interval_score.csv"), index=False)
    print(pv[["dataset", "mean_a", "mean_b", "ratio", "p_worse_holm", "p_better_holm",
              "sig_worse", "sig_better"]].round(4).to_string(index=False))
    n_better7 = int(pv[pv.dataset.isin(LARGEST7)].sig_better.sum())
    r2 = (not pv.sig_worse.any()) and n_better7 >= 4
    print(f"significantly worse on {int(pv.sig_worse.sum())} datasets; better on {n_better7} of the "
          f"7 largest; pass={r2}")

    print("\n== Rule 3: matched, IF Q4 target on the selected draws ==")
    nc, lc = meets_count(marksm, "CREDO (adaptive)", "q4_coverage_iforest")
    nu, lu = meets_count(marksm, "UACQR-P", "q4_coverage_iforest")
    r3 = nc > nu
    print(f"adaptive CREDO {nc} {lc}\nUACQR-P {nu} {lu}\npass={r3}")
    print(f"\nDECISION: {'main variant' if all(r1.values()) and r2 and r3 else 'variant/appendix'} "
          f"(rule 1 {r1}, rule 2 {r2}, rule 3 {r3})")

    # descriptive: widths and scores relative to CQR, and the Q4 coverage values
    keys = ["CREDO (adaptive)", "CREDO (adaptive, rate on D_tr)", "CREDO (fixed)",
            "CREDO (fixed, rate on D_tr)", "UACQR-P"]
    desc = []
    for ds in a.datasets:
        g = marks9[marks9.dataset == ds]
        cqr = g[g.method == "CQR"].set_index("metric")["mean"]
        for m in keys:
            r = g[g.method == m].set_index("metric")
            desc.append({"dataset": ds, "method": m,
                         "width_ratio": r.loc["width", "mean"] / cqr["width"],
                         "is_ratio": r.loc["interval_score", "mean"] / cqr["interval_score"],
                         "q4_if": r.loc["q4_coverage_iforest", "mean"],
                         "q4_knn": r.loc["q4_coverage_knn", "mean"],
                         "coverage": r.loc["coverage", "mean"]})
    desc = pd.DataFrame(desc)
    desc.to_csv(os.path.join(out, "descriptive.csv"), index=False)
    print("\n" + desc.pivot(index="dataset", columns="method", values="width_ratio")
          .reindex(a.datasets)[keys].round(3).to_string())
    print("\n" + desc.pivot(index="dataset", columns="method", values="is_ratio")
          .reindex(a.datasets)[keys].round(3).to_string())
    print("\n" + desc.pivot(index="dataset", columns="method", values="q4_if")
          .reindex(a.datasets)[keys].round(3).to_string())
    print("\n" + desc.pivot(index="dataset", columns="method", values="q4_knn")
          .reindex(a.datasets)[keys].round(3).to_string())
