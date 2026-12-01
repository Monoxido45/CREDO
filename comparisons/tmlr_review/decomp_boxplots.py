"""Epistemic share on outliers vs central inliers, from the S2 per-point outputs (Section 4.2).

For adaptive CREDO on the dropout draws (the paper's main implementation), the epistemic share of
a test point is U_E / (U_A + U_E), the share of the envelope width due to endpoint dispersion.
Outliers and the 20% most central inliers are those of the pipeline (LOF on t-SNE, and Isolation
Forest), stored per split by consolidated_run.py.

Outputs:
  - boxplots of the point-level shares pooled over the 50 splits, in the style of the submitted
    figure (comparisons/get_decomp_results.plot_boxplots);
  - a table per dataset and detector: mean share on outliers and on inliers (averaged per split,
    then over splits), the paired difference with 2 SE, a one-sided paired t-test across splits
    (H1: outliers > inliers), Holm across datasets, and the verdict.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/decomp_boxplots.py -out paper_results/tmlr_review/decomposition \
      -fig out/figures/tmlr_review/decomposition
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from s2_metrics import load  # noqa: E402
from s2_analysis import holm, split_files  # noqa: E402

DATASETS = ["qsar_fish_toxicity", "concrete", "airfoil", "winered", "communities", "star", "abalone",
            "winewhite", "cycle", "electric", "meps19", "superconductivity", "homes", "protein", "WEC"]
KEY = "credo_adaptive_dropout"
LEVEL = 0.05


def shares(dataset, det):
    pooled = {"inlier": [], "outlier": []}
    rows = []
    for path in split_files(dataset):
        d = load(path)
        ua, ue = d[f"{KEY}_UA"], d[f"{KEY}_UE"]
        share = ue / (ua + ue)
        o, i = share[d[f"outlier_idx_{det}"]], share[d[f"inlier_idx_{det}"]]
        pooled["outlier"].append(o)
        pooled["inlier"].append(i)
        rows.append((o.mean(), i.mean()))
    per = np.array(rows)
    return pooled, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-out", required=True)
    ap.add_argument("-fig", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    import get_decomp_results as gd  # the submitted figure's style
    table = []
    for det, suffix in [("lof", ""), ("isolation_forest", "_isolation_forest")]:
        boxes = {}
        for ds in DATASETS:
            pooled, per = shares(ds, det)
            boxes[ds] = pd.DataFrame({
                "epistemic_uncertainty": np.concatenate(pooled["inlier"] + pooled["outlier"]),
                "type": np.repeat(["inlier", "outlier"], [sum(map(len, pooled["inlier"])),
                                                          sum(map(len, pooled["outlier"]))])})
            diff = per[:, 0] - per[:, 1]
            table.append({"detector": det, "dataset": ds, "n_splits": len(per),
                          "share_outlier": per[:, 0].mean(), "share_inlier": per[:, 1].mean(),
                          "diff": diff.mean(), "two_se_diff": 2 * diff.std(ddof=1) / np.sqrt(len(diff)),
                          "p_t": stats.ttest_1samp(diff, 0.0, alternative="greater").pvalue,
                          "p_t_reverse": stats.ttest_1samp(diff, 0.0, alternative="less").pvalue})
        gd.style_plot_fonts()
        fig = gd.plot_boxplots(boxes, output_path=None, show=False)
        fig.texts[0].set_text("Epistemic share")
        fig.savefig(os.path.join(a.fig, f"disentanglement_boxplots{suffix}.png"), dpi=300, bbox_inches="tight")
    out = pd.DataFrame(table)
    for det, idx in out.groupby("detector").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_t"].to_numpy())
        out.loc[idx, "p_holm_reverse"] = holm(out.loc[idx, "p_t_reverse"].to_numpy())
    out["verdict"] = np.where(out["p_holm"] < LEVEL, "outliers_higher",
                              np.where(out["p_holm_reverse"] < LEVEL, "inliers_higher", "no_difference"))
    out.to_csv(os.path.join(a.out, "epistemic_share.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
