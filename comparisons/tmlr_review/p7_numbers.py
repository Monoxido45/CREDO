"""Numbers quoted in Section 4.1 (P7), from the P5 marks.

Writes to paper_results/tmlr_review/P7/:
  - counts.csv: per metric and method, the number of datasets where the method is marked
    (coverage: meets the target; scores and width: best or not significantly worse) and, for
    coverage, where it is the closest to the target when none meets it;
  - relative_gap.csv: per dataset, metric and method, mean / best mean - 1 (lower-is-better metrics);
  - ilr_above_one.csv: per detector and method, datasets with mean ILR > 1.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p7_numbers.py
"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_results", "tmlr_review")

if __name__ == "__main__":
    m = pd.read_csv(os.path.join(ROOT, "P5", "marks_paired.csv"))
    out = os.path.join(ROOT, "P7")
    os.makedirs(out, exist_ok=True)
    m["marked"] = m["mark"].isin(["meets_target", "best", "not_worse"])
    m["closest"] = m["mark"].eq("closest_to_target")
    counts = m.groupby(["metric", "method"])[["marked", "closest"]].sum().reset_index()
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    lower = m[m["metric"].str.startswith(("interval_score", "width"))].copy()
    best = lower.groupby(["dataset", "metric"])["mean"].transform("min")
    lower["relative_gap"] = lower["mean"] / best - 1
    lower[["dataset", "metric", "method", "mean", "relative_gap", "mark"]].to_csv(
        os.path.join(out, "relative_gap.csv"), index=False)
    ilr = m[m["metric"].str.startswith("ilr")]
    ilr.assign(above_one=ilr["mean"] > 1).groupby(["metric", "method"])["above_one"].sum().reset_index().to_csv(
        os.path.join(out, "ilr_above_one.csv"), index=False)
    print(counts.pivot(index="method", columns="metric", values="marked").to_string())
