"""P7 candidate figures: coverage and interval score, marginally and inside scarce/outlier groups.

Reads the marks table written by ``s2_analysis.py -analysis main`` (P5 rule, P6 labels) and draws,
for each group (marginal; scarcity Q4 under Isolation Forest and kNN; LOF and Isolation Forest
outliers):
  - a two-panel heatmap (methods x datasets): coverage, filled when the method meets the target
    and hatched when it is only the closest to the target (no method meets it); interval score,
    filled when the method is the best or not significantly worse;
  - a bar chart per method: datasets where coverage meets the target (light), plus those where the
    method is also marked on the group's interval score (dark), with the closest-to-target cases
    hatched on top;
and one compact three-panel summary (marginal, Q4 Isolation Forest, outliers Isolation Forest).
Styling follows the submitted figures (same method colors, highlight colors and layout).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/plot_p7_candidates.py -marks paper_results/tmlr_review/P5/marks_paired.csv \
      -out out/figures/tmlr_review/P7
"""
import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

DATASETS = ["qsar_fish_toxicity", "concrete", "airfoil", "winered", "communities", "star", "abalone",
            "winewhite", "cycle", "electric", "meps19", "superconductivity", "homes", "protein", "WEC"]
METHODS = ["CREDO (fixed)", "CREDO (adaptive)", "CQR", "CQR-r", "UACQR-S", "UACQR-P", "EPICScore"]
EMPHASIZED = {"CREDO (fixed)", "CREDO (adaptive)"}
# the submitted figures' colors (Okabe-Ito), by method
METHOD_COLORS = {"CREDO (fixed)": "#0072B2", "CREDO (adaptive)": "#009E73", "CQR": "#D55E00",
                 "CQR-r": "#CC79A7", "UACQR-S": "#E69F00", "UACQR-P": "#56B4E9", "EPICScore": "#6A3D9A"}
COVERAGE_FILL, SCORE_FILL = "#D99AA5", "#74A9CF"
GROUPS = {  # name -> (coverage metric, interval-score metric, title)
    "q4_iforest": ("q4_coverage_iforest", "interval_score_q4_iforest", "scarcity Q4, Isolation Forest"),
    "q4_knn": ("q4_coverage_knn", "interval_score_q4_knn", "scarcity Q4, kNN"),
    "outlier_lof": ("outlier_coverage_lof", "interval_score_outlier_lof", "outliers, LOF"),
    "outlier_iforest": ("outlier_coverage_iforest", "interval_score_outlier_iforest",
                        "outliers, Isolation Forest"),
    "marginal": ("coverage", "interval_score", "all test points"),
}
COMPACT = ["marginal", "q4_iforest", "outlier_iforest"]


def style():
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 19, "axes.labelsize": 17,
                         "xtick.labelsize": 13.2, "ytick.labelsize": 15, "legend.fontsize": 12.5})


def emphasize(ax):
    for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        if t.get_text() in EMPHASIZED:
            t.set_fontweight("bold")


def scale_exponent(values):
    """Power of ten shown under the dataset name so that cells keep about four digits."""
    m = np.nanmax(np.abs(values))
    if not np.isfinite(m) or m == 0:
        return 0
    e = math.floor(math.log10(m))
    return e - 1 if e >= 2 else (e if m < 0.1 else 0)


def matrix(marks, metric, datasets):
    sub = marks[marks["metric"] == metric]
    shape = (len(METHODS), len(datasets))
    mean, hw = np.full(shape, np.nan), np.full(shape, np.nan)
    mark = np.full(shape, "", dtype=object)
    for _, r in sub.iterrows():
        if r["method"] in METHODS and r["dataset"] in datasets:
            i, j = METHODS.index(r["method"]), datasets.index(r["dataset"])
            mean[i, j], hw[i, j] = r["mean"], r["two_se"]
            mark[i, j] = r["mark"] if isinstance(r["mark"], str) else ""
    return mean, hw, mark


def heatmap_panel(ax, mean, hw, mark, datasets, title, fill, scaled, show_ylabel):
    exps = [scale_exponent(mean[:, j]) if scaled else 0 for j in range(len(datasets))]
    ax.set_xlim(-0.5, len(datasets) - 0.5)
    ax.set_ylim(len(METHODS) - 0.5, -0.5)
    for i in range(len(METHODS)):
        for j in range(len(datasets)):
            mk = mark[i, j]
            if mk in ("meets_target", "best", "not_worse"):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=fill, edgecolor="none"))
            elif mk == "closest_to_target":
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=fill,
                                       hatch="///", linewidth=0))
            if np.isfinite(mean[i, j]):
                f = 10.0 ** -exps[j]
                ax.text(j, i, f"{mean[i, j] * f:.3f}\n({hw[i, j] * f:.3f})", ha="center", va="center",
                        fontsize=11.0, color="black", linespacing=0.95,
                        fontweight="bold" if mk else "normal")
    labels = [d + (f"\n$\\times 10^{{{e}}}$" if e else "") for d, e in zip(datasets, exps)]
    ax.set_xticks(np.arange(len(datasets)))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(METHODS)))
    ax.set_yticklabels(METHODS)
    emphasize(ax)
    ax.set_title(title, fontsize=19, pad=13, fontweight="bold")
    ax.set_xlabel("Datasets", fontsize=17, labelpad=10)
    ax.set_ylabel("Methods" if show_ylabel else "", fontsize=17, labelpad=10)
    ax.set_xticks(np.arange(-0.5, len(datasets), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(METHODS), 1), minor=True)
    ax.grid(which="minor", color="#555555", linestyle="-", linewidth=0.65, alpha=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", which="major", length=0)


def counts(marks, group, datasets):
    cov_m, score_m, _ = GROUPS[group]
    cov = marks[(marks["metric"] == cov_m) & marks["dataset"].isin(datasets)]
    sc = marks[(marks["metric"] == score_m) & marks["dataset"].isin(datasets)]
    meets = cov[cov["mark"] == "meets_target"].groupby("method")["dataset"].apply(set)
    closest = cov[cov["mark"] == "closest_to_target"].groupby("method")["dataset"].apply(set)
    good = sc[sc["mark"].isin(["best", "not_worse"])].groupby("method")["dataset"].apply(set)
    rows = []
    for m in METHODS:
        a, c, g = meets.get(m, set()), closest.get(m, set()), good.get(m, set())
        rows.append({"method": m, "coverage_meets_target": len(a), "coverage_closest_to_target": len(c),
                     "coverage_meets_target_and_score_marked": len(a & g), "score_marked": len(g)})
    return pd.DataFrame(rows)


def bars(ax, c, n, title, legend):
    x = np.arange(len(METHODS))
    colors = [METHOD_COLORS[m] for m in METHODS]
    light, joint, close = (c[k].to_numpy() for k in ["coverage_meets_target",
                                                     "coverage_meets_target_and_score_marked",
                                                     "coverage_closest_to_target"])
    ax.bar(x, light, color=colors, alpha=0.22, edgecolor=colors, linewidth=1.2,
           label="coverage meets target")
    ax.bar(x, close, bottom=light, color="white", edgecolor=colors, hatch="///", linewidth=1.0,
           label="coverage closest to target (none meets it)")
    ax.bar(x, joint, color=colors, alpha=0.9, label="coverage meets target + interval score marked")
    for i, v in enumerate(joint):
        ax.text(i, v + 0.25, f"{int(v)}/{n}", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, rotation=25, ha="right", fontsize=13)
    emphasize(ax)
    ax.set_ylabel("Number of datasets", fontsize=14)
    ax.set_ylim(0, n + 1.5)
    ax.set_title(title, fontsize=17, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.22)
    if legend:
        handles = [Patch(facecolor="#888888", alpha=0.22, edgecolor="#888888"),
                   Patch(facecolor="white", edgecolor="#888888", hatch="///"),
                   Patch(facecolor="#888888", alpha=0.9)]
        return handles, ["coverage meets target", "coverage closest to target (no method meets it)",
                         "coverage meets target + interval score not significantly worse than the best"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-marks", required=True, help="marks_paired.csv from s2_analysis.py -analysis main")
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    style()
    marks = pd.read_csv(a.marks)
    datasets = [d for d in DATASETS if d in set(marks["dataset"])]
    os.makedirs(a.out, exist_ok=True)
    tables = []
    for g, (cov_m, score_m, title) in GROUPS.items():
        fig, axes = plt.subplots(1, 2, figsize=(23.5, 8.0))
        heatmap_panel(axes[0], *matrix(marks, cov_m, datasets), datasets, f"Coverage ({title})",
                      COVERAGE_FILL, False, True)
        heatmap_panel(axes[1], *matrix(marks, score_m, datasets), datasets,
                      f"Interval score ({title})", SCORE_FILL, True, False)
        fig.tight_layout(rect=(0, 0.02, 1, 0.985), w_pad=1.5)
        fig.savefig(os.path.join(a.out, f"p7_heatmap_{g}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

        c = counts(marks, g, datasets)
        c.insert(0, "group", g)
        tables.append(c)
        fig, ax = plt.subplots(figsize=(11.4, 5.4))
        handles, labels = bars(ax, c, len(datasets), f"Coverage and interval score ({title})", True)
        fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08),
                   ncol=1, fontsize=12.5)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"p7_summary_{g}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(COMPACT), figsize=(7.2 * len(COMPACT), 5.6), sharey=True)
    for ax, g in zip(axes, COMPACT):
        t = GROUPS[g][2]
        out = bars(ax, counts(marks, g, datasets), len(datasets), t[0].upper() + t[1:], ax is axes[0])
        if out:
            handles, labels = out
        if ax is not axes[0]:
            ax.set_ylabel("")
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3,
               fontsize=12.5)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "p7_summary_compact.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.concat(tables, ignore_index=True).to_csv(os.path.join(a.out, "p7_summary_counts.csv"), index=False)
    print(f"figures and p7_summary_counts.csv written to {a.out}")


if __name__ == "__main__":
    main()
