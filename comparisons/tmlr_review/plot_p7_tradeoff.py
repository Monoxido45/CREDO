"""Main-text figure (Section 4.1): coverage and interval score in the least-supported quarter, per dataset.

Top panel: coverage on the quarter of test points with the least support under the Isolation Forest
score, one marker per method and dataset (datasets ordered by size); filled markers meet the 0.9
target under the P5 rule, hollow markers do not. Bottom panel: the interval score on the same points
divided by the best method's on that dataset (1 = best). CREDO is drawn in full color, the baselines
muted; every method keeps its color and marker from the other figures.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/plot_p7_tradeoff.py -marks paper_results/tmlr_review/P5/marks_paired.csv \
      -out out/figures/tmlr_review/P7
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATASETS = ["qsar_fish_toxicity", "concrete", "airfoil", "winered", "communities", "star", "abalone",
            "winewhite", "cycle", "electric", "meps19", "superconductivity", "homes", "protein", "WEC"]
LABELS = {"qsar_fish_toxicity": "qsar"}
# (method, color, marker, emphasized): the submitted figures' colors (Okabe-Ito), one marker each
METHODS = [("CREDO (adaptive)", "#009E73", "o", 2), ("CREDO (fixed)", "#0072B2", "s", 1),
           ("CQR", "#D55E00", "v", 0), ("CQR-r", "#CC79A7", "^", 0),
           ("UACQR-S", "#E69F00", "D", 0), ("UACQR-P", "#56B4E9", "P", 0),
           ("EPICScore", "#6A3D9A", "X", 0)]  # emphasis: 2 adaptive CREDO, 1 fixed CREDO, 0 baselines
COV, SCORE = "q4_coverage_iforest", "interval_score_q4_iforest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-marks", required=True)
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    m = pd.read_csv(a.marks)
    cov = m[m["metric"] == COV].pivot(index="dataset", columns="method", values="mean").loc[DATASETS]
    meets = m[m["metric"] == COV].pivot(index="dataset", columns="method", values="mark").loc[DATASETS] == "meets_target"
    sc = m[m["metric"] == SCORE].pivot(index="dataset", columns="method", values="mean").loc[DATASETS]
    rel = sc.div(sc.min(axis=1), axis=0)

    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 11})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 5.0), sharex=True,
                                   gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.08})
    x = np.arange(len(DATASETS))
    offsets = np.linspace(-0.27, 0.27, len(METHODS))
    for (name, color, marker, emph), dx in zip(METHODS, offsets):
        kw = dict(color=color, marker=marker, linestyle="none", ms=[6.5, 7.5, 9.0][emph],
                  alpha=[0.55, 0.9, 1.0][emph], mec=color, mew=1.4, zorder=2 + emph)
        filled = meets[name].to_numpy()
        ax1.plot(x[filled] + dx, cov[name].to_numpy()[filled], label=name, **kw)
        ax1.plot(x[~filled] + dx, cov[name].to_numpy()[~filled], mfc="white", **kw)
        ax2.plot(x + dx, rel[name].to_numpy(), **kw)
    ax1.axhline(0.9, color="#333333", lw=1.0, ls="--", zorder=1)
    ax1.text(-0.55, 0.9, "target 0.9", va="bottom", ha="left", fontsize=10, color="#333333")
    ax1.set_ylabel("Coverage")
    ax2.axhline(1.0, color="#333333", lw=1.0, ls="--", zorder=1)
    ax2.set_ylabel("Interval score / best")
    for ax in (ax1, ax2):
        ax.grid(axis="y", alpha=0.25)
        for i in range(len(DATASETS) - 1):
            ax.axvline(i + 0.5, color="#dddddd", lw=0.6, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS.get(d, d) for d in DATASETS], rotation=35, ha="right")
    ax2.set_xlim(-0.6, len(DATASETS) - 0.4)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.1)
    ax2.set_xlabel("Datasets, ordered by sample size", labelpad=6)
    fig.subplots_adjust(top=0.92)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "p7_tradeoff_q4_iforest.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("written", path)


if __name__ == "__main__":
    main()
