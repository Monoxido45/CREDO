"""P20: main-text figure (Section 4.1): where the endpoint generator puts adaptive CREDO on the trade-off.

One point per benchmark against the training-set size, for adaptive CREDO on the two generators of
the paper (inference-time dropout, B = 1000; epoch ensemble, B = 100). Left: mean interval width
relative to CQR's (mean of the per-split ratios, from P10). Right: coverage on the quarter of test
points with the least support under the Isolation Forest score, from the matched comparison; filled
markers meet the 0.9 target under the P19 rule (one-sided one-sample t-test, unadjusted), hollow
markers do not. Bars show 2 x the standard error over the 50 splits.

Inputs are tracked files only: P10/width_vs_n.csv and P19/marks_paired_matched.csv.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/plot_p20_generator.py -out out/figures/tmlr_review/P20
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_results", "tmlr_review")
SMALL = 5000  # the size cut of Section 4.1 (observations)
# generator key in P10, key in P9/P19, label, color, marker, horizontal offset (multiplicative)
GENS = [("dropout", "dropout", "Inference-time dropout", "#009E73", "o", 0.95),
        ("epoch", "epoch", "Epoch ensemble", "#444444", "s", 1.05)]


def load():
    w = pd.read_csv(os.path.join(ROOT, "P10", "width_vs_n.csv")).set_index("dataset")
    m = pd.read_csv(os.path.join(ROOT, "P19", "marks_paired_matched.csv"))
    m = m[(m["metric"] == "q4_coverage_iforest") & (m["method"] == "CREDO (adaptive)")]
    rows = []
    for ds, r in w.iterrows():
        for key, gen, *_ in GENS:
            c = m[(m["dataset"] == ds) & (m["generator"] == gen)]
            assert len(c) == 1, (ds, gen)
            c = c.iloc[0]
            rows.append({"dataset": ds, "generator": key, "n_train": r["n_train"],
                         "ratio": r[f"ratio_cqr_credo_adaptive_{key}"],
                         "ratio_2se": r[f"ratio_cqr_credo_adaptive_{key}_2se"],
                         "q4_cov": c["mean"], "q4_cov_2se": c["two_se"],
                         "meets": c["mark"] == "meets_target"})
    return pd.DataFrame(rows)


def summary(d):
    # the observation count is n_train / 0.56 (56% train split); the cut is on observations
    d = d.assign(small=d["n_train"] / 0.56 < SMALL)
    for key, *_ in GENS:
        g = d[d["generator"] == key]
        for s, lab in [(True, "small"), (False, "large")]:
            h = g[g["small"] == s]
            print(f"{key:8s} {lab}: n={len(h)}, width ratio {h['ratio'].min():.3f}-{h['ratio'].max():.3f}, "
                  f"meets Q4 target on {int(h['meets'].sum())}: {sorted(h.loc[h['meets'], 'dataset'])}")


def plot(d, out):
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.22})
    for key, _, label, color, marker, dx in GENS:
        g = d[d["generator"] == key]
        kw = dict(fmt=marker, ms=7, color=color, mec=color, mew=1.4, elinewidth=1.0, capsize=0, zorder=3)
        ax1.errorbar(g["n_train"] * dx, g["ratio"], yerr=g["ratio_2se"], label=label, **kw)
        for filled in (True, False):
            h = g[g["meets"] == filled]
            ax2.errorbar(h["n_train"] * dx, h["q4_cov"], yerr=h["q4_cov_2se"],
                         mfc=color if filled else "white", **kw)
    for ds, g in d.groupby("dataset"):  # light connector between the two generators of one dataset
        g = g.set_index("generator")
        for ax, col in [(ax1, "ratio"), (ax2, "q4_cov")]:
            ax.plot([g.loc["dropout", "n_train"] * 0.95, g.loc["epoch", "n_train"] * 1.05],
                    [g.loc["dropout", col], g.loc["epoch", col]], color="#bbbbbb", lw=0.8, zorder=1)
    ax1.axhline(1.0, color="#333333", lw=1.0, ls="--", zorder=0)
    ax1.set_ylabel("Width / CQR width")
    ax2.axhline(0.9, color="#333333", lw=1.0, ls="--", zorder=0)
    ax2.set_ylabel("Coverage, least-supported quarter")
    cut = SMALL * 0.56
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlabel(r"$n_{\mathrm{train}}$")
        ax.grid(alpha=0.25)
        ax.axvline(cut, color="#999999", lw=0.8, ls=":", zorder=0)
    ax2.text(cut * 1.04, ax2.get_ylim()[0] + 0.004, "5,000 observations", fontsize=9, color="#666666",
             va="bottom", ha="left")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.subplots_adjust(top=0.86)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "p20_generator_tradeoff.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("written", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    d = load()
    summary(d)
    plot(d, a.out)
