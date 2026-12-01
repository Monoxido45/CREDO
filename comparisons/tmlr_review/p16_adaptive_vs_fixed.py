"""P16: does support-aware trimming help beyond a different overall trimming level?

Adaptive CREDO uses gamma(x) = 0.9 - 0.8 * sigmoid(sc(x)), which is 0.5 at the median reference
kNN distance and about 0.315 at its 95th percentile, while fixed CREDO uses gamma = 0.2. The main
comparison therefore changes both the dependence on support and the overall amount of trimming.
This script separates the two, on the stored S2 outputs (dropout draws, same splits and draws for
every configuration; no new fits):

  frontier -- for each dataset, the fixed-gamma curve over the P11 grid
              gamma in {0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75}: mean over the 50 splits of
              the Q4 coverage (Isolation Forest score), interval score (all points and Q4), width,
              and Q1 coverage. Adaptive CREDO (default constants) is compared with this curve,
              interpolated linearly in the order of gamma, in two ways: at its own Q4 coverage
              (MIS, Q4 MIS and width ratios; only where some fixed gamma reaches that coverage) and
              at its own MIS (Q4 coverage gain). 95% intervals: percentile bootstrap over splits
              (the same resampled splits for every configuration).
  default  -- adaptive CREDO against fixed CREDO with the default gamma = 0.2: paired differences
              across splits, two-sided paired t-test, Holm across datasets.
  tuned    -- fixed and adaptive CREDO each selected on D_tr by the objective of Section 2.2
              (P11: smallest interval score with Q4 coverage >= 0.9 on D_tune): paired differences
              adaptive - fixed across splits, mean and 2 SE, two-sided paired t-test, Holm across
              datasets.
  gamma    -- the distribution of gamma(x) over the test points of adaptive CREDO.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p16_adaptive_vs_fixed.py -datasets <15> \
      -out paper_results/tmlr_review/P16 -tex out/tables/tmlr_review/adaptive_vs_fixed.tex
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s2_analysis import all_metrics, holm, split_files  # noqa: E402
from s2_metrics import load  # noqa: E402
from p11_analysis import add_grid_keys  # noqa: E402

FIXED = [0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75]
FIXED_KEYS = {g: f"grid_fixed_{g}" for g in FIXED}
ADAPTIVE_KEY = "grid_adaptive_0.1_0.9_1.0"  # the default; the grid stores float32 copies
TUNED_KEYS = {"fixed": "credo_tuned_fixed", "adaptive": "credo_tuned_adaptive"}
METRICS = ["q4_cov", "q1_cov", "q4_cov_knn", "mis", "mis_q4", "width"]
N_BOOT = 2000
LEVEL = 0.05

DISPLAY = {"qsar_fish_toxicity": "qsar fish toxicity", "superconductivity": "superconductivity"}
N_ROWS = {"qsar_fish_toxicity": 908, "concrete": 1030, "airfoil": 1503, "winered": 1599,
          "communities": 1994, "star": 2161, "abalone": 4177, "winewhite": 4898, "cycle": 9568,
          "electric": 10000, "meps19": 15785, "superconductivity": 21263, "homes": 21613,
          "protein": 45730, "WEC": 54007}


def split_metrics(dataset):
    """Per split: the metrics of every fixed gamma, adaptive CREDO and the two tuned variants."""
    keys = list(FIXED_KEYS.values()) + [ADAPTIVE_KEY] + list(TUNED_KEYS.values())
    rows, gam = [], []
    for path in split_files(dataset):
        i = int(os.path.basename(path)[6:-4])
        d = add_grid_keys(load(path))
        # the grid's default configurations are the main-comparison intervals (stored as float32)
        for g, k in [("fixed_0.2", "credo_fixed_dropout"), ("adaptive_0.1_0.9_1.0", "credo_adaptive_dropout")]:
            for side in ["lower", "upper"]:
                ref = d[f"{k}_{side}"].astype(float)
                assert np.max(np.abs(d[f"grid_{g}_{side}"] - ref)) <= 1e-6 * np.max(np.abs(ref))
        m = all_metrics(d, keys)
        for j, k in enumerate(keys):
            rows.append({"dataset": dataset, "split": i, "key": k,
                         "q4_cov": m["scarcity_cover_isolation_forest"][j, -1],
                         "q1_cov": m["scarcity_cover_isolation_forest"][j, 0],
                         "q4_cov_knn": m["scarcity_cover"][j, -1],
                         "mis": m["isl"][j], "mis_q4": m["isl_q4_iforest"][j],
                         "width": m["length"][j]})
        gx = np.asarray(d["credo_adaptive_dropout_gamma"], dtype=float)
        s = np.asarray(d["scarcity_iforest"], dtype=float)
        q4 = s > np.quantile(s, 0.75)
        gam.append({"dataset": dataset, "split": i, "gamma_mean": gx.mean(),
                    "gamma_median": np.median(gx), "gamma_mean_q4": gx[q4].mean(),
                    "gamma_mean_q1": gx[s <= np.quantile(s, 0.25)].mean(),
                    "share_below_0.2": np.mean(gx < 0.2)})
    return pd.DataFrame(rows), pd.DataFrame(gam)


def interpolate(curve, col, target):
    """Fixed-gamma values (all METRICS) where the fixed curve's ``col`` equals ``target``.

    ``curve``: rows in increasing gamma, columns METRICS (means over splits). The interpolation is
    linear between the first pair of consecutive gammas whose ``col`` values bracket the target.
    Returns (values, status): "inside"; "above" (target above every fixed value: the row with the
    largest value is returned); "below" (target below every fixed value: the row with the
    smallest value is returned).
    """
    c = curve[col].to_numpy()
    if target > c.max():
        return curve.iloc[int(np.argmax(c))], "above"
    if target < c.min():
        return curve.iloc[int(np.argmin(c))], "below"
    for a in range(len(c) - 1):
        lo, hi = sorted((c[a], c[a + 1]))
        if lo <= target <= hi:
            w = 0.0 if c[a + 1] == c[a] else (target - c[a]) / (c[a + 1] - c[a])
            return curve.iloc[a] * (1 - w) + curve.iloc[a + 1] * w, "inside"
    raise RuntimeError("no bracket")  # unreachable: c.min() <= target <= c.max()


def frontier_stats(df):
    """Adaptive CREDO against the fixed-gamma curve, at the same Q4 coverage and at the same MIS.

    Same Q4 coverage: ratios adaptive / fixed of MIS, Q4 MIS and width, and the Q1 coverage
    difference; reported only when some fixed gamma reaches the adaptive Q4 coverage
    (status_cov "inside"; "above" means no fixed gamma covers Q4 as much).
    Same MIS: the Q4 coverage gain adaptive - fixed; status_mis "below" means adaptive MIS is
    below every fixed gamma's, and the gain is then against the fixed gamma with the lowest MIS
    (which adaptive CREDO then dominates whenever the gain is positive).
    """
    piv = {m: df.pivot(index="split", columns="key", values=m) for m in METRICS}
    splits = piv["mis"].index.to_numpy()

    def one(idx):
        mean = {m: piv[m].loc[idx].mean() for m in METRICS}
        curve = pd.DataFrame({m: [mean[m][FIXED_KEYS[g]] for g in FIXED] for m in METRICS})
        ad = {m: mean[m][ADAPTIVE_KEY] for m in METRICS}
        fc, status_cov = interpolate(curve, "q4_cov", ad["q4_cov"])
        fm, status_mis = interpolate(curve, "mis", ad["mis"])
        return {"adaptive_q4_cov": ad["q4_cov"], "adaptive_mis": ad["mis"],
                "status_cov": status_cov, "status_mis": status_mis,
                "mis_ratio": ad["mis"] / fc["mis"], "mis_q4_ratio": ad["mis_q4"] / fc["mis_q4"],
                "width_ratio": ad["width"] / fc["width"], "q1_cov_diff": ad["q1_cov"] - fc["q1_cov"],
                "q4_cov_knn_diff": ad["q4_cov_knn"] - fc["q4_cov_knn"],
                "q4_cov_gain": ad["q4_cov"] - fm["q4_cov"], "q1_cov_diff_at_mis": ad["q1_cov"] - fm["q1_cov"],
                "q4_cov_knn_gain": ad["q4_cov_knn"] - fm["q4_cov_knn"],
                "fixed_curve_q4_monotone": bool(np.all(np.diff(curve["q4_cov"].to_numpy()) <= 1e-12)),
                "fixed_curve_mis_monotone": bool(np.all(np.diff(curve["mis"].to_numpy()) <= 1e-12))}

    point = one(splits)
    rng = np.random.default_rng(16)
    boot = [one(rng.choice(splits, size=len(splits), replace=True)) for _ in range(N_BOOT)]
    out = dict(point)
    inside = [b for b in boot if b["status_cov"] == "inside"]
    out["boot_share_cov_inside"] = len(inside) / N_BOOT
    for k in ["mis_ratio", "mis_q4_ratio", "width_ratio", "q1_cov_diff"]:
        v = np.array([b[k] for b in inside]) if inside else np.array([np.nan])
        out[f"{k}_lo"], out[f"{k}_hi"] = np.quantile(v, [0.025, 0.975])
    for k in ["q4_cov_gain", "q1_cov_diff_at_mis", "q4_cov_knn_gain"]:
        v = np.array([b[k] for b in boot])
        out[f"{k}_lo"], out[f"{k}_hi"] = np.quantile(v, [0.025, 0.975])
    return out


def paired_stats(df, a_key, f_key, prefix):
    """Paired differences ``a_key`` - ``f_key`` across splits, per metric (columns ``prefix_*``)."""
    out = {}
    for m in ["q4_cov", "q1_cov", "mis", "mis_q4", "width"]:
        p = df.pivot(index="split", columns="key", values=m)
        a, f = p[a_key], p[f_key]
        diff = a - f if m.endswith("cov") else a / f - 1  # coverage: difference; scores: relative
        dd = (a - f).to_numpy()
        out[f"{prefix}_{m}_adaptive"] = a.mean()
        out[f"{prefix}_{m}_fixed"] = f.mean()
        out[f"{prefix}_{m}_diff"] = diff.mean() if m.endswith("cov") else a.mean() / f.mean() - 1
        out[f"{prefix}_{m}_2se"] = 2 * diff.std(ddof=1) / np.sqrt(len(diff))
        out[f"{prefix}_{m}_p"] = stats.ttest_1samp(dd, 0.0).pvalue if np.any(dd != 0) else 1.0
    return out


def signed(x, digits):
    """A signed number for LaTeX text: $-$ for minus, no sign when it rounds to zero."""
    t = f"{abs(x):.{digits}f}"
    if float(t) == 0:
        return t
    return ("$-$" if x < 0 else "$+$") + t


def tex_table(res):
    def pct(r, prefix):
        t = signed(100 * r[prefix + "_mis_diff"], 1) + "\\%"
        return f"\\textbf{{{t}}}" if r[prefix + "_mis_holm"] < LEVEL else t

    def cov(r, prefix):
        t = signed(r[prefix + "_q4_cov_diff"], 3)
        return f"\\textbf{{{t}}}" if r[prefix + "_q4_cov_holm"] < LEVEL else t

    lines = ["% generated by CREDO/comparisons/tmlr_review/p16_adaptive_vs_fixed.py -- do not edit",
             r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Mean $\gamma(x)$} & \multicolumn{2}{c}{Against $\gamma=0.2$} & "
             r"\multicolumn{2}{c}{Against the fixed-$\gamma$ curve} & "
             r"\multicolumn{2}{c}{Both selected on $D_{\mathrm{tr}}$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"Dataset ($n$) & All & Q4 & MIS & Q4 cov. & MIS ratio, same Q4 cov. & Q4 cov.\ gain, same MIS "
             r"& MIS & Q4 cov. \\",
             r"\midrule"]
    for _, r in res.iterrows():
        name = DISPLAY.get(r["dataset"], r["dataset"]) + f" ({N_ROWS[r['dataset']]:,})".replace(",", "{,}")
        if r["status_cov"] == "inside":
            ratio = f"{r['mis_ratio']:.3f} [{r['mis_ratio_lo']:.3f}, {r['mis_ratio_hi']:.3f}]"
        else:
            ratio = "---$^\\dagger$"
        gmark = "$^\\ddagger$" if r["status_mis"] == "below" else ""
        gain = (f"{signed(r['q4_cov_gain'], 3)} [{signed(r['q4_cov_gain_lo'], 3)}, "
                f"{signed(r['q4_cov_gain_hi'], 3)}]{gmark}")
        lines.append(f"{name} & {r['gamma_mean']:.2f} & {r['gamma_mean_q4']:.2f} & {pct(r, 'default')} & "
                     f"{cov(r, 'default')} & {ratio} & {gain} & {pct(r, 'tuned')} & {cov(r, 'tuned')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-datasets", nargs="+", required=True)
    ap.add_argument("-out", required=True)
    ap.add_argument("-tex", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, per_split, gammas = [], [], []
    for ds in a.datasets:
        df, gam = split_metrics(ds)
        per_split.append(df)
        gammas.append(gam)
        r = {"dataset": ds, **frontier_stats(df),
             **paired_stats(df, ADAPTIVE_KEY, FIXED_KEYS[0.2], "default"),
             **paired_stats(df, TUNED_KEYS["adaptive"], TUNED_KEYS["fixed"], "tuned")}
        r.update(gam.drop(columns=["dataset", "split"]).mean().to_dict())
        rows.append(r)
        print(ds, "done", flush=True)
    res = pd.DataFrame(rows)
    for prefix in ["default", "tuned"]:
        for m in ["mis", "mis_q4", "q4_cov", "q1_cov"]:
            res[f"{prefix}_{m}_holm"] = holm(res[f"{prefix}_{m}_p"].to_numpy())
    pd.concat(per_split).to_csv(os.path.join(a.out, "per_split_metrics.csv"), index=False)
    pd.concat(gammas).to_csv(os.path.join(a.out, "gamma_per_split.csv"), index=False)
    res.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    # the fixed-gamma curves (means over splits), for the notes
    allm = pd.concat(per_split)
    curves = allm.groupby(["dataset", "key"])[METRICS].mean().reset_index()
    curves.to_csv(os.path.join(a.out, "curves.csv"), index=False)
    if a.tex:
        with open(a.tex, "w") as f:
            f.write(tex_table(res))
    print(res[["dataset", "status_cov", "mis_ratio", "mis_ratio_lo", "mis_ratio_hi", "mis_q4_ratio",
               "width_ratio", "q1_cov_diff", "boot_share_cov_inside", "status_mis", "q4_cov_gain",
               "q4_cov_gain_lo", "q4_cov_gain_hi", "q1_cov_diff_at_mis", "q4_cov_knn_gain"]].round(3).to_string())
    print(res[["dataset", "default_mis_diff", "default_mis_holm", "default_q4_cov_diff", "default_q4_cov_holm",
               "default_q1_cov_diff"]].round(4).to_string())
    print(res[["dataset", "tuned_mis_diff", "tuned_mis_holm", "tuned_mis_q4_diff", "tuned_mis_q4_holm",
               "tuned_q4_cov_diff", "tuned_q4_cov_holm", "tuned_q1_cov_diff", "gamma_mean", "gamma_mean_q4",
               "gamma_mean_q1", "share_below_0.2", "fixed_curve_q4_monotone",
               "fixed_curve_mis_monotone"]].round(3).to_string())


if __name__ == "__main__":
    main()
