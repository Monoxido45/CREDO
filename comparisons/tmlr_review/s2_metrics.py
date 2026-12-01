"""Metrics from the S2 per-point outputs, with the definitions of credo_comparisons.fit_methods.

``pipeline_metrics`` reproduces, for one split, every per-split metric the submitted pipeline
stores (coverage, interval score, width, scarcity-bin coverage for kNN and Isolation Forest, worst
bin, interval-score components, outlier coverage and outlier/inlier width ratio for LOF and
Isolation Forest), for any set of methods stored in the split file.

Validation (from the CREDO directory):
  python comparisons/tmlr_review/s2_metrics.py -npz results/tmlr_review/S2/concrete/split_0_validate.npz \
      -pipeline_raw <dir with the pipeline's results/raw/concrete> -split 0
"""
import argparse
import os
import pickle
import sys

import numpy as np

from credo.utils import (
    average_coverage,
    average_interval_score_loss,
    average_interval_width,
    compute_interval_length,
    coverage_by_score_quantile,
    interval_score_components,
)

ALPHA = 0.1
N_BINS = 4
# the submitted pipeline's 7 methods, in its order, and their keys in the S2 files
PIPELINE_METHODS = [
    ("credo", "credo_fixed_dropout"),
    ("credo_adaptive", "credo_adaptive_dropout"),
    ("cqr", "cqr"),
    ("cqrr", "cqrr"),
    ("uacqrs", "uacqrs_epoch"),
    ("uacqrp", "uacqrp_epoch"),
    ("epic", "epic"),
]
UACQR_KEYS = {"uacqrs_epoch", "uacqrp_epoch", "uacqrs_dropout", "uacqrp_dropout"}


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def interval(d, key):
    return d[f"{key}_lower"], d[f"{key}_upper"]


def pipeline_metrics(d, keys, uacqr_pair=("uacqrs_epoch", "uacqrp_epoch")):
    """Per-split metrics for the methods ``keys``, exactly as fit_methods computes them.

    UACQR intervals can be infinite; as in the pipeline, the marginal metrics of the UACQR
    methods use the test points where both UACQR-S and UACQR-P (of ``uacqr_pair``) are finite,
    while the outlier metrics filter each method separately.
    """
    y = d["y_test"]
    finite = np.ones_like(y, dtype=bool)
    for k in uacqr_pair:
        lo, up = interval(d, k)
        finite &= np.isfinite(lo) & np.isfinite(up)
    all_removed = not finite.any()

    res = {m: [] for m in ["cover", "isl", "length", "smis_components"]}
    scar = {"knn": [], "isolation_forest": []}
    edges = {}
    for s_name, s_key in [("knn", "scarcity_knn"), ("isolation_forest", "scarcity_iforest")]:
        lo, up = interval(d, keys[0])
        _, _, edges[s_name] = coverage_by_score_quantile(up, lo, y, d[s_key], n_bins=N_BINS)
    for k in keys:
        lo, up = interval(d, k)
        if k in UACQR_KEYS:
            lo, up, yy, mask = lo[finite], up[finite], y[finite], finite
        else:
            yy, mask = y, np.ones_like(y, dtype=bool)
        if k in UACQR_KEYS and all_removed:
            res["cover"].append(np.nan); res["isl"].append(np.nan); res["length"].append(np.nan)
            res["smis_components"].append(np.full(3, np.nan))
            for s_name in scar:
                scar[s_name].append(np.full(N_BINS, np.nan))
            continue
        res["cover"].append(average_coverage(up, lo, yy))
        res["isl"].append(average_interval_score_loss(up, lo, yy, ALPHA))
        res["length"].append(average_interval_width(up, lo))
        w, lm, um = interval_score_components(up, lo, yy, ALPHA)
        res["smis_components"].append(np.array([np.nanmean(w), np.nanmean(lm), np.nanmean(um)]))
        for s_name, s_key in [("knn", "scarcity_knn"), ("isolation_forest", "scarcity_iforest")]:
            row, _, _ = coverage_by_score_quantile(up, lo, yy, d[s_key][mask], bin_edges=edges[s_name])
            scar[s_name].append(row)
    out = {m: np.asarray(v, dtype=float) for m, v in res.items()}
    for s_name in scar:
        arr = np.vstack(scar[s_name])
        sfx = "" if s_name == "knn" else "_isolation_forest"
        out[f"scarcity_cover{sfx}"] = arr
        out[f"scarcity_worst_cover{sfx}"] = np.array(
            [np.nan if np.all(np.isnan(r)) else np.nanmin(r) for r in arr])

    for det in ["lof", "isolation_forest"]:
        o_idx, in_idx = d[f"outlier_idx_{det}"], d[f"inlier_idx_{det}"]
        covs, ratios = [], []
        for k in keys:
            lo, up = interval(d, k)
            fin = np.isfinite(lo) & np.isfinite(up)
            oi, ii = o_idx[fin[o_idx]], in_idx[fin[in_idx]]
            if len(oi) == 0:
                covs.append(np.nan); ratios.append(np.nan); continue
            covs.append(average_coverage(up[oi], lo[oi], y[oi]))
            if len(ii) == 0:
                ratios.append(np.nan)
            else:
                ow = np.mean(compute_interval_length(up[oi], lo[oi]))
                iw = np.mean(compute_interval_length(up[ii], lo[ii]))
                ratios.append(ow / iw if iw != 0 else np.nan)
        sfx = "" if det == "lof" else "_isolation_forest"
        out[f"cover_out{sfx}"] = np.asarray(covs)
        out[f"ratio_out{sfx}"] = np.asarray(ratios)
    return out


def subgroup_interval_scores(d, keys, uacqr_pair=("uacqrs_epoch", "uacqrp_epoch")):
    """P7: mean interval score inside the scarce and outlier groups, per method.

    The groups depend on x only, so the restricted average stays a proper score. Conventions of
    ``pipeline_metrics``: scarcity Q4 is the last bin of ``coverage_by_score_quantile``, i.e. the
    test points whose score exceeds the 75% quantile of the score over all test points; for Q4,
    the UACQR methods use the test points where both intervals of ``uacqr_pair`` are finite; for
    the outlier groups, each method uses its own finite points.
    Returns ``{"isl_q4_knn", "isl_q4_iforest", "isl_out_lof", "isl_out_iforest"}`` -> array over keys.
    """
    y = d["y_test"]
    finite = np.ones_like(y, dtype=bool)
    for k in uacqr_pair:
        lo, up = interval(d, k)
        finite &= np.isfinite(lo) & np.isfinite(up)
    q4 = {}
    for s_name, s_key in [("knn", "scarcity_knn"), ("iforest", "scarcity_iforest")]:
        s = np.asarray(d[s_key], dtype=float)
        ok = np.isfinite(s)
        q4[s_name] = ok & (s > np.quantile(s[ok], 0.75))
    out = {f"isl_q4_{s}": [] for s in q4}
    out.update({"isl_out_lof": [], "isl_out_iforest": []})
    for k in keys:
        lo, up = interval(d, k)
        score = interval_score_components(up, lo, y, ALPHA)
        score = score[0] + score[1] + score[2]
        for s_name, grp in q4.items():
            m = grp & finite if k in UACQR_KEYS else grp
            out[f"isl_q4_{s_name}"].append(score[m].mean() if m.any() else np.nan)
        fin = np.isfinite(lo) & np.isfinite(up)
        for det, name in [("lof", "isl_out_lof"), ("isolation_forest", "isl_out_iforest")]:
            o_idx = d[f"outlier_idx_{det}"]
            oi = o_idx[fin[o_idx]]
            out[name].append(score[oi].mean() if len(oi) else np.nan)
    return {m: np.asarray(v, dtype=float) for m, v in out.items()}


RAW_FILES = {  # pipeline raw file stem -> metric name above
    "cover": "cover", "isl": "isl", "length": "length", "smis_components": "smis_components",
    "scarcity_cover": "scarcity_cover", "scarcity_cover_isolation_forest": "scarcity_cover_isolation_forest",
    "scarcity_worst_cover": "scarcity_worst_cover",
    "scarcity_worst_cover_isolation_forest": "scarcity_worst_cover_isolation_forest",
    "cover_out": "cover_out", "cover_out_isolation_forest": "cover_out_isolation_forest",
    "ratio_out": "ratio_out", "ratio_out_isolation_forest": "ratio_out_isolation_forest",
}


def compare_with_pipeline(npz, raw_dir, split):
    d = load(npz)
    ds = os.path.basename(os.path.normpath(raw_dir))
    m = pipeline_metrics(d, [k for _, k in PIPELINE_METHODS])
    names = [n for n, _ in PIPELINE_METHODS]
    worst = 0.0
    for stem, metric in RAW_FILES.items():
        ref = np.asarray(pickle.load(open(os.path.join(raw_dir, f"{ds}_{stem}_qnn_raw.pkl"), "rb")),
                         dtype=float)[split]
        new = m[metric]
        diff = np.abs(new - ref).reshape(len(names), -1).max(axis=1)
        worst = max(worst, np.nanmax(diff[:6]) if stem else 0)
        print(f"{stem:40s}", "  ".join(f"{n}:{x:.2g}" for n, x in zip(names, diff)))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-npz", required=True)
    ap.add_argument("-pipeline_raw", required=True)
    ap.add_argument("-split", type=int, default=0)
    a = ap.parse_args()
    compare_with_pipeline(a.npz, a.pipeline_raw, a.split)
