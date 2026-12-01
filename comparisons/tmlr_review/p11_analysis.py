"""P11: an explicit objective for gamma / gamma(x) and a selection rule on D_tr.

The S2 run (consolidated_run.py) stores per split:
  - grid_lower / grid_upper / grid_names / grid_tau: the intervals of every configuration of the
    appendix:gamma_ablation grid (8 fixed levels, 27 adaptive triples) with the main network;
  - tuning_table: the D_fit/D_tune stage (D_tr only), per configuration the two-fold MIS, coverage
    and coverage on the sparse quarter of D_tune (by CREDO's own kNN radius);
  - tuned_fixed_config / tuned_adaptive_config: the configuration selected by the objective
    (smallest MIS among configurations with sparse-quarter coverage >= 1 - alpha; if none, the
    largest sparse-quarter coverage).

Analyses (-analysis):
  tuned -- the seven main methods plus CREDO tuned (fixed, adaptive): per-split metrics and P5
           marks; the selection table (which configuration, how often, whether the constraint
           was met on D_tune).
  grid  -- every grid configuration on every dataset: means (2 SE) over splits of the P5-P7
           metrics, for the sensitivity analysis on all 15 datasets.
The column ``used_for_defaults`` flags the five datasets of appendix:gamma_ablation, which chose
the defaults, so that the defaults can be read on the other ten.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/p11_analysis.py -analysis tuned -datasets <15> -out paper_results/tmlr_review/P11
  python comparisons/tmlr_review/p11_analysis.py -analysis grid -datasets <15> -out paper_results/tmlr_review/P11
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s2_metrics import load  # noqa: E402
from s2_analysis import (ALPHA, MAIN_METHODS, paired_marks, per_split_metrics, show,  # noqa: E402
                         split_files)

# the five sensitivity datasets of appendix:gamma_ablation (consolidated_run.SENS_DATASETS)
USED_FOR_DEFAULTS = ["airfoil", "concrete", "winered", "winewhite", "meps19"]
DEFAULTS = {"fixed": "fixed_0.2", "adaptive": "adaptive_0.1_0.9_1.0"}
TUNED_METHODS = {**MAIN_METHODS,
                 "CREDO (fixed, tuned)": "credo_tuned_fixed",
                 "CREDO (adaptive, tuned)": "credo_tuned_adaptive"}


def add_grid_keys(d):
    """Expose every grid configuration, and the tuned ones, as interval keys."""
    d = dict(d)
    for j, name in enumerate(str(n) for n in d["grid_names"]):
        d[f"grid_{name}_lower"] = d["grid_lower"][j].astype(float)
        d[f"grid_{name}_upper"] = d["grid_upper"][j].astype(float)
    for kind in ["fixed", "adaptive"]:
        name = str(d[f"tuned_{kind}_config"])
        d[f"credo_tuned_{kind}_lower"] = d[f"grid_{name}_lower"]
        d[f"credo_tuned_{kind}_upper"] = d[f"grid_{name}_upper"]
    return d


def selection(dataset):
    rows = []
    for path in split_files(dataset):
        d = load(path)
        tab = json.loads(str(d["tuning_table"]))
        for kind in ["fixed", "adaptive"]:
            cands = [r for r in tab if r["kind"] == kind]
            rows.append({"dataset": dataset, "split": json.loads(str(d["meta"]))["split"], "kind": kind,
                         "config": str(d[f"tuned_{kind}_config"]),
                         "constraint_met": any(r["sparse_q4_cov"] >= 1 - ALPHA for r in cands)})
    return pd.DataFrame(rows)


def selection_summary(sel):
    out = []
    for (ds, kind), g in sel.groupby(["dataset", "kind"], sort=False):
        counts = g["config"].value_counts()
        out.append({"dataset": ds, "kind": kind, "n_splits": len(g),
                    "used_for_defaults": ds in USED_FOR_DEFAULTS,
                    "share_constraint_met": g["constraint_met"].mean(),
                    "n_distinct_configs": len(counts), "modal_config": counts.index[0],
                    "modal_share": counts.iloc[0] / len(g),
                    "share_default_selected": (g["config"] == DEFAULTS[kind]).mean()})
    return pd.DataFrame(out)


def grid_summary(dataset):
    first = load(split_files(dataset)[0])
    methods = {str(n): f"grid_{n}" for n in first["grid_names"]}
    df = per_split_metrics(dataset, methods, augment=add_grid_keys)
    g = df.groupby(["dataset", "method", "metric"], sort=False)["value"]
    out = pd.DataFrame({"mean": g.mean(), "two_se": 2 * g.std(ddof=1) / np.sqrt(g.count()),
                        "n_splits": g.count()}).reset_index().rename(columns={"method": "config"})
    out["is_default"] = out["config"].isin(DEFAULTS.values())
    return out


def tuned_vs_default(marks):
    """Per dataset and kind: relative MIS change of the tuned variant, and target attainment."""
    rows = []
    for kind in ["fixed", "adaptive"]:
        d, t = f"CREDO ({kind})", f"CREDO ({kind}, tuned)"
        for ds, g in marks.groupby("dataset"):
            g = g.set_index(["metric", "method"])
            rows.append({"dataset": ds, "kind": kind, "used_for_defaults": ds in USED_FOR_DEFAULTS,
                         "mis_rel_change": g.loc[("interval_score", t), "mean"] / g.loc[("interval_score", d), "mean"] - 1,
                         "q4_iforest_default_meets": g.loc[("q4_coverage_iforest", d), "mark"] == "meets_target",
                         "q4_iforest_tuned_meets": g.loc[("q4_coverage_iforest", t), "mark"] == "meets_target"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-analysis", choices=["tuned", "grid"], required=True)
    ap.add_argument("-datasets", nargs="+", required=True)
    ap.add_argument("-out", default=None)
    a = ap.parse_args()
    res = {}
    if a.analysis == "tuned":
        df = pd.concat([per_split_metrics(ds, TUNED_METHODS, augment=add_grid_keys) for ds in a.datasets],
                       ignore_index=True)
        marks = paired_marks(df)
        marks.insert(1, "used_for_defaults", marks["dataset"].isin(USED_FOR_DEFAULTS))
        sel = pd.concat([selection(ds) for ds in a.datasets], ignore_index=True)
        res = {"per_split_metrics_tuned": df, "marks_paired_tuned": marks, "selection_per_split": sel,
               "selection": selection_summary(sel), "tuned_vs_default": tuned_vs_default(marks)}
    else:
        out = pd.concat([grid_summary(ds) for ds in a.datasets], ignore_index=True)
        out.insert(1, "used_for_defaults", out["dataset"].isin(USED_FOR_DEFAULTS))
        res = {"grid_summary": out}
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for k, v in res.items():
            v.to_csv(os.path.join(a.out, f"{k}.csv"), index=False)
    for k, v in res.items():
        if k in ("selection", "marks_paired_tuned"):
            show(k, v)
