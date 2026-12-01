"""Figures of Appendices C.5-C.6 from the S2 reruns (f) of the gamma and dropout ablations.

Runs the submitted plotting scripts unchanged (comparisons/plot_gamma_ablation.py and
plot_dropout_ablation.py) on the rerun outputs, with two settings changed from outside: the input
and output directories, and the metric label "SMIS" -> "MIS" (the score has no scaling; P7).

Usage (from the CREDO directory):
  python comparisons/tmlr_review/plot_ablations_f.py -results results/tmlr_review/S2/ablations/workdir/results \
      -out out/figures/tmlr_review/ablations
"""
import argparse
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import plot_dropout_ablation as pd_abl  # noqa: E402
import plot_gamma_ablation as pg_abl  # noqa: E402


def relabel(metrics):
    return [(k, "MIS" if v == "SMIS" else v) for k, v in metrics]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-results", required=True)
    ap.add_argument("-out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for mod in (pg_abl, pd_abl):
        mod.RESULTS_PATH = Path(a.results)
        mod.PLOTS_PATH = Path(a.out)
        mod.METRICS = relabel(mod.METRICS)
    sys.argv = [sys.argv[0]]
    pg_abl.main()
    pd_abl.main()
    # the figure in Appendix C.6: adaptive CREDO, Isolation Forest outliers
    pd_abl.plot_detector(pd_abl.DEFAULT_DATASETS, "isolation_forest", "adaptive")
    print("figures written to", a.out)
