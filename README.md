# CREDO: Epistemic-Aware Conformalized Predictive Envelopes for Regression

Code for the paper. CREDO builds an envelope from sampled predictive-interval endpoints (here,
inference-time dropout draws of a quantile neural network), trims it, optionally with a trimming
level that adapts to local data support, and calibrates it with split conformal prediction.

## Revised version

This version of the code produced every result of the revised paper.

- **Same number of draws at calibration and test.** The submitted experiments computed CREDO's
  calibration envelopes from B = 1000 dropout draws but its test envelopes from 500, because
  `predict` fell back to its default. `CredalCPRegressor.predict` now reuses the B of
  `calibrate`, and the conformal threshold uses the exact order statistic. All results were
  regenerated.
- **One shared run for all methods.** `comparisons/tmlr_review/consolidated_run.py` fits one
  network per split, computes each endpoint generator once (B = 1000 dropout draws; the 100 epoch
  states used by UACQR), and runs every method on it, including CREDO and UACQR-S/P on both
  generators (the matched comparison of Section 4.1).

## Installation

Python 3.12 (see `.python-version`) and [Poetry](https://python-poetry.org):

```bash
poetry install
```

All commands below are run from this directory (with `poetry run` or inside `poetry shell`).

## Data

```bash
bash data/data_scripts/download_data.sh
```

downloads and processes the public datasets into `data/<dataset>.csv`. Four datasets need their raw
files placed by hand before processing:

| Dataset | Raw file | Source |
|---|---|---|
| meps19 | `data/raw/meps/meps_19_reg.csv` | Medical Expenditure Panel Survey, panel 19 |
| star | `data/raw/star/STAR.csv` | Tennessee STAR study |
| homes | `data/raw/homes/kc_house_data.csv` | King County house sales (Kaggle) |
| WEC | `data/raw/WEC/WEC_Perth_49.csv`, `data/raw/WEC/WEC_Sydney_49.csv` | UCI, Large-scale Wave Energy Farm |

## Layout

| Path | Content |
|---|---|
| `src/credo/` | The method: `credal_cp.py` (envelope, trimming, conformal calibration, width decomposition), `epistemic_models.py` (quantile network with inference-time dropout, BART, GP backends), `utils.py` |
| `comparisons/` | Baselines (CQR, CQR-r, UACQR-S/P, EPICScore), outlier detectors, and the submitted pipeline |
| `comparisons/tmlr_review/` | The runs and analyses of the revised paper (below) |
| `experiments/` | Toy examples and illustrations on simulated data |
| `paper_results/` | Summary tables and figures: `tables/`, `figures/` (submitted version), `tmlr_review/` (revised version, one folder per analysis) |

## Reproducing the revised paper

**1. Main run** (all 15 datasets × 50 splits; writes per-point outputs to
`results/tmlr_review/S2/<dataset>/split_<i>.npz`, which are not included because of their size):

```bash
N_PARALLEL=5 bash comparisons/tmlr_review/run_s2.sh
# or one dataset and some splits:
python comparisons/tmlr_review/consolidated_run.py -dataset concrete -splits 0 1 2
```

**2. Metrics and marks** (`s2_metrics.py`, `s2_analysis.py`, then `p19_marks.py`, which writes the
paired-test marks used in every table and figure to `paper_results/tmlr_review/P19/`).

**3. Tables and figures** from the summaries in `paper_results/tmlr_review/` (each script's
docstring gives its exact command):

| Paper | Script |
|---|---|
| Figure 2 | `plot_scheme.py` |
| Figure 4; Figures 7–11 (heatmaps) | `plot_p7_tradeoff.py`, `plot_p7_candidates.py` (with `-marks paper_results/tmlr_review/P19/marks_paired.csv`) |
| Figure 5 | `plot_p20_generator.py` |
| Figures 6 and 12; Table 9 | `decomp_boxplots.py`; `make_share_table.py` |
| Tables 1, 3–8, 10, 12, 13 | `make_tex_tables.py` |
| Appendix C.5 (selection of the trimming constants on the training data), Table 10 | `consolidated_run.py` (tuning stage), `p11_analysis.py` |
| Appendix C.5–C.6, Figures 14–16 (sensitivity to γ and to the dropout rate) | `run_ablations_f.sh`, `plot_ablations_f.py`; dropout rate chosen on the training data: `p15_*.py` |
| Appendix C.7, Table 11 and Figure 17 (training-set size) | `p10_training_size.py`, `p10_analysis.py` |
| Appendix C.8, Tables 12–13 (cost, number of draws) | `p12_timing.py`, `p12_analysis.py` |
| Appendix C.9, Table 14 (adaptive vs. fixed trimming) | `p16_adaptive_vs_fixed.py` |
| Calibration/test draw check (1000 vs. 500) | `s1_coverage_diagnostic.py` |

The scripts in `comparisons/tmlr_review/` are named after the analysis they belong to (`p10_…`,
`p12_…`); their outputs in `paper_results/tmlr_review/` use the same names.

## Using CREDO

```python
from credo.credal_cp import CredalCPRegressor
```

See `experiments/credo_versus_cqr.py` for a self-contained example on simulated data, and
`comparisons/tmlr_review/consolidated_run.py` for the configuration used in the paper
(fixed trimming γ = 0.2; adaptive trimming with γ_min = 0.1, γ_max = 0.9, τ_γ = 1; dropout
rate 0.1; B = 1000 draws).
