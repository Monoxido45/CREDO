#!/bin/bash
# S2 consolidated run: all 15 datasets x 50 splits, N_PARALLEL datasets at a time.
# Resumable: finished splits are skipped. Run from the CREDO directory.
#   PYTHON=.venv/bin/python N_PARALLEL=5 bash comparisons/tmlr_review/run_s2.sh
PYTHON=${PYTHON:-python}
N_PARALLEL=${N_PARALLEL:-5}
LOG_DIR=results/tmlr_review/S2/logs
mkdir -p "$LOG_DIR"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAX_THREADS=4 NUMEXPR_NUM_THREADS=4
export MPLCONFIGDIR="${MPLCONFIGDIR:-results/tmlr_review/S2/.mpl}"
# most expensive first
DATASETS="protein WEC superconductivity cycle electric homes meps19 winewhite abalone airfoil star communities winered concrete qsar_fish_toxicity"
export PYTHON LOG_DIR
echo $DATASETS | tr ' ' '\n' | xargs -P "$N_PARALLEL" -I{} bash -c \
  '"$PYTHON" comparisons/tmlr_review/consolidated_run.py -dataset {} >> "$LOG_DIR/{}.log" 2>&1; echo "{} exit=$?"'
