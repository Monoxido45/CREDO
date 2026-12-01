#!/bin/bash
# S2 run (f): rerun the submitted gamma and dropout ablations with the S1 fix, using the existing
# scripts unchanged, in a separate working copy (they write to <copy>/results/).
# Resumable: a dataset x study whose summary CSV exists is skipped. Run from the CREDO directory:
#   PYTHON=$PWD/.venv/bin/python bash comparisons/tmlr_review/run_ablations_f.sh results/tmlr_review/S2/ablations/workdir
set -u
WORKDIR="$1"
PYTHON="${PYTHON:-python}"
SRC="$(pwd)"
[ -n "$WORKDIR" ] && [ -d "$SRC/comparisons" ] || { echo "run from the CREDO directory"; exit 1; }
mkdir -p "$WORKDIR"
rsync -a --exclude data --exclude results --exclude .venv --exclude '__pycache__' "$SRC/" "$WORKDIR/"
ln -sfn "$SRC/data" "$WORKDIR/data"
cd "$WORKDIR" || exit 1
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export MPLCONFIGDIR="$PWD/.mpl" PYTHONPATH="$PWD/src"
DATASETS="airfoil concrete winered winewhite meps19"
for ds in $DATASETS; do
  for study in fixed adaptive; do
    if [ -f "results/${ds}_ablation_gamma_${study}_summary/${ds}_ablation_gamma_${study}_summary.csv" ]; then
      echo "gamma $ds $study: done"; continue; fi
    echo "gamma $ds $study: start $(date)"
    "$PYTHON" comparisons/gamma_ablation.py --datasets "$ds" --mode "$study" --n_rep 15 --n_mcmc 1000 --epochs 2000
  done
done
for ds in $DATASETS; do
  for study in fixed adaptive; do
    if [ -f "results/${ds}_ablation_dropout_${study}_summary/${ds}_ablation_dropout_${study}_summary.csv" ]; then
      echo "dropout $ds $study: done"; continue; fi
    echo "dropout $ds $study: start $(date)"
    "$PYTHON" comparisons/dropout_ablation.py --datasets "$ds" --mode "$study" --n_rep 15 --n_mcmc 1000
  done
done
echo "all ablations finished $(date)"
