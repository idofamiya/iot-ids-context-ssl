#!/bin/bash
# REPORT 6.20: SSL set encoder on windows (GPU) vs window XGBoost, CICIoT2023.
# MODE=main (8/34-class + binary, file split, labels 1/10/100%) or MODE=loo (benign leave-one-capture-out).
# XGBoost runs on NUMA node 1 only (cores 14-27; socket 0 is ~20x slower for multithreaded work, 6.19).
# Usage: MODE=main ./run_sslwin.sh [seeds...]   (default 42 1 2 3 4); extra args via EXTRA="..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torch
cd "$(dirname "$0")"
mkdir -p logs
export OMP_WAIT_POLICY=PASSIVE
MODE=${MODE:-main}
CORES=${CORES:-14-27}
THREADS=${THREADS:-14}
TAG=${TAG:-sslwin_$MODE}
SEEDS=${@:-42 1 2 3 4}
echo "start $(date +%T) mode $MODE seeds $SEEDS on cores $CORES extra: $EXTRA"
for s in $SEEDS; do
  taskset -c $CORES python -W ignore ssl_window.py --mode $MODE --seed $s --threads $THREADS $EXTRA \
      --out results/${TAG}_s$s > logs/${TAG}_s$s.log 2>&1 && echo "seed $s ok $(date +%T)" || echo "seed $s FAILED $(date +%T)"
done
echo ALLDONE
