#!/bin/bash
# REPORT 6.19: benign generalisation with windows - leave-one-benign-capture-out, binary, CICIoT2023,
# W = 1, 10, 100, cap 10k windows per label, weighting none/sqrt/bal, 5 seeds.
# Runs ONLY on NUMA node 1 (cores 14-27), seeds one after another: on 2026-11-27 multi-threaded work on
# socket 0 (cores 0-13) was ~20x slower (4-thread XGBoost 264 s vs 13 s on node 1; bench_node.py).
# Usage: ./run_benign.sh [seeds...]   (default 42 1 2 3 4)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
export OMP_WAIT_POLICY=PASSIVE
CORES=${CORES:-14-27}
THREADS=${THREADS:-14}
SEEDS=${@:-42 1 2 3 4}
echo "start $(date +%T) seeds $SEEDS on cores $CORES"
for s in $SEEDS; do
  taskset -c $CORES python -W ignore benign_window.py --seed $s --threads $THREADS --out results/benign_win_s$s \
      > logs/benign_win_s$s.log 2>&1 && echo "seed $s ok $(date +%T)" || echo "seed $s FAILED $(date +%T)"
done
echo ALLDONE
