#!/bin/bash
# Step 6 (REPORT 6.17): mixed time-slice / per-host context windows on BoT-IoT, per-flow labels,
# 5 seeds (3 at a time). Start detached: nohup setsid ./run_mixed.sh > logs/run_mixed.out 2>&1 &
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
run() {
  python -W ignore mixed_window.py --seed $1 --threads ${THREADS:-8} --out results/mixed_bot_s$1 \
      > logs/mixed_bot_s$1.log 2>&1 && echo "seed $1 ok $(date +%T)" || echo "seed $1 FAILED $(date +%T)"
}
for s in 42 1 2; do run $s & done; wait
for s in 3 4; do run $s & done; wait
echo ALLDONE
