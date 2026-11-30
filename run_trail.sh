#!/bin/bash
# Step 7 (REPORT 6.18): causal trailing context windows (t-D, t] on BoT-IoT, same seeds / sampling /
# split as 6.17 (run_mixed.sh), 5 seeds (3 at a time).
# Start detached: nohup setsid ./run_trail.sh > logs/run_trail.out 2>&1 < /dev/null &
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
run() {
  python -W ignore mixed_window.py --mode trailing --seed $1 --threads ${THREADS:-8} --out results/trail_bot_s$1 \
      > logs/trail_bot_s$1.log 2>&1 && echo "seed $1 ok $(date +%T)" || echo "seed $1 FAILED $(date +%T)"
}
for s in 42 1 2; do run $s & done; wait
for s in 3 4; do run $s & done; wait
python aggregate_mixed.py trail_bot mixed_bot > compare_trail.log 2>&1
echo ALLDONE
