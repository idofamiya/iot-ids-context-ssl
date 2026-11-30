#!/bin/bash
# REPORT 6.21: IoT-23 benign LOO with causal per-host context and voting. Usage: ./run_iot23win.sh 42 1 2 3 4
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate iot
echo "start $(date +%T) seeds $* on cores 14-27 extra: $EXTRA"
for s in "$@"; do
  taskset -c 14-27 python -W ignore iot23_window.py --seed $s --threads 14 $EXTRA \
    --out results/iot23win_s$s > logs/iot23win_s$s.log 2>&1
  if [ $? -eq 0 ]; then echo "seed $s ok $(date +%T)"; else echo "seed $s FAILED $(date +%T)"; fi
done
echo ALLDONE $(date +%T)
