#!/bin/bash
# REPORT 6.26: CIC IoT-DIAD 2024, analyses B (diad_leak.py) and A (diad_window.py), 5 seeds. Pre-registration: prereg_diad.md
cd ~/ciciot2023
PY=~/miniconda3/envs/torch/bin/python
for s in 42 1 2 3 4; do
  echo "=== seed $s leak $(date '+%F %T')"
  taskset -c 14-27 $PY diad_leak.py --seed $s --threads 14 --out results/diadleak_s$s > logs/diadleak_s$s.log 2>&1
  echo "=== seed $s window $(date '+%F %T')"
  taskset -c 14-27 $PY diad_window.py --seed $s --threads 14 --out results/diadwin_s$s > logs/diadwin_s$s.log 2>&1
  echo "=== seed $s done $(date '+%F %T') exit $?"
done
echo "ALLDONE $(date '+%F %T')"
