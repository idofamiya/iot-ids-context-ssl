#!/bin/bash
# REPORT 6.23: wait for the 6.22 drop-block chain, then run anomaly_window.py for 5 seeds on cores 14-27.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torch
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
echo "waiting for 6.22 since $(date +%T)"
until grep -q ALLDONE logs/run_sslwin_dropblock.out 2>/dev/null && ! pgrep -f ssl_window.py >/dev/null; do sleep 60; done
echo "start $(date +%T)"
for s in ${@:-42 1 2 3 4}; do
  taskset -c 14-27 python -W ignore anomaly_window.py --seed $s --threads 14 --out results/anomwin_s$s \
      > logs/anomwin_s$s.log 2>&1 && echo "seed $s ok $(date +%T)" || echo "seed $s FAILED $(date +%T)"
done
echo ALLDONE
