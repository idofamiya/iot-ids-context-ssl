#!/bin/bash
# Step 4 (REPORT 6.15): multi-flow window models vs per-row XGBoost + probability voting, CICIoT2023,
# W = 1, 10, 100, cap 10k windows per label, 5 seeds (3 at a time).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
run() {
  python -W ignore window.py --drop IAT,Number --seed $1 --threads ${THREADS:-6} --out results/window_cic_s$1 \
      > logs/window_cic_s$1.log 2>&1 && echo "seed $1 ok $(date +%T)" || echo "seed $1 FAILED $(date +%T)"
}
for s in 42 1 2; do run $s & done; wait
for s in 3 4; do run $s & done; wait
echo ALLDONE
