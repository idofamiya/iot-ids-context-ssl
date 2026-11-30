#!/bin/bash
# Step 5 (REPORT 6.16): cross-dataset transfer on shared-v1 (binary), 5 seeds (3 at a time).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
run() {
  python -W ignore transfer.py --seed $1 --threads ${THREADS:-6} --out results/transfer_s$1 \
      > logs/transfer_s$1.log 2>&1 && echo "seed $1 ok $(date +%T)" || echo "seed $1 FAILED $(date +%T)"
}
for s in 42 1 2; do run $s & done; wait
for s in 3 4; do run $s & done; wait
echo ALLDONE
