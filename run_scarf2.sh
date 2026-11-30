#!/bin/bash
# Step 1 (fair neural training): scarf.py v2 on CICIoT2023, final protocol (file split, -IAT -Number), 5 seeds in
# parallel (5 threads each). Reuses the v1 SCARF encoders (results/scarf_cic_s<seed>/scarf_encoder.pt).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
pids=()
for s in 42 1 2 3 4; do
  python scarf.py --drop IAT,Number --seed $s --threads 5 --encoder results/scarf_cic_s$s/scarf_encoder.pt \
      --out results/scarf2_cic_s$s > logs/scarf2_cic_s$s.log 2>&1 &
  pids+=($!)
  echo "seed $s started pid $! $(date +%T)"
done
for i in "${!pids[@]}"; do
  wait ${pids[$i]} && echo "seed index $i ok $(date +%T)" || echo "seed index $i FAILED $(date +%T)"
done
echo ALLDONE
