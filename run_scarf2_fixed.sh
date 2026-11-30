#!/bin/bash
# Step 1b: fixed training budget (no early stopping; 15 epochs, >= 4000 steps, cosine), both class weightings
# reported (no validation-based selection). Neural methods only. 5 seeds in parallel, 5 threads each.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
pids=()
for s in 42 1 2 3 4; do
  python scarf.py --drop IAT,Number --seed $s --threads 5 --encoder results/scarf_cic_s$s/scarf_encoder.pt \
      --methods scarf_linear,raw_linear,scarf_ft,mlp_scratch --patience 0 \
      --out results/scarf2fix_cic_s$s > logs/scarf2fix_cic_s$s.log 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait ${pids[$i]} && echo "seed index $i ok $(date +%T)" || echo "seed index $i FAILED $(date +%T)"
done
echo ALLDONE
