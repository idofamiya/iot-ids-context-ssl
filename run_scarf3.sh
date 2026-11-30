#!/bin/bash
# Step 2 (REPORT 6.13), scarf.py v3 on CICIoT2023, final protocol, 5 seeds, reusing the v1 SCARF encoders.
#  (a) label-fraction-aware budget: neural methods at 1%/10% labels with a pure 15-epoch budget (--min-steps 0)
#      -> results/scarf3ep_cic_s<seed>; sensitivity with a 1000-step floor -> results/scarf3m1k_cic_s<seed>
#      (the 4000-step floor is results/scarf2fix_cic_s<seed>).
#  (b) XGBoost on raw / raw+SCARF embeddings / embeddings only, fixed 100 rounds (as baselines.py)
#      -> results/scarf3xgb_cic_s<seed>.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
pids=()
for s in 42 1 2 3 4; do
  enc=results/scarf_cic_s$s/scarf_encoder.pt
  ( python scarf.py --drop IAT,Number --seed $s --threads 2 --encoder $enc \
        --methods scarf_linear,raw_linear,scarf_ft,mlp_scratch --fractions 0.01,0.1 --patience 0 --min-steps 0 \
        --out results/scarf3ep_cic_s$s > logs/scarf3ep_cic_s$s.log 2>&1 && \
    python scarf.py --drop IAT,Number --seed $s --threads 2 --encoder $enc \
        --methods scarf_linear,raw_linear,scarf_ft,mlp_scratch --fractions 0.01,0.1 --patience 0 --min-steps 1000 \
        --out results/scarf3m1k_cic_s$s > logs/scarf3m1k_cic_s$s.log 2>&1 ) &
  pids+=($!)
  python scarf.py --drop IAT,Number --seed $s --threads 3 --encoder $enc \
      --methods xgb,xgb_scarf,xgb_emb --xgb-early 0 --xgb-max-rounds 100 \
      --out results/scarf3xgb_cic_s$s > logs/scarf3xgb_cic_s$s.log 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait ${pids[$i]} && echo "job $i ok $(date +%T)" || echo "job $i FAILED $(date +%T)"
done
echo ALLDONE
