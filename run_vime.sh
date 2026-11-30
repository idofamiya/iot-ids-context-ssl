#!/bin/bash
# Step 3 (REPORT 6.14): VIME-style masked-feature pretraining (scarf.py --ssl vime; mask 0.3, alpha 2, 20 epochs),
# same encoder/downstream protocol as SCARF fixed budget (REPORT 6.12: 15 epochs, >= 4000 steps, no early
# stopping). Method names keep the scarf_ prefix (= VIME encoder here). At most 3 seeds at a time (memory).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
run() {
  python scarf.py --ssl vime --drop IAT,Number --seed $1 --threads ${THREADS:-3} \
      --methods scarf_linear,scarf_ft --patience 0 \
      --out results/vime_cic_s$1 > logs/vime_cic_s$1.log 2>&1 && echo "seed $1 ok $(date +%T)" || echo "seed $1 FAILED $(date +%T)"
}
for s in 42 1 2; do run $s & done; wait
for s in 3 4; do run $s & done; wait
echo ALLDONE
