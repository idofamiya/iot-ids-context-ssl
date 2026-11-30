#!/bin/bash
# SCARF on CICIoT2023, final protocol (file split, -IAT -Number), 5 seeds. Paired with results/final_seed<s>.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
for s in 42 1 2 3 4; do
  echo "=== CICIoT2023 seed $s $(date +%T)"
  python scarf.py --drop IAT,Number --seed $s --threads 28 --out results/scarf_cic_s$s > logs/scarf_cic_s$s.log 2>&1 \
      && echo ok || echo FAILED
done
echo ALLDONE
