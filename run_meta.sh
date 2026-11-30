#!/bin/bash
# seed-42 file-split baselines on the four meta datasets (all meta features, no ablation yet)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
for d in UNSW-NB15 MQTT-IoT-IDS2020_uniflow BoT-IoT IoT-23; do
  echo "=== $d $(date +%T)"
  python baselines.py --data ~/datasets/$d.parquet --split file --out results/meta_${d}_file_s42 \
      > meta_${d}.log 2>&1 && echo ok || echo FAILED
done
echo ALLDONE
