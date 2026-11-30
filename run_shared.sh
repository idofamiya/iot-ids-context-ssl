#!/bin/bash
# shared-v1 feature set: build the remaining Parquets, then 5-seed file-split baselines (same protocol as section 6.6).
# Reference (full features): results/meta_<d>_file_s<seed>.  Runs: results/shared_<d>_s<seed>
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
python build_shared.py --datasets BoT-IoT,IoT-23 > logs/build_shared.log 2>&1 && echo "build ok $(date +%T)" || { echo "build FAILED"; exit 1; }
DS="UNSW-NB15 BoT-IoT IoT-23 MQTT-IoT-IDS2020_biflow"
for d in $DS; do
  for s in 42 1 2 3 4; do
    echo "=== $d seed $s $(date +%T)"
    python baselines.py --data ~/datasets/shared/$d.parquet --split file --seed $s \
        --out results/shared_${d}_s$s > logs/shared_${d}_s$s.log 2>&1 && echo ok || echo FAILED
  done
done
{
  for d in $DS; do
    echo "##### $d shared-v1"; python aggregate.py --out seed_summary_shared_$d.json results/shared_${d}_s{42,1,2,3,4}
  done
} > seeds_shared_summary.log 2>&1
echo ALLDONE
