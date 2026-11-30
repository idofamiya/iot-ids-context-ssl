#!/bin/bash
# 5-seed file-split baselines on the meta datasets (seed 42 already in results/meta_<d>_file_s42)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
# MQTT biflow seed 42 was run as the smoke test
[ -e results/meta_MQTT-IoT-IDS2020_biflow_file_s42 ] || ln -s check_mqtt_biflow results/meta_MQTT-IoT-IDS2020_biflow_file_s42
DS="UNSW-NB15 BoT-IoT IoT-23 MQTT-IoT-IDS2020_biflow MQTT-IoT-IDS2020_uniflow"
for d in $DS; do
  for s in 1 2 3 4; do
    echo "=== $d seed $s $(date +%T)"
    python baselines.py --data ~/datasets/$d.parquet --split file --seed $s \
        --out results/meta_${d}_file_s$s > meta_${d}_s$s.log 2>&1 && echo ok || echo FAILED
  done
done
for d in $DS; do
  echo "##### $d"
  python aggregate.py --out seed_summary_$d.json results/meta_${d}_file_s{42,1,2,3,4}
done > seeds_meta_summary.log 2>&1
echo ALLDONE
