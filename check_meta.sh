#!/bin/bash
# Regression check (CICIoT2023 seed 42 must reproduce file_noIAT_noNumber) + MQTT smoke test
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
python baselines.py --data ~/datasets/MQTT-IoT-IDS2020_biflow.parquet --split file \
    --out results/check_mqtt_biflow > check_mqtt.log 2>&1
python baselines.py --split file --drop IAT,Number --out results/check_cic_seed42 > check_cic.log 2>&1
python compare.py results/file_noIAT_noNumber results/check_cic_seed42 > check_compare.log 2>&1
echo DONE >> check_compare.log
