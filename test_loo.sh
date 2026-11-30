#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
python -m py_compile baselines.py aggregate.py || { echo COMPILE_FAILED; echo DONE; exit 1; }
# 1. MQTT smoke test of benign-loo (fast)
python baselines.py --data ~/datasets/MQTT-IoT-IDS2020_biflow.parquet --split benign-loo --tasks binary \
    --test-cap 0.3 --loo-min-rows 1000 --out results/check_loo_mqtt > check_loo_mqtt.log 2>&1 || echo MQTT_FAILED
# 2. regression: uncapped file split must still reproduce file_noIAT_noNumber
python baselines.py --split file --drop IAT,Number --out results/check_cic_v3 > check_cic_v3.log 2>&1 || echo CIC_FAILED
python compare.py results/file_noIAT_noNumber results/check_cic_v3 > check_compare_v3.log 2>&1
# 3. CICIoT2023 benign-loo, binary
python baselines.py --split benign-loo --tasks binary --test-cap 0.3 --drop IAT,Number \
    --out results/check_loo_cic > check_loo_cic.log 2>&1 || echo CICLOO_FAILED
echo DONE
