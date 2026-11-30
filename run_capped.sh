#!/bin/bash
# A: benign-loo (binary) and B: capped file split (all tasks), test cap 0.3, seeds 42 1 2 3 4.
# Runs: results/loo_<d>_s<seed>, results/cap_<d>_s<seed>; summaries: seed_summary_{loo,cap}_<d>.json
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
CAP=0.3
SEEDS="42 1 2 3 4"
extra() { [ "$1" = CICIoT2023 ] && echo "--drop IAT,Number"; }
LOO_DS="CICIoT2023 UNSW-NB15 IoT-23 MQTT-IoT-IDS2020_biflow MQTT-IoT-IDS2020_uniflow"   # BoT-IoT: too few Normal rows
CAP_DS="CICIoT2023 UNSW-NB15 BoT-IoT IoT-23 MQTT-IoT-IDS2020_biflow MQTT-IoT-IDS2020_uniflow"
for d in $LOO_DS; do for s in $SEEDS; do
  echo "=== loo $d seed $s $(date +%T)"
  python baselines.py --data ~/datasets/$d.parquet --split benign-loo --tasks binary --test-cap $CAP \
      --seed $s $(extra $d) --out results/loo_${d}_s$s > logs/loo_${d}_s$s.log 2>&1 && echo ok || echo FAILED
done; done
for d in $CAP_DS; do for s in $SEEDS; do
  echo "=== cap $d seed $s $(date +%T)"
  python baselines.py --data ~/datasets/$d.parquet --split file --test-cap $CAP \
      --seed $s $(extra $d) --out results/cap_${d}_s$s > logs/cap_${d}_s$s.log 2>&1 && echo ok || echo FAILED
done; done
for d in $LOO_DS; do echo "##### loo $d"; python aggregate.py --out seed_summary_loo_$d.json results/loo_${d}_s{42,1,2,3,4}; done > seeds_loo_summary.log 2>&1
for d in $CAP_DS; do echo "##### cap $d"; python aggregate.py --out seed_summary_cap_$d.json results/cap_${d}_s{42,1,2,3,4}; done > seeds_cap_summary.log 2>&1
echo ALLDONE
