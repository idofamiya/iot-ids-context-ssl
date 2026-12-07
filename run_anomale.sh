#!/bin/bash
# Review step 3: Anomal-E under the published protocol and ours (see prereg_anomale.md).
# Runs results/anomale_<d>_s<seed>/anomale.json; one run at a time (GPU), pinned to cores 14-27 (NUMA node 1).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate torch
cd ~/ciciot2023
SEEDS="42 1 2 3 4"
SAMPLE=${SAMPLE:-1000000}
EPOCHS=${EPOCHS:-4000}
for d in UNSW-NB15 IoT-23; do for s in $SEEDS; do
  out=results/anomale_${d}_s$s
  if [ -f $out/DONE ]; then echo "skip $d $s"; continue; fi
  echo "=== $d seed $s $(date '+%F %T')"
  taskset -c 14-27 python -W ignore anomale.py --data ~/datasets/$d.parquet --sample $SAMPLE --epochs $EPOCHS \
      --seed $s --out $out > logs/anomale_${d}_s$s.log 2>&1 && touch $out/DONE && echo ok || echo FAILED
done; done
python aggregate_anomale.py > compare_anomale.log 2>&1
echo ALLDONE $(date '+%F %T')
