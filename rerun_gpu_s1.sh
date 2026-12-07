#!/bin/bash
# Seed 1 GPU job crashed (TabPFN context 10,001 > 10,000 rows; fixed in tuned_baselines.py). Re-run it after
# run_tuned.sh has finished (so two GPU jobs never share the GP100), then re-aggregate.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tab
cd ~/ciciot2023
until grep -q ALLDONE logs/run_tuned.out; do sleep 120; done
mv logs/tuned_gpu_s1.log logs/tuned_gpu_s1_crashed.log
mv results/tuned_gpu_s1 results/tuned_gpu_s1_crashed
echo "=== seed 1 gpu rerun start $(date '+%F %T')"
taskset -c 12-13 python tuned_baselines.py --seed 1 --threads 2 --models ft,tabpfn \
    --out results/tuned_gpu_s1 > logs/tuned_gpu_s1.log 2>&1
echo "    gpu s1 done $(date '+%F %T') exit $?"
python aggregate_tuned.py > logs/compare_tuned.log 2>&1
echo "RERUNDONE $(date '+%F %T')"
