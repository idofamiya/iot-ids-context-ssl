#!/bin/bash
# Step 5 (REPORT 6.27): per seed, the CPU job (tuned GBDTs, cores 14-27) and the GPU job (FT-Transformer + TabPFN-2,
# cores 12-13) run in parallel; seeds one after another.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tab
cd ~/ciciot2023
mkdir -p logs
for s in 42 1 2 3 4; do
  echo "=== seed $s start $(date '+%F %T')"
  taskset -c 14-27 python tuned_baselines.py --seed $s --threads 14 --models xgb-default,xgb-tuned,lgbm-tuned,cat-tuned \
      --out results/tuned_cpu_s$s > logs/tuned_cpu_s$s.log 2>&1 &
  c=$!
  taskset -c 12-13 python tuned_baselines.py --seed $s --threads 2 --models ft,tabpfn \
      --out results/tuned_gpu_s$s > logs/tuned_gpu_s$s.log 2>&1 &
  g=$!
  wait $c; ec=$?; echo "    cpu done $(date '+%F %T') exit $ec"
  wait $g; eg=$?; echo "    gpu done $(date '+%F %T') exit $eg"
done
python aggregate_tuned.py > logs/compare_tuned.log 2>&1
echo "ALLDONE $(date '+%F %T')"
