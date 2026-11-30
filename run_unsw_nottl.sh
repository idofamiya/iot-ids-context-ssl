#!/bin/bash
# Rerun of the noTTL variant from run_unsw_ttl.sh (died 2026-11-21 at seed 42), then full summary.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
for s in 42 1 2 3 4; do
  echo "=== noTTL seed $s $(date +%T)"
  rm -rf results/unsw_noTTL_s$s
  python baselines.py --data ~/datasets/UNSW-NB15.parquet --split file --drop sttl,dttl,ct_state_ttl --seed $s \
      --out results/unsw_noTTL_s$s > logs/unsw_noTTL_s$s.log 2>&1 && echo ok || echo FAILED
done
declare -A DROP=( [noSttl]=sttl [noCtStateTtl]=ct_state_ttl [noSttlCt]=sttl,ct_state_ttl [noTTL]=sttl,dttl,ct_state_ttl )
{
  echo "##### baseline (all features)"; python aggregate.py --out seed_summary_unsw_base.json results/meta_UNSW-NB15_file_s{42,1,2,3,4}
  for v in noSttl noCtStateTtl noSttlCt noTTL; do
    echo "##### $v (drop ${DROP[$v]})"; python aggregate.py --out seed_summary_unsw_$v.json results/unsw_${v}_s{42,1,2,3,4}
  done
} > seeds_unsw_ttl_summary.log 2>&1
echo ALLDONE
