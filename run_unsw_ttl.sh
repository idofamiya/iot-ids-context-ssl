#!/bin/bash
# UNSW-NB15 TTL ablation: uncapped file split (same as section 6.6), 5 seeds.
# Baseline (no drop) = results/meta_UNSW-NB15_file_s<seed>. Runs: results/unsw_<variant>_s<seed>
source ~/miniconda3/etc/profile.d/conda.sh
conda activate iot
cd "$(dirname "$0")"
mkdir -p logs
declare -A DROP=( [noSttl]=sttl [noCtStateTtl]=ct_state_ttl [noSttlCt]=sttl,ct_state_ttl [noTTL]=sttl,dttl,ct_state_ttl )
for v in noSttl noCtStateTtl noSttlCt noTTL; do
  for s in 42 1 2 3 4; do
    echo "=== $v seed $s $(date +%T)"
    python baselines.py --data ~/datasets/UNSW-NB15.parquet --split file --drop ${DROP[$v]} --seed $s \
        --out results/unsw_${v}_s$s > logs/unsw_${v}_s$s.log 2>&1 && echo ok || echo FAILED
  done
done
{
  echo "##### baseline (all features)"; python aggregate.py --out seed_summary_unsw_base.json results/meta_UNSW-NB15_file_s{42,1,2,3,4}
  for v in noSttl noCtStateTtl noSttlCt noTTL; do
    echo "##### $v (drop ${DROP[$v]})"; python aggregate.py --out seed_summary_unsw_$v.json results/unsw_${v}_s{42,1,2,3,4}
  done
} > seeds_unsw_ttl_summary.log 2>&1
echo ALLDONE
