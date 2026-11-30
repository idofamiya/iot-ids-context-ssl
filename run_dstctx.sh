cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate torch
echo "start $(date +%H:%M:%S)"
for s in 42 1 2 3 4; do
  taskset -c 14-27 python dstctx_ssl.py --seed $s --set-size 128 --out results/dstctx_s$s > logs/dstctx_s$s.log 2>&1 < /dev/null
  echo "seed $s rc=$? $(date +%H:%M:%S)"
done
echo ALLDONE
