#!/bin/bash
# Wait for the orphaned main seed-2 run (PID 54297) to exit, verify it, then continue the 6.20 chain.
cd "$(dirname "$0")"
PID=54297
echo "waiter start $(date +%T), waiting for seed 2 (pid $PID)"
while kill -0 $PID 2>/dev/null; do sleep 30; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate iot
NW=$(python -c "import json;print(sorted({r['W'] for r in json.load(open('results/sslwin_main_s2/ssl_window.json'))['results']}))" 2>&1)
echo "seed 2 exited $(date +%T); windows in JSON: $NW"
if [ "$NW" != "[10, 100]" ]; then echo "seed 2 INCOMPLETE - re-running it first"; ./run_sslwin.sh 2; fi
conda deactivate
exec ./run_sslwin_resume2.sh
