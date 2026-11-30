#!/bin/bash
# REPORT 6.20 chain, resumed 2026-11-28 after the 2026-11-27 crash (seed 42 main already done).
cd "$(dirname "$0")"
MODE=main ./run_sslwin.sh 1 2 3 4
MODE=loo EXTRA="--windows 100 --loo-pretrain fold,trans" ./run_sslwin.sh 42 1 2 3 4
echo CHAIN_DONE $(date +%T)
