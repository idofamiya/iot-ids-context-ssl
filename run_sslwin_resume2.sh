#!/bin/bash
# REPORT 6.20 chain, 2nd resume (after the Sunday 2026-11-29 shutdown). Main seeds 42,1,2 already done.
cd "$(dirname "$0")"
MODE=main ./run_sslwin.sh 3 4
MODE=loo EXTRA="--windows 100 --loo-pretrain fold,trans" ./run_sslwin.sh 42 1 2 3 4
echo CHAIN_DONE $(date +%T)
