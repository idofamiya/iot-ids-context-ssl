#!/bin/bash
# REPORT 6.20 chain: main mode (W=10,100; 5 seeds), then benign LOO (W=100; fold + transductive pretraining; 5 seeds).
cd "$(dirname "$0")"
MODE=main ./run_sslwin.sh 42 1 2 3 4
MODE=loo EXTRA="--windows 100 --loo-pretrain fold,trans" ./run_sslwin.sh 42 1 2 3 4
echo CHAIN_DONE $(date +%T)
