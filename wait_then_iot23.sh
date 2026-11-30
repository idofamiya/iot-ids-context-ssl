#!/bin/bash
# wait until the 6.20 SSL chain has finished (CHAIN_DONE, no ssl_window.py left), then start 6.21
cd "$(dirname "$0")"
echo "waiter start $(date +%T)"
until grep -q CHAIN_DONE logs/run_sslwin_resume2.out && ! pgrep -f "python -W ignore ssl_window" > /dev/null; do
  sleep 60
done
echo "ssl chain done $(date +%T)"
exec ./run_iot23win.sh 42 1 2 3 4
