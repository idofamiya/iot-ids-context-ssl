#!/bin/bash
# progress of run_benign.sh: last fits (W, model, seconds) per seed
cd "$(dirname "$0")"
date +%T
for s in 42 1 2 3 4; do
  f=logs/benign_win_s$s.log
  [ -f "$f" ] || continue
  echo "== s$s ($(grep -c '^ *W=' $f) fits)  $(grep -E '^W=|fold' $f | tail -n 1 | cut -c1-60)"
  grep -E '^ +W=' $f | awk '{print $1, $2, $NF}' | tail -n 10 | paste -sd' '
done
cat logs/run_benign.out
