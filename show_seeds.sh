#!/bin/bash
cd "$(dirname "$0")"
awk '/^#####/{print} /runs, seeds/{print} /^macro_f1/{f=1} /^accuracy/{f=0} f' seeds_meta_summary.log
for d in UNSW-NB15 BoT-IoT IoT-23 MQTT-IoT-IDS2020_biflow MQTT-IoT-IDS2020_uniflow; do
  echo "-- $d test share per seed (1-4):"
  for s in 1 2 3 4; do grep -h 'File split' meta_${d}_s$s.log | sed 's/.*(\(.*\)).*/\1/'; done | tr '\n' ' '
  echo
done
grep -l -E 'no training rows|Traceback' meta_*_s?.log
grep -h 'no training rows' meta_*_s?.log | sort | uniq -c
