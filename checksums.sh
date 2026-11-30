#!/bin/bash
# SHA-256 of every raw source file the Parquet builds read (from <name>.files.csv), plus the Parquet files; env freezes.
REPO="$(cd "$(dirname "$0")" && pwd)"
cd ~/datasets
OUT=$REPO/checksums
mkdir -p $OUT $REPO/env
echo "start $(date +%T)" > $OUT/run.out
source ~/miniconda3/etc/profile.d/conda.sh
for e in iot torch; do
  conda activate $e
  pip freeze > $REPO/env/pip_freeze_$e.txt 2>/dev/null
  conda list --export > $REPO/env/conda_list_$e.txt 2>/dev/null
  conda env export --no-builds > $REPO/env/environment_$e.yml 2>/dev/null
done
conda deactivate
tail -n +2 CICIoT2023.files.csv | awk -F, '{print "CICIoT2023/" $2 "/" $3}' > $OUT/list_ciciot2023.txt
tail -n +2 BoT-IoT.files.csv   | awk -F, '{print $2}' > $OUT/list_botiot.txt
tail -n +2 IoT-23.files.csv    | awk -F, '{print $2}' > $OUT/list_iot23.txt
run() {  # name
  ionice -c3 taskset -c 14-27 xargs -d '\n' -a $OUT/list_$1.txt sha256sum > $OUT/sha256_$1.txt 2> $OUT/err_$1.txt
  echo "$1 rc=$? n=$(wc -l < $OUT/sha256_$1.txt) $(date +%T)" >> $OUT/run.out
}
run ciciot2023 & run botiot & run iot23 &
ionice -c3 sha256sum CICIoT2023.parquet BoT-IoT.parquet IoT-23.parquet CICIoT2023.files.csv BoT-IoT.files.csv IoT-23.files.csv > $OUT/sha256_parquet.txt
wait
cd $OUT
sha256sum sha256_ciciot2023.txt sha256_botiot.txt sha256_iot23.txt sha256_parquet.txt > MANIFEST.sha256
echo "ALLDONE $(date +%T)" >> run.out
