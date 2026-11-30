"""Open every dataset Parquet in ~/datasets and check row counts against its .meta.json / manifest."""
import csv, json, os
from pathlib import Path
import pyarrow.parquet as pq

DS = Path(os.path.expanduser("~/datasets"))
print(f"{'file':<36} {'rows':>13} {'GB':>6} {'cols':>5} {'feat':>5} {'id':>4}  check")
for p in sorted(DS.glob("*.parquet")):
    md = pq.ParquetFile(p).metadata
    meta_p = p.with_suffix(".meta.json")
    man_p = p.with_suffix(".files.csv")
    man_rows = sum(int(r["rows"]) for r in csv.DictReader(open(man_p))) if man_p.exists() else None
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        ok = md.num_rows == meta["rows"] == man_rows
        nf, ni = len(meta["feature_columns"]), len(meta["id_columns"])
    else:
        ok, nf, ni = md.num_rows == man_rows, "-", "-"
    print(f"{p.name:<36} {md.num_rows:>13,} {p.stat().st_size / 1e9:>6.2f} {md.num_columns:>5} {nf:>5} {ni:>4}  "
          f"{'OK' if ok else 'MISMATCH'}")
