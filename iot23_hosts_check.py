"""6.21 write-up check: in the hard captures, who sends the benign flows, and per-fold AUROC / mixed share."""
import os, json, glob
import numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc
import baselines as B
path = os.path.expanduser("~/datasets/IoT-23.parquet")
pf = pq.ParquetFile(path)
names = B.read_file_names(path)
want = {f: n for f, n in names.items() if any(h in n for h in ["-43-1", "-33-1", "-35-1", "-1-1", "-7-1"]) and "Honeypot" not in n}
fid_all = pf.read(columns=["file_id"]).column("file_id").to_numpy()
rg_off = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
for f, n in sorted(want.items()):
    rows = np.flatnonzero(fid_all == f)
    rgs = sorted(set(np.searchsorted(rg_off, rows, side="right") - 1))
    t = pf.read_row_groups(rgs, columns=["id.orig_h", "id.resp_h", "is_attack", "file_id", "conn_state"])
    t = t.filter(pc.equal(t.column("file_id"), f))
    o = t.column("id.orig_h").to_numpy(zero_copy_only=False).astype(str)
    r = t.column("id.resp_h").to_numpy(zero_copy_only=False).astype(str)
    a = t.column("is_attack").to_numpy() == 1
    mal_hosts = set(np.unique(o[a]))
    b = ~a
    from_mal = np.isin(o[b], list(mal_hosts))
    to_mal = np.isin(r[b], list(mal_hosts))
    print(f"{n:<32} benign {b.sum():>11,}: orig = infected host {from_mal.mean():.3f}, resp = infected host {to_mal.mean():.3f}, "
          f"neither {(~from_mal & ~to_mal).mean():.3f}; infected hosts {sorted(mal_hosts)[:3]}")
    hb = o[b][from_mal]
    if len(hb):
        print(f"    top benign orig hosts: " + ", ".join(f"{h}={c:,}" for h, c in sorted(zip(*np.unique(o[b], return_counts=True)), key=lambda x: -x[1])[:4]))
# per-fold AUROC and mixed share, sqrt, mean over seeds
res = [r for f in glob.glob("results/iot23win_s*/iot23_window.json") if "smoke" not in f for r in json.load(open(f))["results"]]
for h in ["-43-1", "-33-1", "-35-1", "-1-1", "-3-1"]:
    for m in ["xgb-row", "xgb-vote", "ctx-src10", "ctx-all60"]:
        v = [r for r in res if r["fold"].endswith(h) and r["model"] == m and r["class_weight"] == "sqrt"]
        print(f"{h:<6} {m:<10} AUROC {np.mean([r['auroc'] for r in v]):.3f}  benR {np.mean([r['benign_recall'] for r in v]):.3f}  "
              f"benR mixed/pure {np.mean([r['benign_recall_mixedsrc'] for r in v if r['benign_recall_mixedsrc'] is not None] or [np.nan]):.3f}/"
              f"{np.mean([r['benign_recall_puresrc'] for r in v if r['benign_recall_puresrc'] is not None] or [np.nan]):.3f}")
