"""Pre-check for REPORT 6.21 (IoT-23 benign LOO with trailing host context): per capture rows,
benign / malicious rows, hosts, time order, S0 share, row groups; label mix per source host."""
import os, time, json
from collections import defaultdict
import numpy as np, pandas as pd, pyarrow.parquet as pq
import pyarrow.compute as pc
import baselines as B

path = os.path.expanduser("~/datasets/IoT-23.parquet")
pf = pq.ParquetFile(path)
names = B.read_file_names(path)
t0 = time.time()
st = defaultdict(lambda: dict(rows=0, benign=0, rg=[], ts_min=np.inf, ts_max=-np.inf, back=0, s0_ben=0,
                              onepkt_ben=0, hosts=set(), ben_hosts=set(), mal_hosts=set(), last_ts=None))
for g in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(g, columns=["ts", "id.orig_h", "is_attack", "file_id", "conn_state", "orig_pkts", "resp_pkts"])
    df = t.to_pandas()
    for fid, d in df.groupby("file_id", sort=False):
        s = st[int(fid)]
        ts = d["ts"].to_numpy()
        ben = d["is_attack"].to_numpy() == 0
        s["rows"] += len(d); s["benign"] += int(ben.sum()); s["rg"].append(g)
        s["ts_min"] = min(s["ts_min"], float(np.nanmin(ts))); s["ts_max"] = max(s["ts_max"], float(np.nanmax(ts)))
        if s["last_ts"] is not None and ts[0] < s["last_ts"]:
            s["back"] += 1
        s["back"] += int((np.diff(ts) < 0).sum()); s["last_ts"] = float(ts[-1])
        cs = d["conn_state"].astype(str).to_numpy()
        s["s0_ben"] += int(((cs == "S0") & ben).sum())
        s["onepkt_ben"] += int(((d["orig_pkts"].to_numpy() + d["resp_pkts"].to_numpy() <= 1) & ben).sum())
        h = d["id.orig_h"].astype(str).to_numpy()
        s["hosts"].update(np.unique(h).tolist())
        s["ben_hosts"].update(np.unique(h[ben]).tolist()); s["mal_hosts"].update(np.unique(h[~ben]).tolist())
    if g % 50 == 0:
        print(f"rg {g}/{pf.metadata.num_row_groups} {time.time()-t0:.0f}s", flush=True)

print(f"\nscan {time.time()-t0:.0f}s\n")
print(f"{'fid':>3} {'capture':<40} {'rows':>12} {'benign':>11} {'ben%':>6} {'rgs':>4} {'hours':>7} {'backsteps':>10} "
      f"{'S0|ben':>7} {'1pkt|ben':>8} {'hosts':>6} {'benH':>5} {'malH':>5} {'bothH':>5}")
out = {}
for fid in sorted(st):
    s = st[fid]
    both = len(s["ben_hosts"] & s["mal_hosts"])
    b = max(s["benign"], 1)
    rg = s["rg"]; contiguous = rg == list(range(rg[0], rg[-1] + 1))
    print(f"{fid:>3} {names.get(fid, '?')[:40]:<40} {s['rows']:>12,} {s['benign']:>11,} {100*s['benign']/s['rows']:>5.1f}% "
          f"{len(rg):>3}{'' if contiguous else '*'} {(s['ts_max']-s['ts_min'])/3600:>7.1f} {s['back']:>10,} "
          f"{s['s0_ben']/b:>7.3f} {s['onepkt_ben']/b:>8.3f} {len(s['hosts']):>6} {len(s['ben_hosts']):>5} "
          f"{len(s['mal_hosts']):>5} {both:>5}")
    out[fid] = dict(name=names.get(fid), rows=s["rows"], benign=s["benign"], row_groups=rg, contiguous=contiguous,
                    hours=(s["ts_max"]-s["ts_min"])/3600, backsteps=s["back"], s0_benign=s["s0_ben"]/b,
                    onepkt_benign=s["onepkt_ben"]/b, hosts=len(s["hosts"]), benign_hosts=len(s["ben_hosts"]),
                    malicious_hosts=len(s["mal_hosts"]), both_hosts=both,
                    top_benign_hosts=sorted(s["ben_hosts"])[:5])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "iot23_precheck.json"), "w"), indent=1)
print("\nresults/iot23_precheck.json")
