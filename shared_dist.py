"""Per-dataset distribution of shared-v1 features on benign rows (median [q10-q90]) -- size of the cross-dataset shift."""
import os
import numpy as np, pandas as pd, pyarrow.parquet as pq
D = os.path.expanduser("~/datasets/shared/")
DS = ["UNSW-NB15", "BoT-IoT", "IoT-23", "MQTT-IoT-IDS2020_biflow"]
F = ["dur", "src_pkts", "dst_pkts", "src_bytes", "dst_bytes", "src_mean_pkt_len", "dst_mean_pkt_len", "pkt_rate", "dst_pkt_share"]
rows = {}
for d in DS:
    t = pq.read_table(D + d + ".parquet", columns=F + ["proto", "is_attack"], filters=[("is_attack", "==", 0)]).to_pandas()
    t = t.sample(min(len(t), 500_000), random_state=0)
    r = {f: f"{t[f].median():.3g} [{t[f].quantile(.1):.3g}–{t[f].quantile(.9):.3g}]" for f in F}
    r["tcp/udp/icmp/other %"] = "/".join(f"{100 * (t.proto == p).mean():.0f}" for p in ["tcp", "udp", "icmp", "other"])
    r["benign rows"] = f"{len(t):,}"
    rows[d] = r
df = pd.DataFrame(rows)
print("| Feature (benign rows) | " + " | ".join(DS) + " |")
print("|---|" + "---|" * len(DS))
for f, r in df.iterrows():
    print(f"| {f} | " + " | ".join(r.values) + " |")
