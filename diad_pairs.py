"""Top src->dst pairs (with protocol, dst port) per high-volume capture, to identify attacker/victim."""
import glob, os, re
import pandas as pd
D = os.path.expanduser("~/datasets/CIC-IoT-DIAD-2024/flows")
HDR = [c.strip() for c in open(f"{D}/BenignTraffic.pcap_Flow.csv").readline().rstrip().split(",")]
cols = ["Src IP", "Dst IP", "Dst Port", "Protocol"]
pat = re.compile(r"^(DoS-(SYN|UDP|HTTP)_Flood|DDoS-ACK_Fragmentation|DDoS-HTTP_Flood)")
for f in sorted(glob.glob(f"{D}/*.pcap_Flow.csv")):
    b = os.path.basename(f).replace(".pcap_Flow.csv", "")
    if not pat.match(b): continue
    df = pd.read_csv(f, usecols=lambda c: c.strip() in cols, low_memory=False); df.columns = [c.strip() for c in df.columns]
    n = len(df)
    pr = df.groupby(["Src IP", "Dst IP", "Protocol"]).size().sort_values(ascending=False).head(5)
    dst = df["Dst IP"].value_counts().head(3)
    print(f"== {b} n={n:,}  topDst=" + ", ".join(f"{k}:{v/n:.3f}" for k, v in dst.items()))
    for (s, d, p), c in pr.items():
        sub = df[(df["Src IP"] == s) & (df["Dst IP"] == d) & (df["Protocol"] == p)]["Dst Port"]
        print(f"   {s:>17s} -> {d:<17s} p{p:<3} {c/n:.3f}  ports={sub.nunique()} top={sub.mode().iloc[0]}")
