"""Candidate relabel rule: attack = flow of an unordered internal host pair (no gateway .1) carrying >= T of the
capture's flows. Reports per file the share labelled attack and the pairs, for all clean captures AND the 4
benign captures (false-positive check)."""
import glob, os, re
import numpy as np, pandas as pd
D = os.path.expanduser("~/datasets/CIC-IoT-DIAD-2024/flows")

pat = re.compile(r"^(BenignTraffic|DoS-(SYN|UDP|HTTP)_Flood|DDoS-ACK_Fragmentation|DDoS-HTTP_Flood)")
for f in sorted(glob.glob(f"{D}/*.pcap_Flow.csv")):
    b = os.path.basename(f).replace(".pcap_Flow.csv", "")
    if not pat.match(b): continue
    df = pd.read_csv(f, usecols=lambda c: c.strip() in ["Src IP", "Dst IP"], low_memory=False); df.columns = [c.strip() for c in df.columns]
    s, d = df["Src IP"].to_numpy(str), df["Dst IP"].to_numpy(str)
    sw = s > d; lo, hi = np.where(sw, d, s).astype(object), np.where(sw, s, d).astype(object)
    key = pd.Series(lo + "|" + hi)
    intern = pd.Series(s).str.startswith("192.168.137.") & pd.Series(d).str.startswith("192.168.137.") \
        & (pd.Series(s) != "192.168.137.1") & (pd.Series(d) != "192.168.137.1") \
        & ~pd.Series(s).str.endswith(".255") & ~pd.Series(d).str.endswith(".255")
    n = len(df)
    vc = key[intern].value_counts() / n
    out = {}
    for T in (0.005, 0.01, 0.02):
        out[T] = key.isin(vc[vc >= T].index).mean()
    pairs = ", ".join(f"{k.replace('192.168.137.', '.')}:{v:.3f}" for k, v in vc[vc >= 0.01].head(8).items())
    print(f"{b:26s} n={n:>9,d} att@.5%={out[0.005]:.3f} @1%={out[0.01]:.3f} @2%={out[0.02]:.3f} | {len(vc[vc>=0.01])} pairs: {pairs}", flush=True)
