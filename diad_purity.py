"""Per-capture host profile of CIC IoT-DIAD 2024 flow CSVs (label purity check).
For each file: rows, time span, top source IPs with share, and the share of flows whose
src AND dst both appear in benign captures (candidate background traffic)."""
import glob, os, sys, re, json
import pandas as pd
D = os.path.expanduser("~/datasets/CIC-IoT-DIAD-2024/flows")
cols = ["Src IP", "Dst IP", "Dst Port", "Protocol", "Timestamp"]
files = sorted(glob.glob(f"{D}/*.pcap_Flow.csv"))
HDR = [c.strip() for c in open(f"{D}/BenignTraffic.pcap_Flow.csv").readline().rstrip().split(",")]
def load(f):
    if "Timestamp" not in open(f).readline():
        df = pd.read_csv(f, header=None, names=HDR, usecols=cols, low_memory=False); df.attrs["noheader"] = True; return df
    df = pd.read_csv(f, usecols=lambda c: c.strip() in cols, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df
# benign host profile
ben = [f for f in files if os.path.basename(f).startswith("BenignTraffic")]
bsrc, bpair = {}, set()
for f in ben:
    df = load(f)
    for s, c in df["Src IP"].value_counts().items(): bsrc[s] = bsrc.get(s, 0) + c
    bpair |= set(zip(df["Src IP"], df["Dst IP"]))
print("benign files", len(ben), "benign src hosts", len(bsrc))
print("top benign src:", sorted(bsrc.items(), key=lambda x: -x[1])[:12])
rows = []
START = sys.argv[1] if len(sys.argv) > 1 else ""
for f in files:
    b = os.path.basename(f).replace(".pcap_Flow.csv", "")
    if b < START: continue
    df = load(f)
    ts = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
    vc = df["Src IP"].value_counts()
    n = len(df)
    top = [(s, round(c / n, 3), s in bsrc) for s, c in vc.head(4).items()]
    pair_in_benign = pd.Series(list(zip(df["Src IP"], df["Dst IP"]))).isin(bpair).mean()
    src_in_benign = df["Src IP"].isin(bsrc.keys()).mean()
    rows.append(dict(file=b, n=n, t0=str(ts.min()), t1=str(ts.max()), nat=int(ts.isna().sum()),
                     top=top, src_in_benign=round(src_in_benign, 3), pair_in_benign=round(pair_in_benign, 3)))
    r = rows[-1]
    print(f"{b:34s} n={n:>9,d} {r['t0'][5:16]}..{r['t1'][11:16]} srcInBen={r['src_in_benign']:.3f} pairInBen={r['pair_in_benign']:.3f} top={top}", flush=True)
json.dump(rows, open(os.path.expanduser("~/ciciot2023/diad_purity_part2.json"), "w"), indent=1)
