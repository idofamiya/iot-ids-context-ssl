#!/usr/bin/env python
"""Build ~/datasets/CIC-IoT-DIAD-2024.parquet from the CICFlowMeter flow CSVs (REPORT 6.26).

CIC IoT-DIAD 2024 ("Anomaly Detection - Flow Based features") ships one CSV per capture and the CSV `Label` column is
always "NeedManualLabel": the only label is the capture's file name. The label-purity check (diad_purity.py,
diad_pairs.py, diad_pairrule.py) showed that many captures are mostly ordinary device traffic, so this builder keeps the
per-capture label AND adds a per-flow relabelling for the high-volume flood captures.

Relabelling rule (fixed before any model was trained, see prereg_diad.md):
  pair       = unordered pair of internal hosts (192.168.137.x, not the gateway .1, not broadcast .255)
  attack pair: in a capture of a CLEAN family, a pair that carries >= 1% of the capture's flows and carries < 0.5% of
               the flows of every benign capture (the latter removes one heavy normal pair, .172-.58)
  is_attack  = 1 for the flows of attack pairs in clean captures, 0 for all other flows of clean captures and for all
               flows of benign captures; non-clean attack captures keep the per-capture label (is_attack = 1)
CLEAN families: DoS-SYN_Flood, DoS-UDP_Flood, DoS-HTTP_Flood, DDoS-ACK_Fragmentation, DDoS-HTTP_Flood.
DoS-TCP_Flood (5 files) is dropped: each file holds a single flow and no header.

Columns: the 77 CICFlowMeter numeric features (incl. Protocol), id columns src_ip, dst_ip, src_port, dst_port, ts (epoch
seconds, local capture time, 1 s resolution), and
  capture        - capture name (file stem)
  family         - capture family (file stem without trailing digits / '-'), 'Benign' for BenignTraffic*
  clean          - capture is benign or of a clean family
  capture_attack - per-capture label (1 for every flow of an attack capture)
  attack_host    - flow touches a host of an attack pair of its capture (clean captures only)
  pair_in_benign - the directed (src, dst) pair also occurs in a benign capture
  label          - family for attack flows, 'Benign' otherwise;  category - DoS / DDoS / ... / Benign
  is_attack, file_id
Rows of each capture are sorted by ts (stable).

Usage: python build_diad.py [--src ~/datasets/CIC-IoT-DIAD-2024/flows] [--out ~/datasets/CIC-IoT-DIAD-2024.parquet]
"""
import argparse, csv, glob, json, os, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ID = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp", "Label"]
CLEAN = {"DoS-SYN_Flood", "DoS-UDP_Flood", "DoS-HTTP_Flood", "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood"}
CATEGORY = {"Benign": "Benign", "DictionaryBruteForce": "BruteForce", "DNS_Spoofing": "Spoofing",
            "MITM-ArpSpoofing": "Spoofing", "VulnerabilityScan": "Recon", "SqlInjection": "Web", "XSS": "Web",
            "Uploading_Attack": "Web", "Mirai-greeth_flood": "Mirai"}
PAIR_MIN, BENIGN_PAIR_MAX = 0.01, 0.005


def family(stem):
    if stem.startswith("BenignTraffic"):
        return "Benign"
    return re.sub(r"[-\d]+$", "", stem)


def category(fam):
    return CATEGORY.get(fam) or fam.split("-")[0]


def read(path, hdr):
    first = open(path).readline()
    if "Timestamp" in first:
        df = pd.read_csv(path, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
    else:
        df = pd.read_csv(path, header=None, names=hdr, low_memory=False)
    return df


def pair_keys(s, d):
    s, d = np.asarray(s, dtype=object), np.asarray(d, dtype=object)
    sw = s > d
    lo, hi = np.where(sw, d, s), np.where(sw, s, d)
    ok = lambda x: x.startswith("192.168.137.") and x != "192.168.137.1" and not x.endswith(".255")
    intern = np.array([ok(a) and ok(b) for a, b in zip(lo, hi)], bool)
    return lo + "|" + hi, intern


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="~/datasets/CIC-IoT-DIAD-2024/flows")
    ap.add_argument("--out", default="~/datasets/CIC-IoT-DIAD-2024.parquet")
    ap.add_argument("--row-group", type=int, default=500_000)
    args = ap.parse_args()
    src, out = Path(os.path.expanduser(args.src)), Path(os.path.expanduser(args.out))
    t0 = time.time()
    files = sorted(glob.glob(str(src / "*.pcap_Flow.csv")))
    hdr = [c.strip() for c in open(src / "BenignTraffic.pcap_Flow.csv").readline().rstrip().split(",")]
    feats = [c for c in hdr if c not in ID]
    assert len(hdr) == 84 and len(feats) == 77, (len(hdr), len(feats))

    # benign pair shares (max over the benign captures) and directed benign pairs
    ben_share, ben_dir = {}, set()
    for f in files:
        if family(Path(f).name.replace(".pcap_Flow.csv", "")) != "Benign":
            continue
        df = read(f, hdr)
        k, intern = pair_keys(df["Src IP"], df["Dst IP"])
        for key, c in pd.Series(k[intern]).value_counts().items():
            ben_share[key] = max(ben_share.get(key, 0.0), c / len(df))
        ben_dir |= set(zip(df["Src IP"], df["Dst IP"]))
    print(f"benign pairs {len(ben_share):,}, >= {BENIGN_PAIR_MAX:.1%}: "
          f"{sorted((k, round(v, 4)) for k, v in ben_share.items() if v >= BENIGN_PAIR_MAX)}", flush=True)

    schema = pa.schema([pa.field(c, pa.float32()) for c in feats]
                       + [pa.field("src_ip", pa.string()), pa.field("dst_ip", pa.string()),
                          pa.field("src_port", pa.int32()), pa.field("dst_port", pa.int32()), pa.field("ts", pa.float64()),
                          pa.field("capture", pa.string()), pa.field("family", pa.string()), pa.field("clean", pa.bool_()),
                          pa.field("capture_attack", pa.int8()), pa.field("attack_host", pa.bool_()),
                          pa.field("pair_in_benign", pa.bool_()),
                          pa.field("label", pa.string()), pa.field("category", pa.string()),
                          pa.field("is_attack", pa.int8()), pa.field("file_id", pa.int16())])
    tmp = out.with_suffix(".parquet.tmp")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    manifest, summary, counts = [], [], {"label": {}, "category": {}, "is_attack": {}}
    fid = 0
    for f in files:
        stem = Path(f).name.replace(".pcap_Flow.csv", "")
        fam = family(stem)
        if fam == "DoS-TCP_Flood":
            print(f"skip {stem} (single flow, no header)")
            continue
        t1 = time.time()
        df = read(f, hdr)
        ts = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
        n_nat = int(ts.isna().sum())
        df["ts"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()
        df = df.iloc[np.argsort(df["ts"].to_numpy(), kind="stable")].reset_index(drop=True)
        n = len(df)
        is_clean = fam == "Benign" or fam in CLEAN
        k, intern = pair_keys(df["Src IP"], df["Dst IP"])
        att_host = np.zeros(n, bool)
        if fam == "Benign":
            y = np.zeros(n, np.int8)
            pairs = []
        elif fam in CLEAN:
            vc = pd.Series(k[intern]).value_counts() / n
            pairs = [p for p, s in vc.items() if s >= PAIR_MIN and ben_share.get(p, 0.0) < BENIGN_PAIR_MAX]
            y = (np.isin(k, pairs) & intern).astype(np.int8)
            hosts = {h for p in pairs for h in p.split("|")}
            att_host = df["Src IP"].isin(hosts).to_numpy() | df["Dst IP"].isin(hosts).to_numpy()
        else:
            y = np.ones(n, np.int8)
            pairs = []
        pib = pd.Series(list(zip(df["Src IP"], df["Dst IP"]))).isin(ben_dir).to_numpy()
        lab = np.where(y == 1, fam, "Benign")
        cat = np.where(y == 1, category(fam), "Benign")
        X = df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        X[~np.isfinite(X)] = np.nan
        cols = [pa.array(X[:, j].astype(np.float32)) for j in range(len(feats))]
        cols += [pa.array(df["Src IP"].astype(str)), pa.array(df["Dst IP"].astype(str)),
                 pa.array(pd.to_numeric(df["Src Port"], errors="coerce").fillna(-1).astype(np.int32)),
                 pa.array(pd.to_numeric(df["Dst Port"], errors="coerce").fillna(-1).astype(np.int32)),
                 pa.array(df["ts"].to_numpy()), pa.array([stem] * n), pa.array([fam] * n),
                 pa.array(np.full(n, is_clean)), pa.array(np.full(n, int(fam != "Benign"), np.int8)),
                 pa.array(att_host), pa.array(pib), pa.array(lab), pa.array(cat), pa.array(y),
                 pa.array(np.full(n, fid, np.int16))]
        writer.write_table(pa.Table.from_arrays(cols, schema=schema), row_group_size=args.row_group)
        manifest.append(dict(file_id=fid, file=stem, rows=n))
        for c, v in (("label", lab), ("category", cat), ("is_attack", y.astype(str))):
            for key, cnt in zip(*np.unique(v, return_counts=True)):
                counts[c][str(key)] = counts[c].get(str(key), 0) + int(cnt)
        s = dict(capture=stem, family=fam, clean=is_clean, rows=n, attack_share=round(float(y.mean()), 4),
                 attack_pairs=[p.replace("192.168.137.", ".") for p in pairs],
                 pair_in_benign=round(float(pib.mean()), 4), nat_ts=n_nat,
                 t0=str(ts.min()), t1=str(ts.max()))
        summary.append(s)
        print(f"{fid:>3} {stem:<28} {n:>10,} rows  attack {s['attack_share']:.3f}  pairs {len(pairs):>2}  "
              f"pairInBen {s['pair_in_benign']:.3f}  NaT {n_nat}  {time.time() - t1:.0f}s", flush=True)
        fid += 1
    writer.close()
    os.replace(tmp, out)
    with open(out.with_suffix(".files.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file_id", "file", "rows"]); w.writeheader(); w.writerows(manifest)
    meta = dict(name="CIC-IoT-DIAD-2024", source="Anomaly Detection - Flow Based features/*/*.pcap_Flow.csv",
                rows=int(sum(m["rows"] for m in manifest)), files=len(manifest), feature_columns=feats,
                categorical_columns=[], id_columns=["src_ip", "dst_ip", "src_port", "dst_port", "ts"],
                label_columns=["label", "category", "is_attack", "file_id"],
                extra_columns=["capture", "family", "clean", "capture_attack", "attack_host", "pair_in_benign"],
                counts=counts, relabel=dict(clean_families=sorted(CLEAN), pair_min=PAIR_MIN,
                                            benign_pair_max=BENIGN_PAIR_MAX),
                captures=summary,
                notes=["CSV Label column is always NeedManualLabel; labels come from the capture file name",
                       "DoS-TCP_Flood*.pcap_Flow.csv dropped (1 flow each, no header)",
                       "clean captures relabelled per flow by the attack-pair rule (see build_diad.py docstring)"],
                built=time.strftime("%Y-%m-%d %H:%M"))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(f"\n{meta['rows']:,} rows, {len(manifest)} captures -> {out}  ({time.time() - t0:.0f}s)")
    print("is_attack", counts["is_attack"]); print("label", counts["label"])


if __name__ == "__main__":
    main()
