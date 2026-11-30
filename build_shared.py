"""Build the shared cross-dataset flow feature set ("shared-v1") for the 4 flow datasets.

Output: ~/datasets/shared/<name>.parquet + <name>.meta.json, usable directly by
    python baselines.py --data ~/datasets/shared/<name>.parquet --split file

Row order, row groups, label/category/is_attack/file_id are copied unchanged from the source
Parquet, so file splits and seeds are identical to the full-feature runs.

Shared schema (all bytes are IP-level, i.e. headers included; durations in seconds):
  raw      dur, src_pkts, dst_pkts, src_bytes, dst_bytes
  derived  tot_pkts, tot_bytes, src_mean_pkt_len, dst_mean_pkt_len (0 if no dst pkts),
           pkt_rate, byte_rate (0 if dur == 0), dst_pkt_share = dst_pkts / tot_pkts
  categorical  proto in {tcp, udp, icmp, other}

Per-dataset mapping:
  UNSW-NB15  dur, Spkts, Dpkts, sbytes, dbytes, proto                       (Argus)
  BoT-IoT    dur, spkts, dpkts, sbytes, dbytes, proto                       (Argus)
  IoT-23     duration (missing -> 0), orig_pkts, resp_pkts, orig_ip_bytes, resp_ip_bytes, proto  (Zeek)
  MQTT biflow  dur APPROXIMATED as max(fwd_mean_iat*(fwd_pkts-1), bwd_mean_iat*(bwd_pkts-1)),
             fwd/bwd_num_pkts, fwd/bwd_num_bytes, proto 6/17              (own extractor)

Not included: CICIoT2023 (per-packet-window statistics, no flow direction / duration / byte totals),
MQTT uniflow (no reverse direction), connection state (Argus vs Zeek vocabularies, absent in MQTT),
TTL (testbed-specific, see REPORT section 6.9), ports/IPs/timestamps (ids).
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq

D = Path(os.path.expanduser("~/datasets"))
LABELS = ["label", "category", "is_attack", "file_id"]
NUM = ["dur", "src_pkts", "dst_pkts", "src_bytes", "dst_bytes", "tot_pkts", "tot_bytes",
       "src_mean_pkt_len", "dst_mean_pkt_len", "pkt_rate", "byte_rate", "dst_pkt_share"]
SPEC = {
    "UNSW-NB15": dict(dur="dur", sp="Spkts", dp="Dpkts", sb="sbytes", db="dbytes", proto="proto"),
    "BoT-IoT": dict(dur="dur", sp="spkts", dp="dpkts", sb="sbytes", db="dbytes", proto="proto"),
    "IoT-23": dict(dur="duration", sp="orig_pkts", dp="resp_pkts", sb="orig_ip_bytes", db="resp_ip_bytes", proto="proto"),
    "MQTT-IoT-IDS2020_biflow": dict(sp="fwd_num_pkts", dp="bwd_num_pkts", sb="fwd_num_bytes", db="bwd_num_bytes",
                                    proto="proto", fmi="fwd_mean_iat", bmi="bwd_mean_iat"),
}
PROTO_NUM = {6: "tcp", 17: "udp", 1: "icmp"}


def f64(tab, col):
    return np.nan_to_num(tab[col].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def proto_norm(arr):
    a = arr.to_numpy(zero_copy_only=False)
    if np.issubdtype(np.asarray(a).dtype, np.number):
        s = np.array([PROTO_NUM.get(int(x), "other") if x == x else "other" for x in a], dtype=object)
    else:
        low = np.char.lower(np.asarray(a, dtype=str))
        s = np.where(np.isin(low, ["tcp", "udp", "icmp"]), low, "other").astype(object)
    return pa.array(s, type=pa.string())


def convert(tab, s):
    sp, dp, sb, db = f64(tab, s["sp"]), f64(tab, s["dp"]), f64(tab, s["sb"]), f64(tab, s["db"])
    if "dur" in s:
        dur = np.clip(f64(tab, s["dur"]), 0, None)
    else:  # MQTT biflow: span of each direction from its mean IAT; overall duration lower bound
        dur = np.maximum(f64(tab, s["fmi"]) * np.clip(sp - 1, 0, None), f64(tab, s["bmi"]) * np.clip(dp - 1, 0, None))
    tp, tb = sp + dp, sb + db
    with np.errstate(divide="ignore", invalid="ignore"):
        out = dict(dur=dur, src_pkts=sp, dst_pkts=dp, src_bytes=sb, dst_bytes=db, tot_pkts=tp, tot_bytes=tb,
                   src_mean_pkt_len=np.where(sp > 0, sb / sp, 0.0), dst_mean_pkt_len=np.where(dp > 0, db / dp, 0.0),
                   pkt_rate=np.where(dur > 0, tp / dur, 0.0), byte_rate=np.where(dur > 0, tb / dur, 0.0),
                   dst_pkt_share=np.where(tp > 0, dp / tp, 0.0))
    cols = {k: pa.array(v.astype(np.float32)) for k, v in out.items()}
    cols["proto"] = proto_norm(tab[s["proto"]])
    for c in LABELS:
        cols[c] = tab[c]
    return pa.table(cols)


def build(name, out_dir):
    s = SPEC[name]
    src = D / f"{name}.parquet"
    pf = pq.ParquetFile(src)
    src_cols = list(dict.fromkeys([v for v in s.values()] + LABELS))
    dst = out_dir / f"{name}.parquet"
    t0, n, writer = time.time(), 0, None
    proto_counts = {}
    for g in range(pf.metadata.num_row_groups):
        t = convert(pf.read_row_group(g, columns=src_cols), s)
        if writer is None:
            writer = pq.ParquetWriter(dst, t.schema, compression="zstd")
        writer.write_table(t, row_group_size=t.num_rows)
        n += t.num_rows
        for k, v in zip(*np.unique(t["proto"].to_numpy(zero_copy_only=False).astype(str), return_counts=True)):
            proto_counts[k] = proto_counts.get(k, 0) + int(v)
    writer.close()
    src_meta = json.load(open(src.with_suffix(".meta.json")))
    meta = dict(name=f"{name}_shared-v1", source=str(src), rows=n, files=src_meta.get("files"),
                feature_columns=NUM, categorical_columns=["proto"], id_columns=[], label_columns=LABELS,
                counts=src_meta.get("counts"), proto_counts=proto_counts,
                mapping={k: v for k, v in s.items()},
                notes=(["dur approximated: max(fwd_mean_iat*(fwd_pkts-1), bwd_mean_iat*(bwd_pkts-1)), a lower bound"]
                       if "dur" not in s else []) + (["Zeek duration '-' (missing) set to 0"] if name == "IoT-23" else []),
                built=time.strftime("%Y-%m-%d %H:%M"), script="build_shared.py (shared-v1)")
    json.dump(meta, open(dst.with_suffix(".meta.json"), "w"), indent=1)
    assert n == pf.metadata.num_rows, (n, pf.metadata.num_rows)
    print(f"{name}: {n:,} rows, {pf.metadata.num_row_groups} row groups, proto {proto_counts}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(SPEC))
    ap.add_argument("--out", default=str(D / "shared"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for nm in a.datasets.split(","):
        build(nm, out)
