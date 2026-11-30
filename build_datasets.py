#!/usr/bin/env python
"""Build labelled Parquet files for UNSW-NB15, BoT-IoT, IoT-23 and MQTT-IoT-IDS2020.

Every output has the same label columns as CICIoT2023.parquet:
    label      fine-grained class
    category   coarse class (Benign/Normal + attack families)
    is_attack  0 = benign, 1 = attack
    file_id    index into <out>.files.csv (source file / capture -> leakage-aware splits)
plus a <out>.meta.json describing which columns are model features, categorical,
identifiers (IPs, ports, timestamps, sequence numbers, MACs - drop these before training,
they let models memorise the testbed) and labels, with class counts and data-quality notes.

Outputs (in ~/datasets):
    UNSW-NB15.parquet                 4 full CSVs (2.54M flows)
    UNSW-NB15_trainset.parquet        official training set
    UNSW-NB15_testset.parquet         official testing set
    BoT-IoT.parquet                   all available full-dataset CSVs
    IoT-23.parquet                    Zeek conn.log.labeled of all captures
    MQTT-IoT-IDS2020_biflow.parquet   bidirectional flow features
    MQTT-IoT-IDS2020_uniflow.parquet  unidirectional flow features

Usage:
    python build_datasets.py                       # all
    python build_datasets.py --datasets unsw,mqtt  # subset (unsw, mqtt, bot, iot23)
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

DS = Path(os.path.expanduser("~/datasets"))
LABEL_COLS = ["label", "category", "is_attack", "file_id"]


# --------------------------------------------------------------------------- common
class Out:
    """Streams tables into one Parquet file; tracks class counts, source files and notes."""

    def __init__(self, name, source, id_cols, cat_cols):
        self.name, self.source = name, source
        self.path = DS / f"{name}.parquet"
        self.tmp = self.path.with_suffix(".parquet.tmp")
        self.id_cols, self.cat_cols = list(id_cols), list(cat_cols)
        self.writer, self.schema = None, None
        self.counts = {c: Counter() for c in ("label", "category", "is_attack")}
        self.files, self.notes, self.rows, self.t0 = [], [], 0, time.time()

    def add_file(self, path):
        self.files.append([len(self.files), str(Path(path).relative_to(DS)), 0])
        return len(self.files) - 1

    def note(self, msg):
        print(f"  NOTE: {msg}")
        self.notes.append(msg)

    def write(self, tbl, fid):
        tbl = tbl.append_column("file_id", pa.array(np.full(tbl.num_rows, fid, np.int16)))
        if self.writer is None:
            self.schema = tbl.schema
            self.writer = pq.ParquetWriter(self.tmp, self.schema, compression="zstd")
        self.writer.write_table(tbl.select(self.schema.names).cast(self.schema), row_group_size=1_000_000)
        for c in self.counts:
            vc = pc.value_counts(tbl[c])
            for v, n in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist()):
                self.counts[c][v] += n
        self.files[fid][2] += tbl.num_rows
        self.rows += tbl.num_rows

    def abort(self):
        if self.writer:
            self.writer.close()
        self.tmp.unlink(missing_ok=True)

    def close(self):
        self.writer.close()
        self.tmp.replace(self.path)
        with open(self.path.with_suffix(".files.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file_id", "file", "rows"])
            w.writerows(self.files)
        numeric = [f.name for f in self.schema if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)
                                                   or pa.types.is_boolean(f.type))]
        feats = [c for c in numeric if c not in self.id_cols + self.cat_cols + LABEL_COLS]
        meta = dict(name=self.name, source=self.source, rows=self.rows, files=len(self.files),
                    feature_columns=feats, categorical_columns=self.cat_cols, id_columns=self.id_cols,
                    label_columns=LABEL_COLS,
                    counts={k: dict(v.most_common()) for k, v in self.counts.items()},
                    notes=self.notes, built=time.strftime("%Y-%m-%d %H:%M"))
        self.path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"\n== {self.name}: {self.rows:,} rows, {len(self.files)} files, "
              f"{self.path.stat().st_size / 1e9:.2f} GB, {time.time() - self.t0:.0f}s")
        print(f"   {len(feats)} numeric features, {len(self.cat_cols)} categorical, {len(self.id_cols)} id columns")
        for k in ("is_attack", "category", "label"):
            items = self.counts[k].most_common()
            print(f"   {k:<9} ({len(items)}): " + ", ".join(f"{v}={n:,}" for v, n in items[:40]))


def run(out, fn):
    try:
        fn(out)
    except BaseException:
        out.abort()
        raise
    out.close()


def parse_port(s):
    """Ports appear as decimal, hex ('0x000b') or '-'/blank -> nullable Int32."""
    s = s.astype(str).str.strip()
    is_hex = s.str.lower().str.startswith("0x")
    res = pd.to_numeric(s.where(~is_hex), errors="coerce")
    if is_hex.any():
        res[is_hex] = s[is_hex].map(lambda x: int(x, 16))
    return res.astype("Int32")


def to_numeric(s, name, out, dtype="float32"):
    s = s.astype(str).str.strip()
    blank = s.isin(["", "-", "nan"])
    num = pd.to_numeric(s.where(~blank), errors="coerce")
    bad = int(num.isna().sum() - blank.sum())
    if bad:
        out.note(f"{name}: {bad} non-numeric value(s) set to null, e.g. {s[num.isna() & ~blank].unique()[:5].tolist()}")
    return num.astype(dtype) if dtype != "Int64" else num.round().astype("Int64")


# --------------------------------------------------------------------------- UNSW-NB15
UNSW_DIR = DS / "UNSW-NB15" / "UNSW-NB15 - CSV Files"
UNSW_STR = {"srcip", "dstip", "proto", "state", "service", "attack_cat"}


def unsw_clean_cat(s):
    s = s.fillna("").astype(str).str.strip()
    return s.replace({"": "Normal", "Backdoors": "Backdoor"})


def build_unsw_full(out):
    with open(UNSW_DIR / "NUSW-NB15_features.csv", encoding="latin-1", newline="") as fh:
        names = [re.sub(r"\s+", "", r["Name"]) for r in csv.DictReader(fh)]
    assert len(names) == 49, names
    for f in sorted(UNSW_DIR.glob("UNSW-NB15_[0-9].csv")):
        fid = out.add_file(f)
        df = pd.read_csv(f, header=None, names=names, dtype=str, encoding="utf-8-sig", encoding_errors="replace",
                         keep_default_na=False, low_memory=False)
        res = {}
        for c in names:
            if c in ("sport", "dsport"):
                res[c] = parse_port(df[c])
            elif c in UNSW_STR:
                res[c] = df[c].str.strip()
            elif c in ("Stime", "Ltime"):
                res[c] = to_numeric(df[c], f"{f.name}:{c}", out, "Int64")
            elif c != "Label":
                res[c] = to_numeric(df[c], f"{f.name}:{c}", out)
        cat = unsw_clean_cat(df["attack_cat"])
        is_attack = pd.to_numeric(df["Label"]).astype("int8")
        mism = int(((is_attack == 1) != (cat != "Normal")).sum())
        if mism:
            out.note(f"{f.name}: {mism} rows where Label disagrees with attack_cat")
        res.pop("attack_cat")
        res["label"], res["category"], res["is_attack"] = cat, cat, is_attack
        out.write(pa.Table.from_pandas(pd.DataFrame(res), preserve_index=False), fid)
        print(f"  {f.name}: {len(df):,} rows")
    out.note("label = attack_cat with whitespace stripped, blank -> Normal, Backdoors -> Backdoor; category = label")


def build_unsw_split(out, fname):
    f = UNSW_DIR / "a part of training and testing set" / fname
    fid = out.add_file(f)
    df = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    cat = unsw_clean_cat(df.pop("attack_cat"))
    df["is_attack"] = df.pop("label").astype("int8")
    df["label"], df["category"] = cat, cat
    for c in df.columns:
        if c not in ("proto", "service", "state", "label", "category", "is_attack", "id"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    out.write(pa.Table.from_pandas(df, preserve_index=False), fid)


# --------------------------------------------------------------------------- BoT-IoT
BOT_DIR = DS / "BoT-IoT"
BOT_STR = {"flgs", "proto", "saddr", "sport", "daddr", "dport", "state", "smac", "dmac",
           "soui", "doui", "sco", "dco", "category", "subcategory"}


def build_bot(out):
    names = (BOT_DIR / "UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv").read_text().strip().split(",")
    files = sorted(BOT_DIR.glob("UNSW_2018_IoT_Botnet_Dataset_[0-9]*.csv"),
                   key=lambda p: int(re.search(r"_(\d+)\.csv$", p.name).group(1)))
    nums = [int(re.search(r"_(\d+)\.csv$", p.name).group(1)) for p in files]
    missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
    if missing:
        out.note(f"missing source files (not on E: either): {['UNSW_2018_IoT_Botnet_Dataset_%d.csv' % n for n in missing]}")
    out.note("UNSW_test1.csv (1M rows, reduced column set, unknown provenance) and 'Entire Dataset.zip' "
             "(duplicates files 61-65, 71-74) are not included")
    types = {c: pa.string() for c in BOT_STR}
    types.update({"pkSeqID": pa.int64(), "seq": pa.int64(), "attack": pa.int8(),
                  "stime": pa.float64(), "ltime": pa.float64()})
    types.update({c: pa.float32() for c in names if c not in types})
    skipped = Counter()
    current = [None]

    def bad_row(row):
        skipped[current[0]] += 1
        return "skip"

    ropt = pacsv.ReadOptions(column_names=names, block_size=64 << 20)
    popt = pacsv.ParseOptions(invalid_row_handler=bad_row)
    copt = pacsv.ConvertOptions(column_types=types, strings_can_be_null=True)
    for i, f in enumerate(files):
        current[0] = f.name
        fid = out.add_file(f)
        tbl = pacsv.read_csv(f, read_options=ropt, parse_options=popt, convert_options=copt)
        cat, sub = tbl["category"], tbl["subcategory"]
        label = pc.if_else(pc.equal(cat, sub), cat, pc.binary_join_element_wise(cat, sub, "_"))
        is_attack = tbl["attack"]
        tbl = tbl.drop_columns(["subcategory", "attack"]).append_column("label", label) \
                 .append_column("is_attack", is_attack)
        out.write(tbl, fid)
        if (i + 1) % 10 == 0 or i + 1 == len(files):
            print(f"  {i + 1}/{len(files)} files, {out.rows:,} rows, {time.time() - out.t0:.0f}s", flush=True)
    if skipped:
        out.note(f"skipped malformed rows: {dict(skipped)}")
    out.note("label = category_subcategory (Normal stays Normal); is_attack = original 'attack' column")


# --------------------------------------------------------------------------- IoT-23
IOT23_DIR = DS / "IoT-23"
IOT23_TYPES = {"ts": pa.float64(), "id.orig_p": pa.int32(), "id.resp_p": pa.int32(), "duration": pa.float64(),
               "orig_bytes": pa.int64(), "resp_bytes": pa.int64(), "missed_bytes": pa.int64(),
               "orig_pkts": pa.int64(), "orig_ip_bytes": pa.int64(), "resp_pkts": pa.int64(),
               "resp_ip_bytes": pa.int64(), "local_orig": pa.bool_(), "local_resp": pa.bool_()}
IOT23_OUT = ["ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration",
             "orig_bytes", "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history",
             "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tunnel_parents"]


def iot23_category(label):
    if label in ("Benign", "Malicious"):
        return label
    if label.startswith("PartOfAHorizontalPortScan"):
        return "PortScan"
    if label.startswith("C&C"):
        return "C&C"
    return label.split("-")[0]


def iot23_header(path):
    skip, fields = 0, None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            skip += 1
            if line.startswith("#fields"):
                fields = line.rstrip("\n").split("\t")[1:]
    return skip, fields


def build_iot23(out, keep_uid=False):
    files = sorted(IOT23_DIR.rglob("conn.log.labeled"), key=lambda p: p.stat().st_size)
    out.note("captures/bro/processedData.csv and test.csv in CTU-IoT-Malware-Capture-1-1 are not part of the "
             "release and are not included")
    if not keep_uid:
        out.note("Zeek 'uid' column dropped (random per-connection id, no information)")
    for f in files:
        fid = out.add_file(f)
        skip, fields = iot23_header(f)
        if fields[-1].strip() != "tunnel_parents" and re.search(r"\s", fields[-1]):
            names = fields[:-1] + ["_tail"]           # 'tunnel_parents   label   detailed-label' in one tab field
        elif fields[-3:] == ["tunnel_parents", "label", "detailed-label"]:
            names = fields
        else:
            raise SystemExit(f"{f}: unexpected #fields {fields}")
        bad = [0]

        def bad_row(row):
            bad[0] += 1
            return "skip"

        reader = pacsv.open_csv(
            f, read_options=pacsv.ReadOptions(column_names=names, skip_rows=skip, block_size=128 << 20),
            parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False, invalid_row_handler=bad_row),
            convert_options=pacsv.ConvertOptions(
                # declare every column: the streaming reader would otherwise infer types from the first
                # block only (e.g. 'service' all '-' -> null type, then fails on 'dhcp' later)
                column_types={k: IOT23_TYPES.get(k, pa.string()) for k in names},
                null_values=["-", "(empty)"], strings_can_be_null=True, true_values=["T"], false_values=["F"]))
        n0 = out.rows
        for batch in reader:
            tbl = pa.Table.from_batches([batch])
            if "_tail" in names:
                parts = pc.split_pattern_regex(tbl["_tail"], r"\s+")
                lens = pc.list_value_length(parts)
                nbad = len(lens) - pc.sum(pc.equal(lens, 3)).as_py()
                if nbad:
                    out.note(f"{f.parent.parent.name}: {nbad} rows with unparseable label field")
                tunnel = pc.list_element(parts, 0)
                raw, det = pc.list_element(parts, 1), pc.list_element(parts, 2)
            else:
                tunnel, raw, det = tbl["tunnel_parents"], tbl["label"], tbl["detailed-label"]
            tunnel = pc.if_else(pc.is_in(tunnel, pa.array(["-", "(empty)"])), pa.scalar(None, pa.string()), tunnel)
            is_mal = pc.equal(pc.utf8_lower(raw), "malicious")
            det_missing = pc.or_kleene(pc.is_null(det), pc.equal(det, "-"))
            label = pc.if_else(det_missing, pc.if_else(is_mal, "Malicious", "Benign"), det)
            uniq = pc.unique(label)
            cats = pa.array([iot23_category(u) for u in uniq.to_pylist()])
            category = pc.take(cats, pc.index_in(label, value_set=uniq))
            cols = {c: (tunnel if c == "tunnel_parents" else tbl[c]) for c in IOT23_OUT}
            if keep_uid:
                cols = {"uid": tbl["uid"], **cols}
            cols.update(label=label, category=category, is_attack=pc.cast(is_mal, pa.int8()))
            out.write(pa.table(cols), fid)
        if bad[0] - 1 > 0:   # the trailing '#close' line is always rejected
            out.note(f"{f.parent.parent.name}: skipped {bad[0] - 1} malformed rows")
        print(f"  {f.parent.parent.name}: {out.rows - n0:,} rows ({f.stat().st_size / 1e9:.2f} GB), "
              f"total {out.rows:,}, {time.time() - out.t0:.0f}s", flush=True)
    out.note("label = detailed-label ('-' -> Benign/Malicious); category groups C&C-*, "
             "PartOfAHorizontalPortScan* (PortScan), Okiru*, etc.; is_attack = (label column == Malicious)")


# --------------------------------------------------------------------------- MQTT-IoT-IDS2020
MQTT_DIR = DS / "MQTT-IoT-IDS2020"
MQTT_LABEL = {"normal": ("Normal", "Benign"), "mqtt_bruteforce": ("MQTT_BruteForce", "BruteForce"),
              "sparta": ("Sparta_SSH_BruteForce", "BruteForce"), "scan_A": ("Scan_A", "Scan"),
              "scan_sU": ("Scan_sU", "Scan")}


def build_mqtt(out, kind):
    for f in sorted((MQTT_DIR / kind).glob(f"{kind}_*.csv")):
        fid = out.add_file(f)
        attack = f.stem[len(kind) + 1:]
        lab, cat = MQTT_LABEL[attack]
        df = pd.read_csv(f, low_memory=False)
        att = df["is_attack"].astype("int8")
        if attack == "normal" and att.any():
            out.note(f"{f.name}: {int(att.sum())} rows marked is_attack=1 in the normal capture")
        n_benign = int((att == 0).sum()) if attack != "normal" else 0
        if n_benign:
            out.note(f"{f.name}: {n_benign} of {len(df)} flows have is_attack=0 -> labelled Normal")
        df["label"] = np.where(att == 1, lab, "Normal")
        df["category"] = np.where(att == 1, cat, "Benign")
        df["is_attack"] = att
        for c in ("prt_src", "prt_dst"):
            df[c] = parse_port(df[c])
        for c in df.columns:
            if c not in ("ip_src", "ip_dst", "prt_src", "prt_dst", "label", "category", "is_attack"):
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        out.write(pa.Table.from_pandas(df, preserve_index=False), fid)
    out.note("label from file name for is_attack=1 flows, Normal for is_attack=0 flows")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="unsw,mqtt,bot,iot23")
    ap.add_argument("--keep-uid", action="store_true", help="IoT-23: keep the Zeek uid column")
    args = ap.parse_args()
    todo = args.datasets.split(",")
    unsw_ids = ["srcip", "sport", "dstip", "dsport", "Stime", "Ltime"]
    if "unsw" in todo:
        run(Out("UNSW-NB15", "UNSW-NB15_[1-4].csv", unsw_ids, ["proto", "state", "service"]), build_unsw_full)
        for split, fname in (("trainset", "UNSW_NB15_training-set.csv"), ("testset", "UNSW_NB15_testing-set.csv")):
            run(Out(f"UNSW-NB15_{split}", fname, ["id"], ["proto", "state", "service"]),
                lambda o, fn=fname: build_unsw_split(o, fn))
    if "mqtt" in todo:
        for kind in ("biflow", "uniflow"):
            run(Out(f"MQTT-IoT-IDS2020_{kind}", f"{kind}/*.csv", ["ip_src", "ip_dst", "prt_src", "prt_dst"],
                    ["proto"]), lambda o, k=kind: build_mqtt(o, k))
    if "bot" in todo:
        run(Out("BoT-IoT", "UNSW_2018_IoT_Botnet_Dataset_*.csv",
                ["pkSeqID", "stime", "ltime", "seq", "saddr", "sport", "daddr", "dport",
                 "smac", "dmac", "soui", "doui", "sco", "dco"], ["flgs", "proto", "state"]), build_bot)
    if "iot23" in todo:
        run(Out("IoT-23", "*/bro/conn.log.labeled", ["uid", "ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p"],
                ["proto", "service", "conn_state", "history", "local_orig", "local_resp", "tunnel_parents"]),
            lambda o: build_iot23(o, args.keep_uid))


if __name__ == "__main__":
    main()
