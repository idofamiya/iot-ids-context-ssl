#!/usr/bin/env python
"""Combine the CICIoT2023 per-attack CSV folders into one labelled Parquet file.

Input layout: <root>/<attack_folder>/*.csv  (folder name = fine-grained label)
Output columns:
    39 flow features (float32 by default)
    label      - 34 classes (33 attacks + Benign)
    category   - 8 classes (7 attack categories + Benign), as in the CICIoT2023 paper
    is_attack  - 0 = benign, 1 = attack
    file_id    - index into the <out>.files.csv manifest (useful for leakage-aware splits)

Usage:
    python build_parquet.py --root ~/datasets/CICIoT2023 --out ~/datasets/CICIoT2023.parquet
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

BENIGN_FOLDER = "Benign_Final"

# Folder names that don't follow the "<Category>-<Attack>" prefix convention.
SPECIAL_CATEGORY = {
    "VulnerabilityScan": "Recon",
    "MITM-ArpSpoofing": "Spoofing",
    "DNS_Spoofing": "Spoofing",
    "DictionaryBruteForce": "BruteForce",
    "SqlInjection": "Web",
    "CommandInjection": "Web",
    "Backdoor_Malware": "Web",
    "Uploading_Attack": "Web",
    "XSS": "Web",
    "BrowserHijacking": "Web",
}
PREFIX_CATEGORY = {"DDoS-": "DDoS", "DoS-": "DoS", "Recon-": "Recon", "Mirai-": "Mirai"}

# Expected number of classes per category in the paper (sanity check).
EXPECTED = {"DDoS": 12, "DoS": 4, "Recon": 5, "Web": 6, "BruteForce": 1, "Spoofing": 2, "Mirai": 3}


def label_and_category(folder):
    if folder == BENIGN_FOLDER:
        return "Benign", "Benign"
    if folder in SPECIAL_CATEGORY:
        return folder, SPECIAL_CATEGORY[folder]
    for prefix, cat in PREFIX_CATEGORY.items():
        if folder.startswith(prefix):
            return folder, cat
    raise ValueError(f"Unknown CICIoT2023 folder '{folder}': add it to SPECIAL_CATEGORY")


def read_header(path):
    with open(path, "r", newline="") as f:
        return next(csv.reader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="~/datasets/CICIoT2023")
    ap.add_argument("--out", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--float64", action="store_true", help="keep features as float64 (default float32)")
    ap.add_argument("--row-group", type=int, default=1_000_000)
    args = ap.parse_args()

    root = Path(os.path.expanduser(args.root))
    out = Path(os.path.expanduser(args.out))
    ftype = pa.float64() if args.float64 else pa.float32()

    folders = sorted(d for d in root.iterdir() if d.is_dir() and any(d.glob("*.csv")))
    files = [(d, f) for d in folders for f in sorted(d.glob("*.csv"))]
    if not files:
        sys.exit(f"No CSV files under {root}")

    # Validate folder -> category mapping before doing any heavy work.
    mapping = {d.name: label_and_category(d.name) for d in folders}
    per_cat = Counter(cat for _, cat in mapping.values() if cat != "Benign")
    for cat, n in EXPECTED.items():
        if per_cat.get(cat, 0) != n:
            print(f"WARNING: category {cat} has {per_cat.get(cat, 0)} attack classes, paper lists {n}")

    features = read_header(files[0][1])
    for _, f in files:
        if read_header(f) != features:
            sys.exit(f"Header mismatch in {f}\n  expected {features}\n  got      {read_header(f)}")
    print(f"{len(folders)} folders, {len(files)} CSV files, {len(features)} feature columns")

    schema = pa.schema(
        [pa.field(c, ftype) for c in features]
        + [pa.field("label", pa.string()), pa.field("category", pa.string()),
           pa.field("is_attack", pa.int8()), pa.field("file_id", pa.int16())]
    )
    convert = pacsv.ConvertOptions(column_types={c: ftype for c in features})
    # A few source files end mid-row (truncated last line). Skip such rows but record them.
    skipped = []

    def on_bad_row(row):
        skipped.append((current_file[0], row.number, row.actual_columns))
        return "skip"

    current_file = [None]
    parse = pacsv.ParseOptions(invalid_row_handler=on_bad_row)

    tmp = out.with_suffix(out.suffix + ".tmp")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    label_rows, cat_rows, manifest = Counter(), Counter(), []
    nonfinite = Counter()
    t0 = time.time()
    try:
        for file_id, (d, f) in enumerate(files):
            label, cat = mapping[d.name]
            current_file[0] = f"{d.name}/{f.name}"
            tbl = pacsv.read_csv(f, parse_options=parse, convert_options=convert)
            n = tbl.num_rows
            for c in features:
                bad = n - (pc.sum(pc.is_finite(tbl[c])).as_py() or 0)
                if bad:
                    nonfinite[c] += bad
            tbl = (tbl.append_column("label", pa.array([label] * n, pa.string()))
                      .append_column("category", pa.array([cat] * n, pa.string()))
                      .append_column("is_attack", pa.array([0 if cat == "Benign" else 1] * n, pa.int8()))
                      .append_column("file_id", pa.array([file_id] * n, pa.int16())))
            writer.write_table(tbl.cast(schema), row_group_size=args.row_group)
            label_rows[label] += n
            cat_rows[cat] += n
            manifest.append((file_id, d.name, f.name, n))
            if (file_id + 1) % 25 == 0 or file_id + 1 == len(files):
                print(f"  {file_id + 1}/{len(files)} files, {sum(label_rows.values()):,} rows, {time.time() - t0:.0f}s",
                      flush=True)
    except BaseException:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise
    writer.close()
    tmp.replace(out)

    man_path = out.with_suffix(".files.csv")
    with open(man_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file_id", "folder", "file", "rows"])
        w.writerows(manifest)

    total = sum(label_rows.values())
    print(f"\nWrote {out} ({out.stat().st_size / 1e9:.2f} GB, {total:,} rows) in {time.time() - t0:.0f}s")
    print(f"Manifest: {man_path}")
    print("\nRows per category:")
    for cat, n in cat_rows.most_common():
        print(f"  {cat:<12} {n:>12,}  {100 * n / total:6.2f}%")
    print("\nRows per label:")
    for lab, n in label_rows.most_common():
        print(f"  {lab:<26} {mapping_cat(mapping, lab):<11} {n:>12,}")
    if skipped:
        print(f"\nSkipped {len(skipped)} malformed row(s) (wrong column count):")
        for name, _, ncols in skipped:
            print(f"  {name}: {ncols} of {len(features)} columns (truncated row)")
    if nonfinite:
        print("\nNon-finite values (NaN/inf) per column:", dict(nonfinite))
    else:
        print("\nNo NaN/inf values in features.")


def mapping_cat(mapping, label):
    for lab, cat in mapping.values():
        if lab == label:
            return cat
    return "?"


if __name__ == "__main__":
    main()
