#!/usr/bin/env python
"""Random Forest / XGBoost baselines on a labelled IoT Parquet file
(CICIoT2023, UNSW-NB15, BoT-IoT, IoT-23, MQTT-IoT-IDS2020; built by build_parquet.py /
build_datasets.py). Every file has the columns label, category, is_attack, file_id.

Tasks:
    binary    - benign vs attack (is_attack)
    category  - coarse classes (category)
    label     - fine-grained classes (label)

Features (--meta):
    auto (default) - use <data>.meta.json if it exists, else all non-label columns (CICIoT2023)
    <path>         - use this meta file
    none           - all non-label columns
    With a meta file, only feature_columns (numeric) and categorical_columns are used;
    id_columns (IPs, ports, timestamps, sequence numbers) are never loaded.
    Categoricals are ordinal-encoded from the TRAINING rows only: levels ordered by train
    frequency, at most --cat-max-levels kept; rarer and unseen levels share one "other"
    code, nulls become NaN.

Splits (--split):
    random  - stratified random row split. Optimistic: rows of the same capture land in
              both train and test.
    file    - leakage-aware split, decided per fine-grained label:
                * labels found in >= --min-files source files: whole files are held out for
                  test (files picked at random until ~test-size of that label's rows are in
                  test). Only that label's rows of a held-out file go to test.
                * labels in fewer files: contiguous block split inside each file - the last
                  test-size fraction of that label's rows (capture order) is test
              The same row assignment is used for all three tasks.
              --test-cap C: a file is skipped if holding it out would put more than C of the
              label's rows in test (if every file alone is too big, the smallest is held out).
    benign-loo - leave one benign capture out, for false-alarm rates on unseen normal traffic.
              Attack rows use the file split (incl. --test-cap). For each capture holding
              >= --loo-min-rows sampled benign rows, one fold puts ALL benign rows of that
              capture in test and all other benign rows in train. Results per fold and
              mean / min over folds. Usually run with --tasks binary.

Every run also reports benign recall (share of benign test rows predicted as any benign
class = 1 - false-alarm rate) and attack recall (attack rows predicted as any attack class).

Use --drop to remove features (e.g. --drop IAT) for ablations.

Usage:
    python baselines.py --split file --drop IAT,Number --out results/file_noIAT_noNumber
    python baselines.py --data ~/datasets/UNSW-NB15.parquet --split file --test-cap 0.3 --out results/unsw_file
    python baselines.py --split benign-loo --tasks binary --test-cap 0.3 --drop IAT,Number --out results/cic_loo
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

META = {"label", "category", "is_attack", "file_id"}
TASK_COL = {"binary": "is_attack", "category": "category", "label": "label"}


def resolve_meta(data, meta_arg):
    if meta_arg == "none":
        return None, None
    path = Path(data).with_suffix(".meta.json") if meta_arg == "auto" else Path(os.path.expanduser(meta_arg))
    if not path.exists():
        if meta_arg == "auto":
            return None, None
        raise SystemExit(f"--meta: {path} not found")
    return json.loads(path.read_text()), str(path)


def choose_columns(schema_names, meta, drop):
    """Return (numeric feature columns, categorical columns) after --drop."""
    if meta is None:
        num, cat = [c for c in schema_names if c not in META], []
    else:
        num, cat = list(meta["feature_columns"]), list(meta.get("categorical_columns", []))
        absent = [c for c in num + cat if c not in schema_names]
        if absent:
            raise SystemExit(f"meta lists columns not in the Parquet file: {absent}")
    unknown = set(drop) - set(num) - set(cat)
    if unknown:
        raise SystemExit(f"--drop: not a feature column: {sorted(unknown)}")
    return [c for c in num if c not in drop], [c for c in cat if c not in drop]


def load_sample(path, n, seed, num_cols, cat_cols):
    """Sample n rows (same rows for the same seed) reading one row group at a time,
    so large files (IoT-23: 325M rows) never have to fit in memory as a whole."""
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    t0 = time.time()
    idx = np.arange(total)
    if n and n < total:
        idx = np.sort(np.random.default_rng(seed).choice(total, size=n, replace=False))
    cols = num_cols + cat_cols + sorted(META)
    parts, start = [], 0
    for g in range(pf.metadata.num_row_groups):
        size = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(idx, [start, start + size])
        if hi > lo:
            parts.append(pf.read_row_group(g, columns=cols).take(idx[lo:hi] - start))
        start += size
    df = pa.concat_tables(parts).to_pandas()
    del parts
    X = df[num_cols].to_numpy(dtype=np.float32)
    X[~np.isfinite(X)] = np.nan  # RF (sklearn >=1.4) and XGBoost both handle NaN
    cats = {c: df[c] for c in cat_cols}
    print(f"Loaded {len(df):,} of {total:,} rows x {len(num_cols)} numeric + {len(cat_cols)} categorical "
          f"features in {time.time() - t0:.0f}s")
    return X, cats, df[["label", "category", "is_attack", "file_id"]].reset_index(drop=True), idx


def encode_categoricals(cats, tr_idx, max_levels):
    """Ordinal codes learned from training rows only. Returns (matrix, level info)."""
    if not cats:
        return None, {}
    out, info = [], {}
    for c, s in cats.items():
        null = s.isna().to_numpy()
        vals = s.astype(str).to_numpy()
        train_vals = vals[tr_idx][~null[tr_idx]]
        uniq, counts = np.unique(train_vals, return_counts=True)
        keep = uniq[np.argsort(-counts, kind="stable")][:max_levels]
        lookup = {v: i for i, v in enumerate(keep)}
        other = len(keep)  # rare-in-train and unseen levels
        codes = np.array([lookup.get(v, other) for v in vals], dtype=np.float32)
        codes[null] = np.nan
        out.append(codes)
        info[c] = dict(train_levels=int(len(uniq)), kept=int(len(keep)),
                       other_share=round(float((codes == other).mean()), 4))
    return np.column_stack(out), info


def within_file_rank(path, global_idx):
    """Row position of each sampled row inside its source file, plus rows per file.
    Computed from the file_id column itself, so it does not assume files are contiguous."""
    fid_all = pq.read_table(path, columns=["file_id"])["file_id"].to_numpy().astype(np.int64)
    file_rows = np.bincount(fid_all)
    order = np.argsort(fid_all, kind="stable")
    first = np.concatenate([[0], np.cumsum(file_rows)[:-1]])
    rank = np.empty(len(fid_all), dtype=np.int64)
    rank[order] = np.arange(len(fid_all)) - np.repeat(first, file_rows)
    return rank[global_idx], file_rows


def pick_holdout(order, sizes, test_size, cap):
    """Files (in random order) to hold out for one label. Without a cap: add files until
    >= test_size of the label's rows are in test (legacy rule, can overshoot). With a cap:
    skip any file that would push the test share above cap; if every file alone is too big,
    hold out the smallest one (whole-file holdout is kept, the cap is then exceeded)."""
    total = sum(sizes.values())
    target, limit = test_size * total, (cap * total if cap else np.inf)
    chosen, acc = [], 0
    for f in order[:-1]:  # always keep >= 1 file for training
        if acc >= target:
            break
        if acc + sizes[f] <= limit:
            chosen.append(int(f)); acc += sizes[f]
    exceeded = False
    if not chosen:
        f = min(order, key=lambda g: sizes[g])
        chosen, acc, exceeded = [int(f)], sizes[f], True
    return chosen, acc / total, exceeded


def file_split(meta, global_idx, path, test_size, min_files, seed, cap=None):
    """Return boolean test mask over the sampled rows, plus a description per label."""
    rng = np.random.default_rng(seed)
    labels = meta["label"].astype(str).to_numpy()
    fids = meta["file_id"].to_numpy().astype(np.int64)
    rank, file_rows = within_file_rank(path, global_idx)
    sampled_per_file = np.bincount(fids, minlength=len(file_rows))
    # files whose sampled rows all carry one label (all of CICIoT2023): for those the legacy
    # rules apply exactly (file size = manifest rows, block position = row position in file)
    labels_per_file = {}
    for f, lab in zip(fids, labels):
        labels_per_file.setdefault(f, set()).add(lab)
    test = np.zeros(len(meta), dtype=bool)
    plan = {}
    for lab in np.unique(labels):
        m = labels == lab
        lab_files = sorted(set(fids[m].tolist()))
        if len(lab_files) >= min_files:
            # estimated rows of this label in each file (exact for single-label files)
            n_lab = np.bincount(fids[m], minlength=len(file_rows))
            sizes = {f: n_lab[f] * file_rows[f] / sampled_per_file[f] for f in lab_files}
            order = rng.permutation(lab_files)
            chosen, share, exceeded = pick_holdout(order, sizes, test_size, cap)
            test |= m & np.isin(fids, chosen)
            plan[lab] = (f"file holdout: {len(chosen)}/{len(lab_files)} files in test ({share:.0%} of rows)"
                         + (" - every file exceeds the cap, smallest held out" if exceeded else ""))
        else:
            rows = np.where(m)[0]
            for f in lab_files:
                r = rows[fids[rows] == f]  # sampled rows of this label in file f, in capture order
                if len(labels_per_file[f]) == 1:
                    pos = rank[r] / file_rows[f]
                else:
                    pos = np.arange(len(r)) / len(r)
                test[r[pos >= 1 - test_size]] = True
            plan[lab] = f"block split inside {len(lab_files)} file(s): last {test_size:.0%} of rows in test"
    return test, plan


def fmt(v):
    return "-" if v is None else f"{v:.4f}"


def read_file_names(data_path):
    """file_id -> source file name, from the <data>.files.csv manifest (empty if missing)."""
    man = Path(data_path).with_suffix(".files.csv")
    if not man.exists():
        return {}
    with open(man, newline="") as fh:
        rows = list(csv.DictReader(fh))
    def short(p):  # IoT-23: .../CTU-IoT-Malware-Capture-44-1/bro/conn.log.labeled -> capture name
        p = Path(p)
        return next((q for q in p.parts if "Capture" in q), p.name)
    return {int(r["file_id"]): short(r["file"]) for r in rows}


def make_models(names, n_classes, args):
    models = {}
    if "rf" in names:
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=args.rf_trees, n_jobs=args.jobs, random_state=args.seed)
    if "xgb" in names:
        models["XGBoost"] = XGBClassifier(
            n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1, tree_method="hist",
            n_jobs=args.jobs, random_state=args.seed,
            objective="binary:logistic" if n_classes == 2 else "multi:softprob")
    return models


def top_importances(model, feats, k=5):
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return []
    order = np.argsort(imp)[::-1][:k]
    return [(feats[i], round(float(imp[i]), 4)) for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--meta", default="auto", help="auto | none | path to a .meta.json (see above)")
    ap.add_argument("--cat-max-levels", type=int, default=64,
                    help="categoricals: most frequent training levels kept; the rest share one code")
    ap.add_argument("--sample", type=int, default=2_000_000, help="rows to sample (0 = all)")
    ap.add_argument("--split", choices=["random", "file", "benign-loo"], default="random")
    ap.add_argument("--min-files", type=int, default=4, help="file split: min CSVs for whole-file holdout")
    ap.add_argument("--test-cap", type=float, default=None,
                    help="file split: max share of a label's rows in test (e.g. 0.3); default: no cap")
    ap.add_argument("--loo-min-rows", type=int, default=1000,
                    help="benign-loo: min sampled benign rows for a capture to become a fold")
    ap.add_argument("--drop", default="", help="comma-separated feature columns to remove, e.g. IAT")
    ap.add_argument("--tasks", default="binary,category,label")
    ap.add_argument("--models", default="rf,xgb")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--rf-trees", type=int, default=100)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = os.path.expanduser(args.data)
    drop = [c.strip() for c in args.drop.split(",") if c.strip()]
    meta_json, meta_path = resolve_meta(data, args.meta)
    num_cols, cat_cols = choose_columns(pq.ParquetFile(data).schema_arrow.names, meta_json, drop)
    X_num, cats, meta, gidx = load_sample(data, args.sample, args.seed, num_cols, cat_cols)
    feats = num_cols + cat_cols
    print(f"data={data}  meta={meta_path or 'none'}  split={args.split}  dropped={drop or 'none'}")
    print(f"numeric: {num_cols}\ncategorical: {cat_cols or 'none'}")

    benign = meta["is_attack"].to_numpy().astype(int) == 0
    fids = meta["file_id"].to_numpy().astype(np.int64)
    plan, folds, fold_info = {}, [(None, None)], {}
    if args.split in ("file", "benign-loo"):
        test_mask, plan = file_split(meta, gidx, data, args.test_size, args.min_files, args.seed, args.test_cap)
        print(f"File split (cap={args.test_cap}): {test_mask.sum():,} test rows ({test_mask.mean():.1%})")
        for lab, how in sorted(plan.items()):
            print(f"  {lab:<26} {how}")
        folds = [(None, test_mask)]
    if args.split == "benign-loo":
        # attack rows keep the file split above; ALL benign rows of one capture are test, all other
        # benign rows train. One fold per capture with >= --loo-min-rows sampled benign rows.
        names_by_fid = read_file_names(data)
        n_ben = np.bincount(fids[benign], minlength=fids.max() + 1)
        fold_files = [int(f) for f in np.nonzero(n_ben >= args.loo_min_rows)[0]]
        small = int(((n_ben > 0) & (n_ben < args.loo_min_rows)).sum())
        if len(fold_files) < 2:
            raise SystemExit(f"benign-loo: only {len(fold_files)} capture(s) with >= {args.loo_min_rows} sampled "
                             f"benign rows (lower --loo-min-rows or raise --sample)")
        print(f"benign-loo: {len(fold_files)} folds; {small} smaller benign capture(s) always in train")
        folds = []
        for f in fold_files:
            fold_info[f] = dict(file=names_by_fid.get(f, str(f)), benign_test_rows=int(n_ben[f]),
                                benign_share=round(float(n_ben[f] / benign.sum()), 4))
            print(f"  fold {f}: {fold_info[f]['file']}  ({n_ben[f]:,} benign rows, "
                  f"{fold_info[f]['benign_share']:.1%} of benign)")
            folds.append((f, (test_mask & ~benign) | (benign & (fids == f))))

    results, cat_info = [], {}
    for task, (fold, fold_mask) in [(t, fm) for fm in folds for t in args.tasks.split(",")]:
        y_raw = meta[TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        benign_classes = set(y_raw[benign])
        if args.split == "random":
            counts = np.bincount(y)
            keep = counts[y] >= 2  # stratified split needs >=2 samples per class
            tr_idx, te_idx = train_test_split(np.where(keep)[0], test_size=args.test_size,
                                              stratify=y[keep], random_state=args.seed)
        else:
            tr_idx, te_idx = np.where(~fold_mask)[0], np.where(fold_mask)[0]
        # XGBoost needs train labels 0..k-1 without gaps; classes absent from train are reported.
        train_classes = np.unique(y[tr_idx])
        absent = sorted(set(np.unique(y[te_idx])) - set(train_classes))
        if absent:
            print(f"[{task}] classes with no training rows (dropped from test): {list(classes[absent])}")
            te_idx = te_idx[np.isin(y[te_idx], train_classes)]
        remap = -np.ones(len(classes), dtype=int)
        remap[train_classes] = np.arange(len(train_classes))
        ytr, yte = remap[y[tr_idx]], remap[y[te_idx]]
        names = classes[train_classes]
        X_cat, cat_info[task] = encode_categoricals(cats, tr_idx, args.cat_max_levels)
        X = X_num if X_cat is None else np.hstack([X_num, X_cat])
        Xtr, Xte = X[tr_idx], X[te_idx]
        if cat_info[task]:
            print(f"[{task}] categorical levels (train / kept / share coded 'other'): " + ", ".join(
                f"{c} {d['train_levels']}/{d['kept']}/{d['other_share']:.2%}" for c, d in cat_info[task].items()))
        fold_tag = "" if fold is None else f" fold={fold}"
        print(f"\n=== task={task}{fold_tag}: {len(names)} classes, train {len(ytr):,}, test {len(yte):,}")
        pred_is_benign_class = np.isin(names, list(benign_classes))
        true_benign = benign[te_idx]
        for name, model in make_models(args.models.split(","), len(names), args).items():
            t0 = time.time()
            model.fit(Xtr, ytr)
            fit_s = time.time() - t0
            pred = model.predict(Xte)
            pb = pred_is_benign_class[pred]  # predicted "benign" (any benign class)
            r = dict(task=task, model=name, split=args.split, fold=fold, dropped=drop, n_classes=len(names),
                     train_rows=len(ytr), test_rows=len(yte),
                     accuracy=accuracy_score(yte, pred), macro_f1=f1_score(yte, pred, average="macro"),
                     weighted_f1=f1_score(yte, pred, average="weighted"),
                     benign_recall=float(pb[true_benign].mean()) if true_benign.any() else None,
                     attack_recall=float((~pb[~true_benign]).mean()) if (~true_benign).any() else None,
                     fit_seconds=round(fit_s, 1), top_features=top_importances(model, feats))
            results.append(r)
            print(f"  {name:<12} acc={r['accuracy']:.4f}  macroF1={r['macro_f1']:.4f}  "
                  f"weightedF1={r['weighted_f1']:.4f}  benignR={fmt(r['benign_recall'])}  "
                  f"attackR={fmt(r['attack_recall'])}  fit={fit_s:.0f}s  top={r['top_features'][:3]}")
            present = np.unique(np.concatenate([yte, pred]))
            report = classification_report(yte, pred, labels=present, target_names=[str(c) for c in names[present]],
                                           digits=4, zero_division=0)
            suffix = "" if fold is None else f"_fold{fold}"
            (out / f"report_{task}_{name}{suffix}.txt").write_text(report)

    (out / "baselines.json").write_text(json.dumps(
        dict(args=vars(args), meta_file=meta_path, numeric_features=num_cols, categorical_features=cat_cols,
             categorical_encoding=cat_info, split_plan=plan, loo_folds=fold_info, results=results),
        indent=2, default=str))
    print("\nSummary")
    print(f"{'task':<9} {'model':<12} {'fold':>5} {'classes':>7} {'accuracy':>9} {'macroF1':>8} {'weightF1':>8} "
          f"{'benignR':>8} {'attackR':>8} {'fit_s':>6}")
    for r in results:
        print(f"{r['task']:<9} {r['model']:<12} {str(r['fold'] if r['fold'] is not None else '-'):>5} "
              f"{r['n_classes']:>7} {r['accuracy']:>9.4f} {r['macro_f1']:>8.4f} {r['weighted_f1']:>8.4f} "
              f"{fmt(r['benign_recall']):>8} {fmt(r['attack_recall']):>8} {r['fit_seconds']:>6.0f}")
    if fold_info:
        print("\nbenign-loo over folds (mean / min):")
        for task in args.tasks.split(","):
            for name in make_models(args.models.split(","), 2, args):
                rs = [r for r in results if r["task"] == task and r["model"] == name]
                mf, br = np.array([r["macro_f1"] for r in rs]), np.array([r["benign_recall"] for r in rs])
                worst = rs[int(br.argmin())]["fold"]
                print(f"  {task:<9} {name:<12} macroF1 {mf.mean():.4f} / {mf.min():.4f}   "
                      f"benign recall {br.mean():.4f} / {br.min():.4f} (worst: {fold_info[worst]['file']})")
    print(f"\nPer-class reports and baselines.json in {out.resolve()}")


if __name__ == "__main__":
    main()
