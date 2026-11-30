#!/usr/bin/env python
"""Random Forest / XGBoost baselines on the combined CICIoT2023 Parquet file.

Tasks:
    binary    - benign vs attack (2 classes)
    category  - Benign + 7 attack categories (8 classes)
    label     - Benign + 33 attacks (34 classes)

Splits (--split):
    random  - stratified random row split. Optimistic: rows of the same capture land in
              both train and test.
    file    - leakage-aware split, decided per fine-grained label:
                * labels with >= --min-files source CSVs: whole files are held out for test
                  (files picked at random until ~test-size of that label's rows are in test)
                * labels with fewer files (the rare classes are mostly a single capture):
                  contiguous block split inside each file - the last test-size fraction of
                  rows (capture order) is test, the rest train
              The same row assignment is used for all three tasks.

Use --drop to remove features (e.g. --drop IAT) for ablations.

Usage:
    python baselines.py --split file --drop IAT --out results/file_noIAT
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

META = {"label", "category", "is_attack", "file_id"}
TASK_COL = {"binary": "is_attack", "category": "category", "label": "label"}


def load_sample(path, n, seed, drop):
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    cols = [c for c in pf.schema_arrow.names if c not in drop]
    missing = set(drop) - set(pf.schema_arrow.names)
    if missing:
        raise SystemExit(f"--drop: unknown column(s) {sorted(missing)}")
    t0 = time.time()
    tbl = pq.read_table(path, columns=cols)
    idx = np.arange(total)
    if n and n < total:
        idx = np.sort(np.random.default_rng(seed).choice(total, size=n, replace=False))
        tbl = tbl.take(idx)
    df = tbl.to_pandas()
    del tbl
    feats = [c for c in df.columns if c not in META]
    X = df[feats].to_numpy(dtype=np.float32)
    X[~np.isfinite(X)] = np.nan  # RF (sklearn >=1.4) and XGBoost both handle NaN
    print(f"Loaded {len(df):,} of {total:,} rows x {len(feats)} features in {time.time() - t0:.0f}s")
    return X, df[["label", "category", "is_attack", "file_id"]].reset_index(drop=True), feats, idx


def read_manifest(data_path):
    man = Path(data_path).with_suffix(".files.csv")
    with open(man, newline="") as fh:
        rows = [(int(r["file_id"]), r["folder"], int(r["rows"])) for r in csv.DictReader(fh)]
    rows.sort()
    start = np.cumsum([0] + [r[2] for r in rows])[:-1]  # global row offset of each file
    return {fid: dict(folder=folder, rows=n, start=int(s)) for (fid, folder, n), s in zip(rows, start)}


def file_split(meta, global_idx, manifest, test_size, min_files, seed):
    """Return boolean test mask over the sampled rows, plus a description per label."""
    rng = np.random.default_rng(seed)
    labels = meta["label"].astype(str).to_numpy()
    fids = meta["file_id"].to_numpy()
    test = np.zeros(len(meta), dtype=bool)
    plan = {}
    for lab in np.unique(labels):
        m = labels == lab
        lab_files = sorted(set(fids[m].tolist()))
        if len(lab_files) >= min_files:
            sizes = {f: manifest[f]["rows"] for f in lab_files}
            order = rng.permutation(lab_files)
            target, chosen, acc = test_size * sum(sizes.values()), [], 0
            for f in order[:-1]:  # always keep >= 1 file for training
                if acc >= target:
                    break
                chosen.append(int(f)); acc += sizes[f]
            test |= m & np.isin(fids, chosen)
            plan[lab] = f"file holdout: {len(chosen)}/{len(lab_files)} files in test"
        else:
            starts = np.array([manifest[f]["start"] for f in fids[m]])
            nrows = np.array([manifest[f]["rows"] for f in fids[m]])
            pos = (global_idx[m] - starts) / nrows  # 0..1 position inside its capture file
            sub = np.zeros(m.sum(), dtype=bool)
            sub[pos >= 1 - test_size] = True
            test[np.where(m)[0][sub]] = True
            plan[lab] = f"block split inside {len(lab_files)} file(s): last {test_size:.0%} of rows in test"
    return test, plan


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
    ap.add_argument("--sample", type=int, default=2_000_000, help="rows to sample (0 = all)")
    ap.add_argument("--split", choices=["random", "file"], default="random")
    ap.add_argument("--min-files", type=int, default=4, help="file split: min CSVs for whole-file holdout")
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
    X, meta, feats, gidx = load_sample(data, args.sample, args.seed, drop)
    print(f"split={args.split}  dropped={drop or 'none'}")

    plan = {}
    if args.split == "file":
        test_mask, plan = file_split(meta, gidx, read_manifest(data), args.test_size, args.min_files, args.seed)
        print(f"File split: {test_mask.sum():,} test rows ({test_mask.mean():.1%})")
        for lab, how in sorted(plan.items()):
            print(f"  {lab:<26} {how}")

    results = []
    for task in args.tasks.split(","):
        y_raw = meta[TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        if args.split == "random":
            counts = np.bincount(y)
            keep = counts[y] >= 2  # stratified split needs >=2 samples per class
            tr_idx, te_idx = train_test_split(np.where(keep)[0], test_size=args.test_size,
                                              stratify=y[keep], random_state=args.seed)
        else:
            tr_idx, te_idx = np.where(~test_mask)[0], np.where(test_mask)[0]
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
        Xtr, Xte = X[tr_idx], X[te_idx]
        print(f"\n=== task={task}: {len(names)} classes, train {len(ytr):,}, test {len(yte):,}")
        for name, model in make_models(args.models.split(","), len(names), args).items():
            t0 = time.time()
            model.fit(Xtr, ytr)
            fit_s = time.time() - t0
            pred = model.predict(Xte)
            r = dict(task=task, model=name, split=args.split, dropped=drop, n_classes=len(names),
                     train_rows=len(ytr), test_rows=len(yte),
                     accuracy=accuracy_score(yte, pred), macro_f1=f1_score(yte, pred, average="macro"),
                     weighted_f1=f1_score(yte, pred, average="weighted"),
                     fit_seconds=round(fit_s, 1), top_features=top_importances(model, feats))
            results.append(r)
            print(f"  {name:<12} acc={r['accuracy']:.4f}  macroF1={r['macro_f1']:.4f}  "
                  f"weightedF1={r['weighted_f1']:.4f}  fit={fit_s:.0f}s  top={r['top_features'][:3]}")
            present = np.unique(np.concatenate([yte, pred]))
            report = classification_report(yte, pred, labels=present, target_names=[str(c) for c in names[present]],
                                           digits=4, zero_division=0)
            (out / f"report_{task}_{name}.txt").write_text(report)

    (out / "baselines.json").write_text(json.dumps(dict(args=vars(args), split_plan=plan, results=results),
                                                   indent=2, default=str))
    print("\nSummary")
    print(f"{'task':<9} {'model':<12} {'classes':>7} {'accuracy':>9} {'macroF1':>8} {'weightF1':>8} {'fit_s':>6}")
    for r in results:
        print(f"{r['task']:<9} {r['model']:<12} {r['n_classes']:>7} {r['accuracy']:>9.4f} "
              f"{r['macro_f1']:>8.4f} {r['weighted_f1']:>8.4f} {r['fit_seconds']:>6.0f}")
    print(f"\nPer-class reports and baselines.json in {out.resolve()}")


if __name__ == "__main__":
    main()
