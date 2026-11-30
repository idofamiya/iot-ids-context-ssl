#!/usr/bin/env python
"""Mixed-window context on BoT-IoT (REPORT 6.17): does the DoS vs DDoS gain of 6.15 survive when
windows are real time slices that mix benign and attack flows?

6.15 used label-pure CICIoT2023 windows (an upper bound). BoT-IoT has real timestamps (stime) and
host IDs (saddr/daddr), and its captures are time-ordered, so a time slice holds whatever traffic was
on the network at that moment (28% of flows share a 1 s slice with another label, 73% a 10 s slice).

Every FLOW is classified (per-flow labels, as a deployed detector would need). Its features are
  * row:   its own flow features (meta feature_columns + categoricals flgs/proto/state)
  * + label-free context of the flows around it, computed over ALL flows of its file
    (before sampling), never using labels:
      slice<D>: all flows with stime in the same D-second bin
      host<D>:  flows in the same bin with the same daddr (dst) and with the same saddr (src)
    per group: log #flows, log #distinct saddr / daddr / sport / dport, mean / std of
    log1p(pkts, bytes, rate) and dur, share of tcp / udp.
Feature sets: row, slice<D>, host<D>, all<D> (= slice + host) for D in --deltas.

Sampling: up to --cap flows per label (all of the rare ones). Split: baselines.file_split on the
sampled flows (whole files held out for labels in >= 4 files, else in-file block split).
XGBoost, fixed --xgb-rounds, class weighting none / sqrt. Reports macro-F1, benign / attack recall,
DoS->DDoS and DDoS->DoS (category task), and how many test flows sit in mixed groups.

--mode trailing (REPORT 6.18): causal context instead of fixed bins - each flow sees only the flows of
its group with stime in (t - D, t] up to itself, so nothing after the flow is used (deployable).

Usage: python mixed_window.py --seed 42 --out results/mixed_bot_s42
       python mixed_window.py --mode trailing --seed 42 --out results/trail_bot_s42
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

import baselines as B

CTX_LOG = ["pkts", "bytes", "rate"]
CTX_RAW = ["dur"]
IDS = ["stime", "saddr", "daddr", "sport", "dport"]


def class_weights(y, k):
    cnt = np.bincount(y, minlength=k).astype(np.float64)
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(cnt, 1)), 0.0)
    return (w / w[cnt > 0].mean())[y]


def n_distinct(key, codes, G):
    """number of distinct codes per group key (both int arrays)."""
    m = np.int64(codes.max()) + 1
    pair = np.unique(key.astype(np.int64) * m + codes)
    return np.bincount(pair // m, minlength=G)


def context(df, deltas, lab_codes):
    """label-free context features for every row of one file, plus a 'mixed group' flag per
    (key, delta) computed from labels (diagnostic only, never a feature)."""
    st = df["stime"].to_numpy(np.float64)
    codes = {c: pd.factorize(df[c].astype(str))[0].astype(np.int64) for c in ["saddr", "daddr", "sport", "dport"]}
    vals = {c: np.log1p(np.clip(df[c].to_numpy(np.float64), 0, None)) for c in CTX_LOG}
    vals.update({c: np.nan_to_num(df[c].to_numpy(np.float64)) for c in CTX_RAW})
    proto = df["proto"].astype(str).to_numpy()
    shares = {p: (proto == p).astype(np.float64) for p in ["tcp", "udp"]}
    feats, mixed = {}, {}
    for D in deltas:
        b = np.floor(st / D).astype(np.int64)
        b -= b.min()
        for kname in ["slice", "dst", "src"]:
            if kname == "slice":
                key = pd.factorize(b)[0]
            else:
                a = codes["daddr" if kname == "dst" else "saddr"]
                key = pd.factorize(b * (np.int64(a.max()) + 1) + a)[0]
            G = int(key.max()) + 1
            n = np.bincount(key, minlength=G).astype(np.float64)
            f = {"n": np.log1p(n)}
            for c, cc in codes.items():
                if (kname, c) in [("dst", "daddr"), ("src", "saddr")]:
                    continue
                f[f"nu_{c}"] = np.log1p(n_distinct(key, cc, G))
            for c, v in vals.items():
                s, s2 = np.bincount(key, v, G), np.bincount(key, v * v, G)
                m = s / n
                f[f"mean_{c}"] = m
                f[f"std_{c}"] = np.sqrt(np.maximum(s2 / n - m * m, 0))
            for p, v in shares.items():
                f[f"share_{p}"] = np.bincount(key, v, G) / n
            for name, arr in f.items():
                feats[f"{kname}{D}_{name}"] = arr[key].astype(np.float32)
            mixed[f"{kname}{D}"] = (n_distinct(key, lab_codes, G) > 1)[key]
    return feats, mixed


def trailing(df, deltas, lab_codes, loc):
    """Causal context (REPORT 6.18): for the flows at rows `loc`, statistics over the flows of the same
    group (slice = all flows, dst = same daddr, src = same saddr) with stime in (t - D, t] that come
    at or before the flow in time order. Same feature names as context(). Exact distinct counts:
    in the sorted group, value at position j is new in window [lo, i] iff its previous occurrence
    (same group and value) lies before lo."""
    st = df["stime"].to_numpy(np.float64)
    st = st - st.min()
    N = len(st)
    codes = {c: pd.factorize(df[c].astype(str))[0].astype(np.int64) for c in ["saddr", "daddr", "sport", "dport"]}
    codes["__label"] = lab_codes.astype(np.int64)
    vals = {c: np.log1p(np.clip(df[c].to_numpy(np.float64), 0, None)) for c in CTX_LOG}
    vals.update({c: np.nan_to_num(df[c].to_numpy(np.float64)) for c in CTX_RAW})
    proto = df["proto"].astype(str).to_numpy()
    shares = {p: (proto == p).astype(np.float64) for p in ["tcp", "udp"]}
    feats, mixed = {}, {}
    ar = np.arange(N)
    for kname in ["slice", "dst", "src"]:
        key = np.zeros(N, np.int64) if kname == "slice" else codes["daddr" if kname == "dst" else "saddr"]
        order = np.lexsort((ar, st, key))  # by group, then time, then file order
        ks, ts = key[order], st[order]
        span = ts.max() + max(deltas) + 1.0
        s2 = ks * span + ts
        pos = np.empty(N, np.int64); pos[order] = ar
        q = pos[loc]
        csum = lambda v: np.concatenate([[0.0], np.cumsum(v[order])])
        P = {c: (csum(v), csum(v * v)) for c, v in vals.items()}
        S = {p: csum(v) for p, v in shares.items()}
        prev = {}
        for c, cc in codes.items():
            if (kname, c) in [("dst", "daddr"), ("src", "saddr")]:
                continue
            co = cc[order]
            o2 = np.lexsort((ar, co, ks))  # positions sorted by (group, value), time order kept
            same = (ks[o2][1:] == ks[o2][:-1]) & (co[o2][1:] == co[o2][:-1])
            p = np.full(N, -1, np.int64)
            p[o2[1:][same]] = o2[:-1][same]
            prev[c] = p
        for D in deltas:
            lo = np.searchsorted(s2, s2[q] - D, side="right")
            hi = q + 1  # exclusive
            n = (hi - lo).astype(np.float64)
            f = {"n": np.log1p(n)}
            for c, p in prev.items():
                nu = np.fromiter((np.count_nonzero(p[a:b] < a) for a, b in zip(lo, hi)), np.int64, len(q))
                if c == "__label":
                    mixed[f"{kname}{D}"] = nu > 1
                else:
                    f[f"nu_{c}"] = np.log1p(nu)
            for c, (s, s_2) in P.items():
                m = (s[hi] - s[lo]) / n
                f[f"mean_{c}"] = m
                f[f"std_{c}"] = np.sqrt(np.maximum((s_2[hi] - s_2[lo]) / n - m * m, 0))
            for p_, s in S.items():
                f[f"share_{p_}"] = (s[hi] - s[lo]) / n
            for name, arr in f.items():
                feats[f"{kname}{D}_{name}"] = arr.astype(np.float32)
    # same column order as context(): delta-major
    order_names = [f"{k}{D}_" for D in deltas for k in ["slice", "dst", "src"]]
    feats = {k: feats[k] for pre in order_names for k in feats if k.startswith(pre)}
    return feats, mixed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/BoT-IoT.parquet")
    ap.add_argument("--deltas", default="1,10", help="time-slice widths in seconds")
    ap.add_argument("--mode", choices=["fixed", "trailing"], default="fixed",
                    help="fixed D-second bins (6.17) or causal trailing windows (t-D, t] (6.18)")
    ap.add_argument("--cap", type=int, default=50000, help="max flows per label")
    ap.add_argument("--tasks", default="binary,category,label")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "mixed.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0 = time.time()
    data = os.path.expanduser(args.data)
    pf = pq.ParquetFile(data)
    meta_json, _ = B.resolve_meta(data, "auto")
    num_cols, cat_cols = B.choose_columns(pf.schema_arrow.names, meta_json, [])
    deltas = [int(x) for x in args.deltas.split(",")]
    rng = np.random.default_rng(args.seed)

    # ---- sample flows: up to --cap per label
    lab = pf.read(columns=["label"]).column("label").combine_chunks().dictionary_encode()
    lab_all = lab.indices.to_numpy().astype(np.int64)
    lab_names = lab.dictionary.to_pylist()
    idx = []
    for k in range(len(lab_names)):
        r = np.flatnonzero(lab_all == k)
        idx.append(r if len(r) <= args.cap else rng.choice(r, args.cap, replace=False))
    idx = np.sort(np.concatenate(idx))
    log(f"sampled {len(idx):,} of {len(lab_all):,} flows; per label: "
        + ", ".join(f"{lab_names[k]}={int((lab_all[idx] == k).sum())}" for k in range(len(lab_names))))

    # ---- per file: context over all flows, keep the sampled ones
    cols = num_cols + cat_cols + IDS + ["label", "category", "is_attack", "file_id"]
    parts, ctx_parts, mix_parts, start = [], [], [], 0
    for g in range(pf.metadata.num_row_groups):
        size = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(idx, [start, start + size])
        if hi > lo:
            df = pf.read_row_group(g, columns=cols).to_pandas()
            loc = idx[lo:hi] - start
            if args.mode == "fixed":
                feats, mixed = context(df, deltas, lab_all[start:start + size])
                feats = {k: v[loc] for k, v in feats.items()}
                mixed = {k: v[loc] for k, v in mixed.items()}
            else:
                feats, mixed = trailing(df, deltas, lab_all[start:start + size], loc)
            parts.append(df.iloc[loc][num_cols + cat_cols + ["label", "category", "is_attack", "file_id"]])
            ctx_parts.append(pd.DataFrame(feats))
            mix_parts.append(pd.DataFrame(mixed))
        start += size
    df = pd.concat(parts, ignore_index=True)
    ctx = pd.concat(ctx_parts, ignore_index=True)
    mix = pd.concat(mix_parts, ignore_index=True)
    del parts, ctx_parts, mix_parts
    log(f"context: {ctx.shape[1]} features; read + context {time.time() - t0:.0f}s")

    meta = df[["label", "category", "is_attack", "file_id"]].reset_index(drop=True)
    test, plan = B.file_split(meta, idx, data, args.test_size, args.min_files, args.seed)
    (out / "split_plan.json").write_text(json.dumps(plan, indent=1))
    tr_idx = np.flatnonzero(~test)
    Xcat, cat_info = B.encode_categoricals({c: df[c] for c in cat_cols}, tr_idx, 64)
    Xrow = df[num_cols].to_numpy(np.float32)
    Xrow[~np.isfinite(Xrow)] = np.nan
    Xrow = np.column_stack([Xrow, Xcat]) if Xcat is not None else Xrow
    row_names = num_cols + cat_cols
    log(f"train {(~test).sum():,} / test {test.sum():,} flows")
    for lab_, p_ in plan.items():
        log(f"  {lab_:<30} {p_}")

    # ---- how mixed are the groups (test flows)
    benign = meta["is_attack"].to_numpy().astype(int) == 0
    mixing = {}
    for k in mix.columns:
        m = mix[k].to_numpy()
        mixing[k] = dict(test=float(m[test].mean()), test_benign=float(m[test & benign].mean()),
                         test_attack=float(m[test & ~benign].mean()))
        log(f"  mixed {k:<8}: test {mixing[k]['test']:.3f}  benign {mixing[k]['test_benign']:.3f}  "
            f"attack {mixing[k]['test_attack']:.3f}")

    sets = {"row": []}
    for D in deltas:
        cs = [c for c in ctx.columns if c.startswith(f"slice{D}_")]
        ch = [c for c in ctx.columns if c.startswith((f"dst{D}_", f"src{D}_"))]
        sets[f"slice{D}"], sets[f"host{D}"], sets[f"all{D}"] = cs, ch, cs + ch

    results = []
    for task in args.tasks.split(","):
        y_raw = meta[B.TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        tr_classes = np.unique(y[~test])
        remap = -np.ones(len(classes), int); remap[tr_classes] = np.arange(len(tr_classes))
        k = len(tr_classes)
        te = test & (remap[y] >= 0)
        ytr, yte = remap[y[~test]], remap[y[te]]
        names = list(classes[tr_classes])
        pred_benign = np.isin(names, list(set(y_raw[benign])))
        for cw in ["none", "sqrt"]:
            for fs, ccols in sets.items():
                X = np.column_stack([Xrow, ctx[ccols].to_numpy(np.float32)]) if ccols else Xrow
                t1 = time.time()
                clf = XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1,
                                    tree_method="hist", n_jobs=args.threads, random_state=args.seed,
                                    objective="binary:logistic" if k == 2 else "multi:softprob")
                clf.fit(X[~test], ytr, sample_weight=class_weights(ytr, k) if cw == "sqrt" else None)
                p = clf.predict(X[te])
                pb, tb = pred_benign[p], benign[te]
                r = dict(features=fs, task=task, class_weight=cw, n_classes=int(k),
                         train=int((~test).sum()), test=int(te.sum()),
                         macro_f1=float(f1_score(yte, p, average="macro")),
                         per_class_f1=dict(zip(names, map(float, f1_score(yte, p, average=None, labels=range(k))))),
                         benign_recall=float(pb[tb].mean()) if tb.any() else None,
                         attack_recall=float((~pb[~tb]).mean()) if (~tb).any() else None,
                         seconds=round(time.time() - t1, 1))
                if task == "category":
                    for a, b_ in [("DoS", "DDoS"), ("DDoS", "DoS")]:
                        m_ = yte == names.index(a)
                        r[f"{a}->{b_}"] = float((p[m_] == names.index(b_)).mean()) if m_.any() else None
                    if fs.startswith("all"):
                        fn = row_names + ccols
                        r["top_features"] = B.top_importances(clf, fn, 10)
                results.append(r)
                log(f"  {task:<8} {fs:<7}[{cw}] macroF1={r['macro_f1']:.4f}  benignR={B.fmt(r['benign_recall'])}  "
                    f"attackR={B.fmt(r['attack_recall'])}"
                    + (f"  DoS->DDoS={B.fmt(r.get('DoS->DDoS'))} DDoS->DoS={B.fmt(r.get('DDoS->DoS'))}"
                       if task == "category" else "") + f"  {r['seconds']:.0f}s")
                (out / "mixed.json").write_text(json.dumps(dict(args=vars(args), row_features=row_names,
                                                                context_features=list(ctx.columns),
                                                                categoricals=cat_info, mixing=mixing,
                                                                results=results), indent=1))
    log(f"\nmixed.json in {out.resolve()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
