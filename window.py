#!/usr/bin/env python
"""Multi-flow window models on CICIoT2023 (REPORT 6.15): does context from neighbouring rows of the
same capture separate DoS from DDoS (and help benign recall) better than single rows?

A window = W consecutive rows of one capture file (files are single-label, one Parquet row group
each; rows are NOT time-ordered - IAT is not monotonic - so a window is a group of neighbouring
flows of one capture, not a time slice). Windows never cross files and are label-pure, which makes
this an upper bound for context: real traffic windows would mix benign and attack flows.

Per seed and window size W (--windows):
  * candidate windows = non-overlapping blocks [k*W, (k+1)*W) of every file; up to --cap windows per
    label are drawn (all if fewer), so every W sees a similar class balance.
  * split: baselines.file_split on the windows (window start = row position) -> whole files held out,
    labels in < 4 files get the in-file block split (last 20%), as for single rows.
  * window model: XGBoost on per-feature mean/std/min/max over the W rows (4 x 37 features).
  * vote baseline: row-level XGBoost trained on min(W, --rows-per-window) random rows of every training
    window, applied to every row of a test window; the window prediction is the argmax of the mean
    row probability (independent per-row decisions, then aggregated).
  Both with class weighting none and sqrt, fixed --xgb-rounds (as baselines.py). Reports macro-F1,
  benign/attack recall and, for the 8-class task, DoS->DDoS and DDoS->DoS confusion rates.

Usage: python window.py --drop IAT,Number --seed 42 --out results/window_cic_s42
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

import baselines as B


def class_weights(y, k):
    cnt = np.bincount(y, minlength=k).astype(np.float64)
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(cnt, 1)), 0.0)
    return (w / w[cnt > 0].mean())[y]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--drop", default="IAT,Number")
    ap.add_argument("--windows", default="1,10,100")
    ap.add_argument("--cap", type=int, default=10000, help="max windows per label")
    ap.add_argument("--rows-per-window", type=int, default=10, help="training rows per window for the row model")
    ap.add_argument("--tasks", default="binary,category,label")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "window.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    data = os.path.expanduser(args.data)
    pf = pq.ParquetFile(data)
    meta_json, _ = B.resolve_meta(data, "auto")
    num_cols, _ = B.choose_columns(pf.schema_arrow.names, meta_json, [c for c in args.drop.split(",") if c])
    d = len(num_cols)
    # file layout: one row group per file (checked), label per file
    groups = []
    start = 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        t = pf.read_row_group(g, columns=["file_id", "label", "category", "is_attack"]).slice(0, 1).to_pylist()[0]
        groups.append(dict(g=g, start=start, n=n, **t))
        start += n
    fids = pf.read(columns=["file_id"]).column(0).to_numpy()
    for x in groups:
        assert (fids[x["start"]:x["start"] + x["n"]] == x["file_id"]).all(), "row group is not one file"
    del fids
    labels = sorted({x["label"] for x in groups})
    Ws = [int(w) for w in args.windows.split(",")]
    results = []
    for W in Ws:
        t0 = time.time()
        rng = np.random.default_rng(args.seed + W)
        # ---- choose windows (per label cap, proportional draw over the label's windows)
        gi_l, wk_l = [], []  # (group index, window index within file)
        for lab in labels:
            gs = np.array([i for i, x in enumerate(groups) if x["label"] == lab])
            nwin = np.array([groups[i]["n"] // W for i in gs])
            tot = int(nwin.sum())
            take = np.sort(rng.choice(tot, size=min(args.cap, tot), replace=False))
            off = np.concatenate([[0], np.cumsum(nwin)])
            f = np.searchsorted(off, take, side="right") - 1
            gi_l.append(gs[f]); wk_l.append(take - off[f])
        gi, wk = np.concatenate(gi_l), np.concatenate(wk_l)
        o_ = np.lexsort((wk, gi)); gi, wk = gi[o_], wk[o_]
        sel = gi
        wmeta = pd.DataFrame({c: [groups[i][c] for i in gi] for c in ["label", "category", "is_attack", "file_id"]})
        wstart = np.array([groups[i]["start"] for i in gi]) + wk * W
        test, plan = B.file_split(wmeta, wstart, data, args.test_size, args.min_files, args.seed)
        # ---- read files once: window aggregates + rows for the row model
        Xw = np.empty((len(sel), 4 * d), dtype=np.float32)
        row_X, row_w, row_test = [], [], []  # rows, owning window, is-test
        for i in np.unique(gi):
            idx = np.flatnonzero(gi == i)
            X = pf.read_row_group(groups[i]["g"], columns=num_cols).to_pandas().to_numpy(dtype=np.float32)
            X[~np.isfinite(X)] = np.nan
            blocks = np.stack([X[k * W:(k + 1) * W] for k in wk[idx]])  # (nw, W, d)
            with np.errstate(all="ignore"):
                Xw[idx] = np.concatenate([np.nanmean(blocks, 1), np.nanstd(blocks, 1),
                                          np.nanmin(blocks, 1), np.nanmax(blocks, 1)], 1)
            for j, b in zip(idx, blocks):
                if test[j]:
                    rows = b
                else:
                    rows = b[rng.choice(W, size=min(W, args.rows_per_window), replace=False)]
                row_X.append(rows); row_w.append(np.full(len(rows), j)); row_test.append(np.full(len(rows), test[j]))
        row_X, row_w, row_test = np.concatenate(row_X), np.concatenate(row_w), np.concatenate(row_test)
        log(f"\nW={W}: {len(sel):,} windows ({test.sum():,} test), row model: {(~row_test).sum():,} train rows, "
            f"{row_test.sum():,} test rows; read {time.time() - t0:.0f}s")
        if W == Ws[0]:
            (out / "split_plan.json").write_text(json.dumps(plan, indent=1))
        benign_w = wmeta["is_attack"].to_numpy().astype(int) == 0
        for task in args.tasks.split(","):
            y_raw = wmeta[B.TASK_COL[task]].astype(str).to_numpy()
            classes, y = np.unique(y_raw, return_inverse=True)
            tr_classes = np.unique(y[~test])
            remap = -np.ones(len(classes), int); remap[tr_classes] = np.arange(len(tr_classes))
            k = len(tr_classes)
            te = test & (remap[y] >= 0)
            ytr, yte = remap[y[~test]], remap[y[te]]
            names = classes[tr_classes]
            pred_benign = np.isin(names, list(set(y_raw[benign_w])))
            for cw in ["none", "sqrt"]:
                mk = lambda: XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1,
                                           tree_method="hist", n_jobs=args.threads, random_state=args.seed,
                                           objective="binary:logistic" if k == 2 else "multi:softprob")
                preds = {}
                t1 = time.time()
                clf = mk(); clf.fit(Xw[~test], ytr, sample_weight=class_weights(ytr, k) if cw == "sqrt" else None)
                preds["window"] = clf.predict(Xw[te]); tw = time.time() - t1
                t1 = time.time()
                yr = remap[y[row_w[~row_test]]]
                clf = mk(); clf.fit(row_X[~row_test], yr, sample_weight=class_weights(yr, k) if cw == "sqrt" else None)
                te_rows = row_test & te[row_w]
                P = clf.predict_proba(row_X[te_rows])
                if P.ndim == 1:
                    P = np.stack([1 - P, P], 1)
                owner = row_w[te_rows]
                o = np.searchsorted(np.flatnonzero(te), owner)
                acc = np.zeros((te.sum(), k)); np.add.at(acc, o, P)
                preds["vote"] = acc.argmax(1)
                # single-row decision on the first test row of every window (W=1 equivalent at this cap)
                first = np.unique(o, return_index=True)[1]
                preds["row"] = P[first].argmax(1)
                tr_ = time.time() - t1
                for model, p in preds.items():
                    pb = pred_benign[p]; tb = benign_w[te]
                    r = dict(W=W, task=task, model=model, class_weight=cw, n_classes=int(k),
                             train_windows=int((~test).sum()), test_windows=int(te.sum()),
                             macro_f1=float(f1_score(yte, p, average="macro")),
                             benign_recall=float(pb[tb].mean()) if tb.any() else None,
                             attack_recall=float((~pb[~tb]).mean()) if (~tb).any() else None,
                             seconds=round(tw if model == "window" else tr_, 1))
                    if task == "category":
                        nm = list(names)
                        for a, b_ in [("DoS", "DDoS"), ("DDoS", "DoS")]:
                            if a in nm and b_ in nm:
                                m_ = yte == nm.index(a)
                                r[f"{a}->{b_}"] = float((p[m_] == nm.index(b_)).mean()) if m_.any() else None
                    results.append(r)
                    log(f"  W={W:<4} {task:<8} {model:<6}[{cw}] macroF1={r['macro_f1']:.4f}  "
                        f"benignR={B.fmt(r['benign_recall'])}  attackR={B.fmt(r['attack_recall'])}"
                        + (f"  DoS->DDoS={B.fmt(r.get('DoS->DDoS'))} DDoS->DoS={B.fmt(r.get('DDoS->DoS'))}"
                           if task == "category" else "") + f"  {r['seconds']:.0f}s")
        (out / "window.json").write_text(json.dumps(dict(args=vars(args), features=num_cols, results=results), indent=1))
    log(f"\nwindow.json in {out.resolve()}")


if __name__ == "__main__":
    main()
