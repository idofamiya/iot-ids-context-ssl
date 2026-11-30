#!/usr/bin/env python
"""Benign generalisation with windows on CICIoT2023 (REPORT 6.19): leave-one-benign-capture-out,
binary task, per-row voting vs window models vs per-row models with window context.

Same windows as window.py (6.15): W consecutive rows of one capture file, label-pure, up to --cap
windows per label. Attack windows use baselines.file_split (with --test-cap, as in 6.7); benign windows
use leave-one-capture-out: in each fold ALL windows of one benign capture are test and all windows
of the other benign captures are train. The attack test set is the same in every fold.

Models (XGBoost, --xgb-rounds, binary:logistic), each with class weighting none / sqrt / bal
(sample weight 1/sqrt(n_class) resp. 1/n_class, mean 1):
  row    - per-row model trained on min(W, --rows-per-window) random rows of every training window,
           decision on the first row of a test window.
  vote   - the same row model applied to every row of a test window, mean attack probability.
  window - per-feature mean/std/min/max over the W rows (4 x d features).
  ctx    - per-row model on [row features, window aggregates] (5 x d), trained on the same rows as
           `row`, applied to every row of a test window, mean probability (6.17-style context + voting).
  ens    - mean of the vote and window probabilities.
Metrics per fold: macro-F1 and benign/attack recall at threshold 0.5, AUROC, and benign recall at
attack recall 0.99 / 0.999 (threshold read off the test attack scores: a ranking metric, not a
deployable threshold).

Usage: python benign_window.py --seed 42 --out results/benign_win_s42
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

import baselines as B


def weights(y, mode):
    if mode == "none":
        return None
    cnt = np.bincount(y, minlength=2).astype(np.float64)
    p = 0.5 if mode == "sqrt" else 1.0
    w = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1) ** p, 0.0)
    w = w[y]
    return w / w.mean()


def ranking(score, y):
    """AUROC and benign recall at fixed attack recall (y=1 attack)."""
    s_a, s_b = score[y == 1], score[y == 0]
    out = dict(auroc=float(roc_auc_score(y, score)))
    for r in (0.99, 0.999):
        t = np.quantile(s_a, 1 - r)  # attack windows with score >= t are caught
        out[f"benignR@attR{r}"] = float((s_b < t).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--drop", default="IAT,Number")
    ap.add_argument("--windows", default="1,10,100")
    ap.add_argument("--cap", type=int, default=10000, help="max windows per label")
    ap.add_argument("--rows-per-window", type=int, default=10)
    ap.add_argument("--weights", default="none,sqrt,bal")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--test-cap", type=float, default=0.3)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=500000, help="rows per predict chunk for ctx")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "benign_window.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    data = os.path.expanduser(args.data)
    pf = pq.ParquetFile(data)
    meta_json, _ = B.resolve_meta(data, "auto")
    num_cols, _ = B.choose_columns(pf.schema_arrow.names, meta_json, [c for c in args.drop.split(",") if c])
    d = len(num_cols)
    fname = B.read_file_names(data)
    groups, start = [], 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        t = pf.read_row_group(g, columns=["file_id", "label", "category", "is_attack"]).slice(0, 1).to_pylist()[0]
        groups.append(dict(g=g, start=start, n=n, **t))
        start += n
    labels = sorted({x["label"] for x in groups})
    Ws = [int(w) for w in args.windows.split(",")]
    cws = args.weights.split(",")
    results = []
    for W in Ws:
        t0 = time.time()
        rng = np.random.default_rng(args.seed + W)
        gi_l, wk_l = [], []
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
        wmeta = pd.DataFrame({c: [groups[i][c] for i in gi] for c in ["label", "category", "is_attack", "file_id"]})
        wstart = np.array([groups[i]["start"] for i in gi]) + wk * W
        test_attack, plan = B.file_split(wmeta, wstart, data, args.test_size, args.min_files, args.seed, cap=args.test_cap)
        y = wmeta["is_attack"].to_numpy().astype(int)
        fid = wmeta["file_id"].to_numpy().astype(int)
        benign = y == 0
        bfiles = sorted(set(fid[benign].tolist()))
        # ---- read: window aggregates + training rows (rows_per_window per window) + all rows of every window
        # (test status depends on the fold, so all W rows are kept for scoring; training uses the subsample)
        Xw = np.empty((len(gi), 4 * d), dtype=np.float32)
        all_X, all_w, sub = [], [], []
        for i in np.unique(gi):
            idx = np.flatnonzero(gi == i)
            X = pf.read_row_group(groups[i]["g"], columns=num_cols).to_pandas().to_numpy(dtype=np.float32)
            X[~np.isfinite(X)] = np.nan
            blocks = np.stack([X[k * W:(k + 1) * W] for k in wk[idx]])
            with np.errstate(all="ignore"):
                Xw[idx] = np.concatenate([np.nanmean(blocks, 1), np.nanstd(blocks, 1),
                                          np.nanmin(blocks, 1), np.nanmax(blocks, 1)], 1)
            for j, b in zip(idx, blocks):
                m = np.zeros(W, bool); m[rng.choice(W, size=min(W, args.rows_per_window), replace=False)] = True
                all_X.append(b); all_w.append(np.full(W, j)); sub.append(m)
        all_X, all_w, sub = np.concatenate(all_X), np.concatenate(all_w), np.concatenate(sub)
        first = np.r_[True, all_w[1:] != all_w[:-1]]  # first row of every window
        log(f"\nW={W}: {len(gi):,} windows ({benign.sum():,} benign in {len(bfiles)} captures, "
            f"{(test_attack & ~benign).sum():,} attack test), {len(all_X):,} rows; read {time.time() - t0:.0f}s")
        for f in bfiles:
            test = (test_attack & ~benign) | (benign & (fid == f))
            tr_rows = sub & ~test[all_w]
            te_rows = test[all_w]
            te_idx = np.flatnonzero(test)
            pos = np.searchsorted(te_idx, all_w[te_rows])  # owning test window of every test row
            nrow = np.bincount(pos, minlength=len(te_idx))
            yte = y[test]
            cname = fname.get(f, str(f))
            log(f"  fold {cname}: train {(~test).sum():,} windows ({(benign & ~test).sum():,} benign), "
                f"test {test.sum():,} ({(benign & test).sum():,} benign)")
            for cw in cws:
                mk = lambda: XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1,
                                           tree_method="hist", n_jobs=args.threads, random_state=args.seed,
                                           objective="binary:logistic")
                scores, secs = {}, {}
                t1 = time.time()
                clf = mk(); clf.fit(Xw[~test], y[~test], sample_weight=weights(y[~test], cw))
                scores["window"] = clf.predict_proba(Xw[test])[:, 1]; secs["window"] = time.time() - t1
                t1 = time.time()
                yr = y[all_w[tr_rows]]
                clf = mk(); clf.fit(all_X[tr_rows], yr, sample_weight=weights(yr, cw))
                P = clf.predict_proba(all_X[te_rows])[:, 1]
                scores["vote"] = np.bincount(pos, weights=P, minlength=len(te_idx)) / nrow
                scores["row"] = P[first[te_rows]]
                secs["row"] = secs["vote"] = time.time() - t1
                if W > 1:
                    t1 = time.time()
                    tr_i = np.flatnonzero(tr_rows)
                    clf = mk(); clf.fit(np.hstack([all_X[tr_i], Xw[all_w[tr_i]]]), yr, sample_weight=weights(yr, cw))
                    te_i = np.flatnonzero(te_rows)
                    Pc = np.concatenate([clf.predict_proba(np.hstack([all_X[c], Xw[all_w[c]]]))[:, 1]
                                         for c in np.array_split(te_i, max(1, len(te_i) // args.chunk))])
                    scores["ctx"] = np.bincount(pos, weights=Pc, minlength=len(te_idx)) / nrow
                    secs["ctx"] = time.time() - t1
                    scores["ens"] = (scores["vote"] + scores["window"]) / 2
                    secs["ens"] = secs["vote"] + secs["window"]
                for model, s in scores.items():
                    if W == 1 and model == "vote":
                        continue  # identical to row
                    p = (s >= 0.5).astype(int)
                    r = dict(W=W, fold=cname, model=model, class_weight=cw,
                             train_windows=int((~test).sum()), test_windows=int(test.sum()),
                             test_benign=int((yte == 0).sum()),
                             macro_f1=float(f1_score(yte, p, average="macro")),
                             benign_recall=float((p[yte == 0] == 0).mean()),
                             attack_recall=float((p[yte == 1] == 1).mean()),
                             seconds=round(secs[model], 1), **ranking(s, yte))
                    results.append(r)
                    log(f"    W={W:<4} {model:<6}[{cw:<4}] F1={r['macro_f1']:.4f} benR={r['benign_recall']:.4f} "
                        f"attR={r['attack_recall']:.4f} AUC={r['auroc']:.4f} "
                        f"benR@.99={r['benignR@attR0.99']:.4f} benR@.999={r['benignR@attR0.999']:.4f} {r['seconds']:.0f}s")
        (out / "benign_window.json").write_text(json.dumps(dict(args=vars(args), features=num_cols, split_plan=plan,
                                                                results=results), indent=1))
    log(f"\nbenign_window.json in {out.resolve()}")


if __name__ == "__main__":
    main()
