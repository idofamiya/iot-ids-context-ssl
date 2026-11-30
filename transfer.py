#!/usr/bin/env python
"""Cross-dataset transfer on the shared-v1 feature set (REPORT 6.16).

Datasets: UNSW-NB15, BoT-IoT, IoT-23, MQTT-IoT-IDS2020 biflow (~/datasets/shared/*.parquet, built by
build_shared.py; 12 flow features + proto). Task: binary (is_attack), the only label space they share.

Per seed:
  * sample: up to --per-label rows of every label of every dataset (BoT-IoT has 9,472 benign rows in
    71M, a uniform sample would hold ~0 benign); file split per dataset (baselines.file_split, 20%).
  * preprocessing PER DATASET (fitted on its training rows): signed log1p -> median -> standardise -> clip
    ±10; proto one-hot with a fixed vocabulary (tcp, udp, icmp, other) so all datasets share columns.
  * encoders (labels unused): SCARF on the target's training rows (scarf_T) and SCARF on the pooled
    training rows of all four datasets (scarf_pool). Same architecture/settings as scarf.py.
  * per target T and label fraction of T (--fractions; per class, >= 10 rows):
      xgb_T          XGBoost on T labels (in-domain reference)
      mlp_scratch    MLP from scratch on T labels
      ft_scarf_T     fine-tune SCARF(T)
      ft_scarf_pool  fine-tune SCARF(pool of all 4)
      ft_sup_src     MLP trained supervised on the 3 source datasets (100% labels), then fine-tuned on T
    and zero-shot (no T labels): xgb_src, mlp_src (trained on the 3 sources), each scored on T's test.
  Fixed training budgets (no validation; REPORT 6.12), class weighting --class-weight.

Usage: python transfer.py --seed 42 --out results/transfer_s42
"""
import argparse, json, os, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

import baselines as B
import scarf as S

DATASETS = ["UNSW-NB15", "BoT-IoT", "IoT-23", "MQTT-IoT-IDS2020_biflow"]
PROTO = ["tcp", "udp", "icmp", "other"]


def load_stratified(path, per_label, seed):
    pf = pq.ParquetFile(path)
    vocab, codes = {}, []
    for g in range(pf.metadata.num_row_groups):  # per row group: IoT-23 has 325M rows
        enc = pf.read_row_group(g, columns=["label"]).column(0).combine_chunks().dictionary_encode()
        m = np.array([vocab.setdefault(s, len(vocab)) for s in enc.dictionary.to_pylist()], dtype=np.int32)
        codes.append(m[enc.indices.to_numpy(zero_copy_only=False)])
    codes = np.concatenate(codes)
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(codes):
        r = np.flatnonzero(codes == c)
        idx.append(r if len(r) <= per_label else rng.choice(r, per_label, replace=False))
    idx = np.sort(np.concatenate(idx))
    meta = json.loads(Path(path).with_suffix(".meta.json").read_text())
    cols = meta["feature_columns"] + ["proto", "label", "category", "is_attack", "file_id"]
    parts, start = [], 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(idx, [start, start + n])
        if hi > lo:
            parts.append(pf.read_row_group(g, columns=cols).take(idx[lo:hi] - start))
        start += n
    df = pa.concat_tables(parts).to_pandas()
    X = df[meta["feature_columns"]].to_numpy(dtype=np.float64)
    proto = df["proto"].astype(str).to_numpy()
    return X, proto, df[["label", "category", "is_attack", "file_id"]].reset_index(drop=True), idx


def preprocess(X, proto, tr):
    X = np.sign(X) * np.log1p(np.abs(X))
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X[tr], 0); med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr].mean(0), X[tr].std(0); sd = np.where(sd > 1e-9, sd, 1.0)
    X = np.clip((X - mu) / sd, -10, 10)
    oh = np.stack([proto == p for p in PROTO], 1).astype(np.float64)
    oh[:, -1] = ~oh[:, :-1].any(1)
    return np.hstack([X, oh]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="~/datasets/shared")
    ap.add_argument("--per-label", type=int, default=50000)
    ap.add_argument("--fractions", default="0.01,0.1,1.0")
    ap.add_argument("--class-weight", default="sqrt")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--proj", type=int, default=128)
    ap.add_argument("--corruption", type=float, default=0.6)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--max-epochs", type=float, default=15)
    ap.add_argument("--min-steps", type=int, default=4000)
    ap.add_argument("--max-steps", type=int, default=25000)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.patience, args.evals = 0, 1
    torch.set_num_threads(args.threads)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "transfer.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    D = {}
    for name in DATASETS:
        t0 = time.time()
        path = os.path.join(os.path.expanduser(args.dir), name + ".parquet")
        X, proto, meta, gidx = load_stratified(path, args.per_label, args.seed)
        test, plan = B.file_split(meta, gidx, path, args.test_size, args.min_files, args.seed)
        tr, te = np.flatnonzero(~test), np.flatnonzero(test)
        Xp = preprocess(X, proto, tr)
        y = meta["is_attack"].to_numpy().astype(int)
        D[name] = dict(X=Xp, y=y, tr=tr, te=te, plan=plan)
        log(f"{name}: {len(y):,} rows (train {len(tr):,}: benign {int((y[tr] == 0).sum()):,}; test {len(te):,}: "
            f"benign {int((y[te] == 0).sum()):,}) {time.time() - t0:.0f}s")
    # feature groups for SCARF corruption: 12 numeric + 1 proto group
    d_num = D[DATASETS[0]]["X"].shape[1] - len(PROTO)
    groups = np.array(list(range(d_num)) + [d_num] * len(PROTO))
    cfg = SimpleNamespace(**vars(args))

    def scarf(Xtr, tag):
        t0 = time.time()
        enc, curve, _ = S.pretrain_scarf(Xtr, groups, cfg, lambda m: None)
        log(f"SCARF[{tag}] on {len(Xtr):,} rows: loss {curve[0]:.3f} -> {curve[-1]:.3f} ({time.time() - t0:.0f}s)")
        return enc

    enc_pool = scarf(np.concatenate([D[n]["X"][D[n]["tr"]] for n in DATASETS]), "pool")
    cws = args.class_weight
    mkx = lambda: XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1, tree_method="hist",
                                n_jobs=args.threads, random_state=args.seed, objective="binary:logistic")
    sw = lambda y: S.class_weights(y, 2, cws).numpy()[y] if cws != "none" else None

    def fit_net(body, X, y):
        net = nn.Sequential(body, nn.Linear(args.hidden, 2))
        net, info = S.train_net(net, X, y, X[:0], y[:0], 2, cfg, args.lr, cws)
        return net, info

    def score(name, model, frac, pred, extra=None):
        T = D[name]; yte = T["y"][T["te"]]
        r = dict(target=name, model=model, fraction=frac, macro_f1=float(f1_score(yte, pred, average="macro")),
                 benign_recall=float((pred[yte == 0] == 0).mean()), attack_recall=float((pred[yte == 1] == 1).mean()),
                 **(extra or {}))
        results.append(r)
        log(f"  {name:<24} {model:<14} {frac:>5.0%}  macroF1={r['macro_f1']:.4f}  benignR={r['benign_recall']:.4f}  "
            f"attackR={r['attack_recall']:.4f}")

    results = []
    for name in DATASETS:
        T = D[name]
        src = [n for n in DATASETS if n != name]
        Xs = np.concatenate([D[n]["X"][D[n]["tr"]] for n in src]); ys = np.concatenate([D[n]["y"][D[n]["tr"]] for n in src])
        log(f"\n=== target {name} (sources: {', '.join(src)})")
        # zero-shot
        clf = mkx(); clf.fit(Xs, ys, sample_weight=sw(ys))
        score(name, "xgb_src", 0.0, clf.predict(T["X"][T["te"]]))
        torch.manual_seed(args.seed)
        net_src, _ = fit_net(S.mlp(Xs.shape[1], args.hidden, args.layers), Xs, ys)
        score(name, "mlp_src", 0.0, S.apply(net_src, T["X"][T["te"]]).argmax(1))
        enc_T = scarf(T["X"][T["tr"]], name)
        for frac in [float(f) for f in args.fractions.split(",")]:
            rng = np.random.default_rng(args.seed)
            fit = S.label_subset(T["tr"], T["y"], frac, args.min_per_class, rng)
            Xf, yf, Xte = T["X"][fit], T["y"][fit], T["X"][T["te"]]
            clf = mkx(); clf.fit(Xf, yf, sample_weight=sw(yf))
            score(name, "xgb_T", frac, clf.predict(Xte), dict(train_rows=int(len(fit))))
            for model, body in [("mlp_scratch", None), ("ft_scarf_T", enc_T), ("ft_scarf_pool", enc_pool),
                                ("ft_sup_src", net_src[0])]:
                torch.manual_seed(args.seed)
                b = S.mlp(Xf.shape[1], args.hidden, args.layers) if body is None else copy_module(body)
                net, info = fit_net(b, Xf, yf)
                score(name, model, frac, S.apply(net, Xte).argmax(1), dict(train_rows=int(len(fit)), **info))
        (out / "transfer.json").write_text(json.dumps(dict(args=vars(args), results=results,
                                                           plans={n: D[n]["plan"] for n in DATASETS}), indent=1, default=str))
    log(f"\ntransfer.json in {out.resolve()}")


def copy_module(m):
    import copy
    return copy.deepcopy(m)


if __name__ == "__main__":
    main()
