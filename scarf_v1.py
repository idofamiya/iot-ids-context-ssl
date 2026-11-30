#!/usr/bin/env python
"""SCARF self-supervised pretraining on single flows + label-efficiency evaluation.

Uses exactly the same row sample and file split as baselines.py (load_sample / file_split with
the same --seed, --sample, --drop, --test-cap), so scores are paired with the RF/XGBoost runs.

Pipeline (per seed):
  1. preprocessing, fitted on training rows only: signed log1p -> NaN to train median ->
     standardise (train mean/std) -> clip to [-10, 10]; categoricals one-hot (train levels).
  2. SCARF pretraining (Bahri et al., ICLR 2022) on the TRAINING rows, labels unused:
     each row is corrupted by replacing a random --corruption share of its features with values
     drawn from the empirical marginal (the same feature of a random training row); the
     original row and its corrupted view are pulled together with InfoNCE (symmetric).
     Encoder: --layers x --hidden MLP (BatchNorm + ReLU); pretraining head: 1 hidden layer -> --proj.
  3. evaluation per task (binary / category / label) and per label fraction (--fractions,
     stratified per class with >= --min-per-class rows, same subset for every method):
       scarf_linear  linear classifier on frozen SCARF embeddings
       raw_linear    linear classifier on the preprocessed raw features (control)
       scarf_ft      SCARF encoder + linear head, all fine-tuned
       mlp_scratch   same architecture, random init (supervised control)
       xgb           XGBoost on raw features (same settings as baselines.py)
     Neural models train for a fixed number of steps (no early stopping, no test peeking).

Usage:
    python scarf.py --drop IAT,Number --seed 42 --out results/scarf_cic_s42
    python scarf.py --data ~/datasets/shared/UNSW-NB15.parquet --seed 42 --out results/scarf_unsw_s42
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

import baselines as B


# ---------------------------------------------------------------- preprocessing
def preprocess(X_num, cats, tr_idx, max_levels):
    """Return (float32 matrix, column -> feature-group index, feature names). Fitted on tr_idx only."""
    X = np.sign(X_num) * np.log1p(np.abs(X_num))
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0)
    sd[sd < 1e-6] = 1.0
    X = np.clip((X - mu) / sd, -10, 10).astype(np.float32)
    blocks, groups, names = [X], list(range(X.shape[1])), []
    g = X.shape[1]
    for c, s in cats.items():
        vals = s.astype(str).to_numpy()
        uniq, cnt = np.unique(vals[tr_idx], return_counts=True)
        keep = list(uniq[np.argsort(-cnt, kind="stable")][:max_levels])
        lookup = {v: i for i, v in enumerate(keep)}
        codes = np.array([lookup.get(v, len(keep)) for v in vals])
        oh = np.zeros((len(vals), len(keep) + 1), dtype=np.float32)
        oh[np.arange(len(vals)), codes] = 1.0
        blocks.append(oh)
        groups += [g] * oh.shape[1]
        names += [f"{c}={v}" for v in keep] + [f"{c}=other"]
        g += 1
    return np.hstack(blocks), np.array(groups), names


# ---------------------------------------------------------------- models
def mlp(d_in, hidden, layers):
    mods, d = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU()]
        d = hidden
    return nn.Sequential(*mods)


def pretrain_scarf(Xtr, groups, args, log):
    torch.manual_seed(args.seed)
    n, d = Xtr.shape
    n_groups = int(groups.max()) + 1
    gidx = torch.from_numpy(groups).long()
    enc = mlp(d, args.hidden, args.layers)
    head = nn.Sequential(nn.Linear(args.hidden, args.hidden), nn.BatchNorm1d(args.hidden), nn.ReLU(),
                         nn.Linear(args.hidden, args.proj))
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=args.lr)
    X = torch.from_numpy(Xtr)
    steps_per_epoch = n // args.batch
    curve = []
    t0 = time.time()
    for ep in range(args.pretrain_epochs):
        enc.train(); head.train()
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(steps_per_epoch):
            x = X[perm[b * args.batch:(b + 1) * args.batch]]
            mask = (torch.rand(len(x), n_groups) < args.corruption)[:, gidx]
            xc = torch.where(mask, X[torch.randint(n, (len(x),))], x)
            z1 = F.normalize(head(enc(x)), dim=1)
            z2 = F.normalize(head(enc(xc)), dim=1)
            logits = z1 @ z2.T / args.tau
            tgt = torch.arange(len(x))
            loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        curve.append(tot / steps_per_epoch)
        log(f"  pretrain epoch {ep + 1}/{args.pretrain_epochs}  loss {curve[-1]:.4f}  ({time.time() - t0:.0f}s)")
    return enc, curve, time.time() - t0


@torch.no_grad()
def embed(enc, X, bs=65536):
    enc.eval()
    return torch.cat([enc(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def train_net(net, Xtr, ytr, n_classes, args, steps, lr):
    """Train net (ends in n_classes logits) with Adam for a fixed number of steps."""
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    n = len(X)
    bs = min(args.batch, n)
    net.train()
    perm, p = torch.randperm(n), 0
    for _ in range(steps):
        if p + bs > n:
            perm, p = torch.randperm(n), 0
        i = perm[p:p + bs]; p += bs
        loss = F.cross_entropy(net(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def predict(net, X, bs=65536):
    net.eval()
    return torch.cat([net(torch.from_numpy(X[i:i + bs])).argmax(1) for i in range(0, len(X), bs)]).numpy()


def ft_steps(n, args):
    return int(min(args.ft_steps, max(200, args.ft_max_epochs * n / args.batch)))


# ---------------------------------------------------------------- evaluation helpers
def label_subset(ytr, frac, min_per_class, rng):
    if frac >= 1.0:
        return np.arange(len(ytr))
    out = []
    for c in np.unique(ytr):
        rows = np.where(ytr == c)[0]
        k = min(len(rows), max(min_per_class, int(round(frac * len(rows)))))
        out.append(rng.choice(rows, size=k, replace=False))
    return np.sort(np.concatenate(out))


def score(yte, pred, pred_is_benign_class, true_benign):
    pb = pred_is_benign_class[pred]
    return dict(macro_f1=float(f1_score(yte, pred, average="macro")), accuracy=float(accuracy_score(yte, pred)),
                benign_recall=float(pb[true_benign].mean()) if true_benign.any() else None,
                attack_recall=float((~pb[~true_benign]).mean()) if (~true_benign).any() else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--meta", default="auto")
    ap.add_argument("--cat-max-levels", type=int, default=64)
    ap.add_argument("--sample", type=int, default=2_000_000)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--test-cap", type=float, default=None)
    ap.add_argument("--drop", default="")
    ap.add_argument("--tasks", default="binary,category,label")
    ap.add_argument("--fractions", default="0.01,0.1,1.0")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--methods", default="scarf_linear,raw_linear,scarf_ft,mlp_scratch,xgb")
    # SCARF / network
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--proj", type=int, default=128)
    ap.add_argument("--corruption", type=float, default=0.6)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--ft-steps", type=int, default=4000, help="max steps for scarf_ft / mlp_scratch")
    ap.add_argument("--ft-max-epochs", type=float, default=30, help="cap steps at this many epochs of the subset")
    ap.add_argument("--linear-steps", type=int, default=3000)
    ap.add_argument("--linear-lr", type=float, default=1e-2)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "scarf.log", "w")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    data = os.path.expanduser(args.data)
    drop = [c.strip() for c in args.drop.split(",") if c.strip()]
    meta_json, meta_path = B.resolve_meta(data, args.meta)
    num_cols, cat_cols = B.choose_columns(pq.ParquetFile(data).schema_arrow.names, meta_json, drop)
    X_num, cats, meta, gidx = B.load_sample(data, args.sample, args.seed, num_cols, cat_cols)
    test_mask, plan = B.file_split(meta, gidx, data, args.test_size, args.min_files, args.seed, args.test_cap)
    tr_all, te_all = np.where(~test_mask)[0], np.where(test_mask)[0]
    log(f"data={data} meta={meta_path} dropped={drop or 'none'} seed={args.seed}")
    log(f"rows {len(meta):,}: train {len(tr_all):,}, test {len(te_all):,}; numeric {len(num_cols)}, categorical {cat_cols}")

    Xp, groups, _ = preprocess(X_num, cats, tr_all, args.cat_max_levels)
    X_cat, _ = B.encode_categoricals(cats, tr_all, args.cat_max_levels)
    X_raw = X_num if X_cat is None else np.hstack([X_num, X_cat])  # for XGBoost, as in baselines.py
    log(f"preprocessed input dim {Xp.shape[1]} ({int(groups.max()) + 1} feature groups)")

    methods = args.methods.split(",")
    enc, curve, pre_s = None, [], 0.0
    if any(m.startswith("scarf") for m in methods):
        log(f"SCARF pretraining on {len(tr_all):,} training rows (labels unused)")
        enc, curve, pre_s = pretrain_scarf(Xp[tr_all], groups, args, log)
        torch.save(enc.state_dict(), out / "scarf_encoder.pt")
        E = embed(enc, Xp)

    benign = meta["is_attack"].to_numpy().astype(int) == 0
    results = []
    for task in args.tasks.split(","):
        y_raw = meta[B.TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        benign_classes = set(y_raw[benign])
        train_classes = np.unique(y[tr_all])
        te_idx = te_all[np.isin(y[te_all], train_classes)]
        remap = -np.ones(len(classes), dtype=int); remap[train_classes] = np.arange(len(train_classes))
        names = classes[train_classes]
        k = len(names)
        yte = remap[y[te_idx]]
        pred_benign = np.isin(names, list(benign_classes))
        true_benign = benign[te_idx]
        for frac in [float(f) for f in args.fractions.split(",")]:
            sub = tr_all[label_subset(remap[y[tr_all]], frac, args.min_per_class, np.random.default_rng(args.seed))]
            ytr = remap[y[sub]]
            log(f"\n=== task={task} ({k} classes)  labels={frac:.0%}: {len(sub):,} train rows, {len(te_idx):,} test rows")
            for m in methods:
                t0 = time.time()
                if m == "xgb":
                    present = np.unique(ytr)  # all classes present (>= min-per-class each)
                    clf = XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1, tree_method="hist",
                                        n_jobs=args.threads, random_state=args.seed,
                                        objective="binary:logistic" if k == 2 else "multi:softprob")
                    clf.fit(X_raw[sub], ytr)
                    pred = clf.predict(X_raw[te_idx])
                elif m in ("scarf_linear", "raw_linear"):
                    F_ = E if m == "scarf_linear" else Xp
                    mu, sd = F_[sub].mean(0), F_[sub].std(0) + 1e-6
                    Ftr, Fte = ((F_[sub] - mu) / sd).astype(np.float32), ((F_[te_idx] - mu) / sd).astype(np.float32)
                    net = train_net(nn.Linear(F_.shape[1], k), Ftr, ytr, k, args, args.linear_steps, args.linear_lr)
                    pred = predict(net, Fte)
                else:
                    body = copy.deepcopy(enc) if m == "scarf_ft" else (torch.manual_seed(args.seed), mlp(Xp.shape[1], args.hidden, args.layers))[1]
                    net = nn.Sequential(body, nn.Linear(args.hidden, k))
                    net = train_net(net, Xp[sub], ytr, k, args, ft_steps(len(sub), args), args.lr)
                    pred = predict(net, Xp[te_idx])
                r = dict(task=task, method=m, fraction=frac, n_classes=int(k), train_rows=int(len(sub)),
                         test_rows=int(len(te_idx)), seconds=round(time.time() - t0, 1),
                         **score(yte, pred, pred_benign, true_benign))
                results.append(r)
                log(f"  {m:<13} macroF1={r['macro_f1']:.4f}  acc={r['accuracy']:.4f}  "
                    f"benignR={B.fmt(r['benign_recall'])}  attackR={B.fmt(r['attack_recall'])}  {r['seconds']:.0f}s")

    (out / "scarf.json").write_text(json.dumps(dict(
        args=vars(args), meta_file=meta_path, numeric_features=num_cols, categorical_features=cat_cols,
        split_plan=plan, pretrain_loss=curve, pretrain_seconds=round(pre_s, 1), results=results), indent=2, default=str))
    log(f"\nSummary (macro-F1)\n{'task':<9} {'labels':>6}  " + "  ".join(f"{m:>12}" for m in methods))
    for task in args.tasks.split(","):
        for frac in [float(f) for f in args.fractions.split(",")]:
            row = {r["method"]: r["macro_f1"] for r in results if r["task"] == task and r["fraction"] == frac}
            log(f"{task:<9} {frac:>6.0%}  " + "  ".join(f"{row.get(m, float('nan')):>12.4f}" for m in methods))
    log(f"\nscarf.json in {out.resolve()}")


if __name__ == "__main__":
    main()
