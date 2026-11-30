#!/usr/bin/env python
"""SCARF self-supervised pretraining on single flows + label-efficiency evaluation (v3).

v3 (REPORT 6.13) adds: methods xgb_scarf (raw features + SCARF embeddings -> XGBoost) and
xgb_emb (embeddings only); --xgb-early 0 = fixed --xgb-max-rounds (no validation, as baselines.py).
Label-fraction-aware budget = --min-steps 0 (same epoch budget at every fraction). v2 = scarf_v2.py.

Uses exactly the same row sample and test split as baselines.py (load_sample / file_split with
the same --seed, --sample, --drop, --test-cap), so test rows are paired with the RF/XGBoost runs.
v1 (fixed step budget, no validation, no class weights) is kept as scarf_v1.py (REPORT 6.11).

Pipeline (per seed):
  1. split: test = baselines.py file split. VALIDATION = a second file split (same rules,
     --val-size, seed + 1000) inside the training rows -> leakage-aware model selection.
     Classifiers learn from the remaining "fit" rows; the test set is never used for any choice.
  2. preprocessing, fitted on all training rows (no labels): signed log1p -> NaN to median ->
     standardise -> clip [-10, 10]; categoricals one-hot.
  3. SCARF pretraining on all training rows (fit + val, labels unused), or --encoder to reuse
     a saved encoder (same seed/data/preprocessing, e.g. from a v1 run).
  4. per task and label fraction (--fractions; fit AND validation labels subsampled per class
     with >= --min-per-class rows, so the validation set never has more labels than training):
       scarf_linear / raw_linear / scarf_ft / mlp_scratch / xgb, each with every --class-weight
       option (none: plain; sqrt: CE weights ~ 1/sqrt(class frequency), mean 1).
     Neural models: AdamW + linear warmup + cosine decay, budget in epochs (--max-epochs,
     clipped to [--min-steps, --max-steps]), evaluated --evals times on validation macro-F1,
     best checkpoint kept, early stop after --patience evaluations without improvement.
     XGBoost: up to --xgb-max-rounds with early stopping on the same validation set (mlogloss/logloss).
     For each method the class-weight option with the best VALIDATION macro-F1 is reported as
     "<method>" (selected per seed and cell); every variant is also stored as "<method>[cw]".

Usage:
    python scarf.py --drop IAT,Number --seed 42 --encoder results/scarf_cic_s42/scarf_encoder.pt --out results/scarf2_cic_s42
"""
import argparse
import copy
import json
import math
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
    """Return (float32 matrix, column -> feature-group index). Fitted on tr_idx only."""
    X = np.sign(X_num) * np.log1p(np.abs(X_num))
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X[tr_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr_idx].mean(0), X[tr_idx].std(0)
    sd[sd < 1e-6] = 1.0
    X = np.clip((X - mu) / sd, -10, 10).astype(np.float32)
    blocks, groups = [X], list(range(X.shape[1]))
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
        g += 1
    return np.hstack(blocks), np.array(groups)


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
    curve, t0 = [], time.time()
    for ep in range(args.pretrain_epochs):
        enc.train(); head.train()
        perm, tot = torch.randperm(n), 0.0
        for b in range(steps_per_epoch):
            x = X[perm[b * args.batch:(b + 1) * args.batch]]
            mask = (torch.rand(len(x), n_groups) < args.corruption)[:, gidx]
            xc = torch.where(mask, X[torch.randint(n, (len(x),))], x)
            z1, z2 = F.normalize(head(enc(x)), dim=1), F.normalize(head(enc(xc)), dim=1)
            logits = z1 @ z2.T / args.tau
            tgt = torch.arange(len(x))
            loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        curve.append(tot / steps_per_epoch)
        log(f"  pretrain epoch {ep + 1}/{args.pretrain_epochs}  loss {curve[-1]:.4f}  ({time.time() - t0:.0f}s)")
    return enc, curve, time.time() - t0


def pretrain_vime(Xtr, groups, args, log):
    """VIME-style self-supervision (Yoon et al. 2020): corrupt feature groups with values from the empirical
    marginal (rate --vime-mask), then predict which groups were corrupted (BCE) and reconstruct the clean
    row (MSE, weight --vime-alpha). Same encoder architecture as SCARF, so downstream code is shared."""
    torch.manual_seed(args.seed)
    n, d = Xtr.shape
    n_groups = int(groups.max()) + 1
    gidx = torch.from_numpy(groups).long()
    enc = mlp(d, args.hidden, args.layers)
    mask_head, rec_head = nn.Linear(args.hidden, n_groups), nn.Linear(args.hidden, d)
    params = list(enc.parameters()) + list(mask_head.parameters()) + list(rec_head.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    X = torch.from_numpy(Xtr)
    steps_per_epoch = n // args.batch
    curve, t0 = [], time.time()
    for ep in range(args.pretrain_epochs):
        enc.train()
        perm, tot, tm, tr = torch.randperm(n), 0.0, 0.0, 0.0
        for b in range(steps_per_epoch):
            x = X[perm[b * args.batch:(b + 1) * args.batch]]
            gmask = (torch.rand(len(x), n_groups) < args.vime_mask)
            xc = torch.where(gmask[:, gidx], X[torch.randint(n, (len(x),))], x)
            h = enc(xc)
            lm = F.binary_cross_entropy_with_logits(mask_head(h), gmask.float())
            lr_ = F.mse_loss(rec_head(h), x)
            loss = lm + args.vime_alpha * lr_
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); tm += lm.item(); tr += lr_.item()
        curve.append(tot / steps_per_epoch)
        log(f"  pretrain epoch {ep + 1}/{args.pretrain_epochs}  loss {curve[-1]:.4f} (mask {tm / steps_per_epoch:.4f}, "
            f"recon {tr / steps_per_epoch:.4f})  ({time.time() - t0:.0f}s)")
    return enc, curve, time.time() - t0


@torch.no_grad()
def apply(net, X, bs=65536):
    net.eval()
    return torch.cat([net(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def class_weights(y, k, mode):
    if mode == "none":
        return None
    cnt = np.bincount(y, minlength=k).astype(np.float64)
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(cnt, 1)), 0.0)
    w = w / w[cnt > 0].mean()
    return torch.tensor(w, dtype=torch.float32)


def train_net(net, Xtr, ytr, Xva, yva, k, args, lr, cw):
    """AdamW + warmup/cosine, epoch budget, early stopping on validation macro-F1 (best checkpoint)."""
    torch.manual_seed(args.seed)
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    n = len(X)
    bs = min(args.batch, n)
    spe = max(1, n // bs)
    total = int(min(args.max_steps, max(args.min_steps, args.max_epochs * spe)))
    every = max(50, total // args.evals)
    warm = max(1, int(args.warmup * total))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    weight = class_weights(ytr, k, cw)
    best_f1, best_state, best_step, bad, step = -1.0, None, 0, 0, 0
    perm, p = torch.randperm(n), 0
    net.train()
    while step < total:
        if p + bs > n:
            perm, p = torch.randperm(n), 0
        i = perm[p:p + bs]; p += bs
        loss = F.cross_entropy(net(X[i]), y[i], weight=weight)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        step += 1
        if args.patience == 0:  # fixed budget: no early stopping, keep the final weights
            if step == total:
                best_f1 = f1_score(yva, apply(net, Xva).argmax(1), average="macro") if len(yva) else -1.0
                best_state, best_step = copy.deepcopy(net.state_dict()), step
            continue
        if step % every == 0 or step == total:
            f1 = f1_score(yva, apply(net, Xva).argmax(1), average="macro")
            net.train()
            if f1 > best_f1:
                best_f1, best_state, best_step, bad = f1, copy.deepcopy(net.state_dict()), step, 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
    net.load_state_dict(best_state)
    return net, dict(steps=step, planned_steps=total, best_step=best_step, epochs=round(best_step / spe, 2))


# ---------------------------------------------------------------- evaluation helpers
def label_subset(rows, y, frac, min_per_class, rng):
    if frac >= 1.0:
        return rows
    out = []
    for c in np.unique(y[rows]):
        r = rows[y[rows] == c]
        k = min(len(r), max(min_per_class, int(round(frac * len(r)))))
        out.append(rng.choice(r, size=k, replace=False))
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
    ap.add_argument("--val-size", type=float, default=0.15, help="share of training rows used for validation (file split)")
    ap.add_argument("--test-cap", type=float, default=None)
    ap.add_argument("--drop", default="")
    ap.add_argument("--tasks", default="binary,category,label")
    ap.add_argument("--fractions", default="0.01,0.1,1.0")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--methods", default="scarf_linear,raw_linear,scarf_ft,mlp_scratch,xgb")
    ap.add_argument("--class-weight", default="none,sqrt", help="options tried per method; best on validation is reported")
    ap.add_argument("--encoder", default=None, help="reuse a saved SCARF encoder (skips pretraining)")
    ap.add_argument("--ssl", default="scarf", choices=["scarf", "vime"],
                    help="pretraining objective; downstream method names keep the scarf_ prefix")
    ap.add_argument("--vime-mask", type=float, default=0.3)
    ap.add_argument("--vime-alpha", type=float, default=2.0)
    # SCARF / network
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--proj", type=int, default=128)
    ap.add_argument("--corruption", type=float, default=0.6)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3, help="pretraining, fine-tuning and from-scratch LR (peak)")
    ap.add_argument("--linear-lr", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--max-epochs", type=float, default=15)
    ap.add_argument("--min-steps", type=int, default=4000)
    ap.add_argument("--max-steps", type=int, default=25000)
    ap.add_argument("--evals", type=int, default=40, help="validation evaluations per training run")
    ap.add_argument("--patience", type=int, default=8, help="0 = fixed budget (no early stopping, final weights)")
    ap.add_argument("--xgb-max-rounds", type=int, default=1000)
    ap.add_argument("--xgb-early", type=int, default=30)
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
    # nested file split inside the training rows -> validation
    val_in_tr, val_plan = B.file_split(meta.iloc[tr_all].reset_index(drop=True), gidx[tr_all], data,
                                       args.val_size, args.min_files, args.seed + 1000, args.test_cap)
    va_all, fit_all = tr_all[val_in_tr], tr_all[~val_in_tr]
    log(f"data={data} meta={meta_path} dropped={drop or 'none'} seed={args.seed}")
    log(f"rows {len(meta):,}: fit {len(fit_all):,}, validation {len(va_all):,}, test {len(te_all):,}")

    Xp, groups = preprocess(X_num, cats, tr_all, args.cat_max_levels)
    X_cat, _ = B.encode_categoricals(cats, tr_all, args.cat_max_levels)
    X_raw = X_num if X_cat is None else np.hstack([X_num, X_cat])  # for XGBoost, as in baselines.py
    log(f"preprocessed input dim {Xp.shape[1]}")

    methods = args.methods.split(",")
    cws = args.class_weight.split(",")
    curve, pre_s, E = [], 0.0, None
    if any(m.startswith("scarf") or m in ("xgb_scarf", "xgb_emb") for m in methods):
        if args.encoder:
            enc = mlp(Xp.shape[1], args.hidden, args.layers)
            enc.load_state_dict(torch.load(os.path.expanduser(args.encoder)))
            log(f"SCARF encoder loaded from {args.encoder}")
        else:
            log(f"{args.ssl.upper()} pretraining on {len(tr_all):,} training rows (labels unused)")
            pre = pretrain_vime if args.ssl == "vime" else pretrain_scarf
            enc, curve, pre_s = pre(Xp[tr_all], groups, args, log)
        torch.save(enc.state_dict(), out / "scarf_encoder.pt")
        E = apply(enc, Xp)
    XRE = np.hstack([X_raw, E]).astype(np.float32) if "xgb_scarf" in methods else None

    benign = meta["is_attack"].to_numpy().astype(int) == 0
    results = []
    for task in args.tasks.split(","):
        y_raw = meta[B.TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        benign_classes = set(y_raw[benign])
        for frac in [float(f) for f in args.fractions.split(",")]:
            rng = np.random.default_rng(args.seed)
            fit = label_subset(fit_all, y, frac, args.min_per_class, rng)
            va = label_subset(va_all, y, frac, args.min_per_class, rng)
            train_classes = np.unique(y[fit])
            remap = -np.ones(len(classes), dtype=int); remap[train_classes] = np.arange(len(train_classes))
            va = va[remap[y[va]] >= 0]
            te = te_all[remap[y[te_all]] >= 0]
            k = len(train_classes)
            ytr, yva, yte = remap[y[fit]], remap[y[va]], remap[y[te]]
            pred_benign = np.isin(classes[train_classes], list(benign_classes))
            true_benign = benign[te]
            log(f"\n=== task={task} ({k} classes)  labels={frac:.0%}: fit {len(fit):,}, val {len(va):,}, test {len(te):,}")
            for m in methods:
                variants = []
                for cw in cws:
                    t0 = time.time()
                    info = {}
                    if m in ("xgb", "xgb_scarf", "xgb_emb"):
                        XF = X_raw if m == "xgb" else E if m == "xgb_emb" else XRE
                        sw = None
                        if cw != "none":
                            sw = class_weights(ytr, k, cw).numpy()[ytr]
                        es = args.xgb_early if args.xgb_early > 0 else None
                        clf = XGBClassifier(n_estimators=args.xgb_max_rounds, max_depth=8, learning_rate=0.1,
                                            tree_method="hist", n_jobs=args.threads, random_state=args.seed,
                                            early_stopping_rounds=es,
                                            objective="binary:logistic" if k == 2 else "multi:softprob")
                        clf.fit(XF[fit], ytr, sample_weight=sw,
                                eval_set=[(XF[va], yva)] if es else None, verbose=False)
                        pv, pred = clf.predict(XF[va]), clf.predict(XF[te])
                        info = dict(best_iteration=int(clf.best_iteration) if es else args.xgb_max_rounds,
                                    n_features=int(XF.shape[1]))
                    else:
                        if m in ("scarf_linear", "raw_linear"):
                            F_ = E if m == "scarf_linear" else Xp
                            mu, sd = F_[fit].mean(0), F_[fit].std(0) + 1e-6
                            Z = ((F_ - mu) / sd).astype(np.float32)
                            net, lr = nn.Linear(F_.shape[1], k), args.linear_lr
                        else:
                            Z = Xp
                            torch.manual_seed(args.seed)
                            body = copy.deepcopy(enc) if m == "scarf_ft" else mlp(Xp.shape[1], args.hidden, args.layers)
                            net, lr = nn.Sequential(body, nn.Linear(args.hidden, k)), args.lr
                        net, info = train_net(net, Z[fit], ytr, Z[va], yva, k, args, lr, cw)
                        pv, pred = apply(net, Z[va]).argmax(1), apply(net, Z[te]).argmax(1)
                    r = dict(task=task, method=f"{m}[{cw}]", base_method=m, class_weight=cw, fraction=frac,
                             n_classes=int(k), train_rows=int(len(fit)), val_rows=int(len(va)), test_rows=int(len(te)),
                             val_macro_f1=float(f1_score(yva, pv, average="macro")), seconds=round(time.time() - t0, 1),
                             **info, **score(yte, pred, pred_benign, true_benign))
                    results.append(r); variants.append(r)
                    log(f"  {r['method']:<19} val={r['val_macro_f1']:.4f}  test macroF1={r['macro_f1']:.4f}  "
                        f"benignR={B.fmt(r['benign_recall'])}  attackR={B.fmt(r['attack_recall'])}  "
                        f"{r['seconds']:.0f}s  {info}")
                sel = dict(max(variants, key=lambda v: v["val_macro_f1"]))
                sel.update(method=m, selected=sel["class_weight"])
                results.append(sel)

    (out / "scarf.json").write_text(json.dumps(dict(
        args=vars(args), meta_file=meta_path, numeric_features=num_cols, categorical_features=cat_cols,
        split_plan=plan, val_plan=val_plan, pretrain_loss=curve, pretrain_seconds=round(pre_s, 1),
        results=results), indent=2, default=str))
    log(f"\nSummary (test macro-F1 of the validation-selected variant)\n{'task':<9} {'labels':>6}  "
        + "  ".join(f"{m:>12}" for m in methods))
    for task in args.tasks.split(","):
        for frac in [float(f) for f in args.fractions.split(",")]:
            row = {r["method"]: r for r in results if r["task"] == task and r["fraction"] == frac and "selected" in r}
            log(f"{task:<9} {frac:>6.0%}  " + "  ".join(
                f"{row[m]['macro_f1']:>8.4f}({row[m]['selected'][0]})" if m in row else f"{'nan':>12}" for m in methods))
    log(f"\nscarf.json in {out.resolve()}")


if __name__ == "__main__":
    main()
