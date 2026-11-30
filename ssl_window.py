#!/usr/bin/env python
"""Self-supervised set encoder on multi-flow windows, CICIoT2023 (REPORT 6.20).

Question: does self-supervised pretraining on unlabelled windows give a window representation that
(a) matches or beats the window XGBoost (6.15) with few labels, and (b) generalises better to an unseen
benign capture than the window XGBoost / per-row voting (6.19)?

Windows are exactly those of window.py / benign_window.py (W consecutive rows of one capture, label-pure,
up to --cap windows per label, rng = seed + W), so the XGBoost references reproduce 6.15 / 6.19.

Encoder (permutation invariant - rows inside a window are not time-ordered):
  row MLP d -> h -> h, --layers pre-norm Transformer layers over the W rows (no positional encoding),
  LayerNorm, pooled embedding = [mean, max] over rows (2h).
Preprocessing (fitted on the rows of training windows): signed log1p -> NaN to median -> standardise -> clip +-10.
Pretraining (labels unused, training windows only), --ssl:
  mask     - VIME-style: corrupt --mask-rate of the cells with values from random training rows, predict the
             corruption mask (BCE) and reconstruct the clean rows (MSE, weight --alpha) from the row tokens.
  contrast - two views per window: random --subset of the rows + cell corruption; InfoNCE (temperature --tau)
             on the projected pooled embeddings.
  both     - contrast + mask loss on the first view (default).
Downstream (same label subset for every method; --fractions of the training windows per class, >= --min-per-class):
  xgb      - XGBoost on per-feature mean/std/min/max over the window (as window.py), 100 rounds.
  vote     - (--mode loo only) per-row XGBoost on --rows-per-window rows per training window, mean probability.
  linear   - frozen SSL embedding -> linear classifier.
  ft       - SSL encoder + linear head, fine-tuned.
  scratch  - same network from random initialisation.
Neural training: AdamW, warmup + cosine, fixed budget (--max-epochs, clipped to [--min-steps, --max-steps]),
final weights (validation is unreliable on CICIoT2023, 6.12). Class weighting per --weights (none / sqrt / bal).

--mode main: test split = baselines.file_split on the windows (as window.py); tasks binary/category/label.
--mode loo : benign leave-one-capture-out, binary (as benign_window.py; attack test = file_split with --test-cap).
             --loo-pretrain fold  = one encoder per fold, pretrained on that fold's training windows (strict);
                            trans = one encoder per fold pretrained on ALL windows of the fold, test included,
                                    labels unused (transductive: unlabelled traffic of the target network).

Usage: python ssl_window.py --mode main --seed 42 --out results/sslwin_cic_s42
       python ssl_window.py --mode loo  --seed 42 --out results/sslwin_loo_s42
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

import baselines as B

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def select_windows(groups, labels, W, cap, rng):
    gi_l, wk_l = [], []
    for lab in labels:
        gs = np.array([i for i, x in enumerate(groups) if x["label"] == lab])
        nwin = np.array([groups[i]["n"] // W for i in gs])
        tot = int(nwin.sum())
        take = np.sort(rng.choice(tot, size=min(cap, tot), replace=False))
        off = np.concatenate([[0], np.cumsum(nwin)])
        f = np.searchsorted(off, take, side="right") - 1
        gi_l.append(gs[f]); wk_l.append(take - off[f])
    gi, wk = np.concatenate(gi_l), np.concatenate(wk_l)
    o_ = np.lexsort((wk, gi))
    return gi[o_], wk[o_]


def read_windows(pf, groups, gi, wk, W, num_cols, rng, rows_per_window, test=None):
    """Raw rows (n, W, d), aggregates (n, 4d) and the row-subsample mask used by window.py / benign_window.py.
    The rng calls replicate those scripts: window.py draws only for training windows (test given),
    benign_window.py for every window (test None)."""
    d = len(num_cols)
    R = np.empty((len(gi), W, d), dtype=np.float32)
    Xw = np.empty((len(gi), 4 * d), dtype=np.float32)
    sub = np.zeros((len(gi), W), dtype=bool)
    for i in np.unique(gi):
        idx = np.flatnonzero(gi == i)
        X = pf.read_row_group(groups[i]["g"], columns=num_cols).to_pandas().to_numpy(dtype=np.float32)
        X[~np.isfinite(X)] = np.nan
        blocks = np.stack([X[k * W:(k + 1) * W] for k in wk[idx]])
        R[idx] = blocks
        with np.errstate(all="ignore"):
            Xw[idx] = np.concatenate([np.nanmean(blocks, 1), np.nanstd(blocks, 1),
                                      np.nanmin(blocks, 1), np.nanmax(blocks, 1)], 1)
        for j in idx:
            if test is not None and test[j]:
                sub[j] = True
            else:
                sub[j, rng.choice(W, size=min(W, rows_per_window), replace=False)] = True
    return R, Xw, sub


def preprocess(R, tr):
    """signed log1p -> NaN to median -> standardise -> clip, statistics from the rows of windows tr."""
    n, W, d = R.shape
    P = np.empty_like(R)
    for s in range(0, n, 20000):
        x = R[s:s + 20000]
        P[s:s + 20000] = np.sign(x) * np.log1p(np.abs(x))
    rows = P[tr].reshape(-1, d)
    take = rows[np.random.default_rng(0).choice(len(rows), size=min(len(rows), 3_000_000), replace=False)]
    med = np.nanmedian(take, 0); med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isnan(take), med, take)
    mu, sd = filled.mean(0), filled.std(0); sd[sd < 1e-6] = 1.0
    for s in range(0, n, 20000):
        x = P[s:s + 20000]
        x = np.where(np.isnan(x), med, x)
        P[s:s + 20000] = np.clip((x - mu) / sd, -10, 10)
    return P


# ---------------------------------------------------------------- model
class SetEncoder(nn.Module):
    def __init__(self, d, h, layers, heads, drop):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h))
        layer = nn.TransformerEncoderLayer(h, heads, 2 * h, drop, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(h)
        self.out_dim = 2 * h

    def tokens(self, x):
        return self.norm(self.tf(self.inp(x)))

    @staticmethod
    def pool(t):
        return torch.cat([t.mean(1), t.amax(1)], 1)

    def forward(self, x):
        return self.pool(self.tokens(x))


class Clf(nn.Module):
    def __init__(self, enc, k):
        super().__init__()
        self.enc, self.head = enc, nn.Linear(enc.out_dim, k)

    def forward(self, x):
        return self.head(self.enc(x))


def new_encoder(d, args):
    torch.manual_seed(args.seed)
    return SetEncoder(d, args.hidden, args.layers, args.heads, args.dropout).to(DEV)


def pretrain(Rg, tr, args, log):
    """Rg: (n, W, d) tensor on DEV; tr: numpy indices of the pretraining windows."""
    n, W, d = Rg.shape
    enc = new_encoder(d, args)
    h = args.hidden
    mask_head, rec_head = nn.Linear(h, d).to(DEV), nn.Linear(h, d).to(DEV)
    proj = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, args.proj)).to(DEV)
    params = list(enc.parameters()) + list(mask_head.parameters()) + list(rec_head.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    trg = torch.from_numpy(np.asarray(tr)).to(DEV)
    B_ = min(args.batch, len(tr))
    spe = len(tr) // B_
    total = spe * args.pretrain_epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=args.amp)
    use_mask, use_con = args.ssl in ("mask", "both"), args.ssl in ("contrast", "both")
    V = W if args.ssl == "mask" else max(2, int(round(W * args.subset)))
    tgt = torch.arange(B_, device=DEV)

    def view(x):
        b = len(x)
        if V < W:
            sel = torch.rand(b, W, device=DEV).argsort(1)[:, :V]
            x = torch.gather(x, 1, sel[..., None].expand(-1, -1, d))
        repl = Rg[trg[torch.randint(len(trg), (b, V), device=DEV)], torch.randint(W, (b, V), device=DEV)]
        m = torch.rand(b, V, d, device=DEV) < args.mask_rate
        return x, torch.where(m, repl, x), m

    curve, t0 = [], time.time()
    for ep in range(args.pretrain_epochs):
        enc.train()
        perm = trg[torch.randperm(len(trg), device=DEV)]
        tot = np.zeros(3)
        for b in range(spe):
            x = Rg[perm[b * B_:(b + 1) * B_]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                x1, xc1, m1 = view(x)
                t1 = enc.tokens(xc1)
                loss = torch.zeros((), device=DEV); lm = lc = torch.zeros((), device=DEV)
                if use_mask:
                    lm = (F.binary_cross_entropy_with_logits(mask_head(t1).float(), m1.float())
                          + args.alpha * F.mse_loss(rec_head(t1).float(), x1.float()))
                    loss = loss + lm
                if use_con:
                    _, xc2, _ = view(x)
                    z1 = F.normalize(proj(enc.pool(t1)).float(), dim=1)
                    z2 = F.normalize(proj(enc(xc2)).float(), dim=1)
                    logits = z1 @ z2.T / args.tau
                    lc = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
                    loss = loss + lc
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += [loss.item(), lm.item(), lc.item()]
        tot /= spe
        curve.append(tot.tolist())
        log(f"    pretrain[{args.ssl}] epoch {ep + 1}/{args.pretrain_epochs} loss {tot[0]:.4f} "
            f"(mask {tot[1]:.4f}, contrast {tot[2]:.4f}) {time.time() - t0:.0f}s")
    return enc, curve, time.time() - t0


def cw_tensor(y, k, mode):
    if mode == "none":
        return None
    cnt = np.bincount(y, minlength=k).astype(np.float64)
    p = 0.5 if mode == "sqrt" else 1.0
    w = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1) ** p, 0.0)
    w = w / (w[y].mean())  # mean sample weight 1
    return torch.tensor(w, dtype=torch.float32, device=DEV)


def sample_weights(y, k, mode, norm="sample"):
    """XGBoost sample weights. norm='sample': mean sample weight 1 (benign_window.py);
    norm='class': mean over present classes 1 (window.py, sqrt only) - kept so the references reproduce exactly."""
    if mode == "none":
        return None
    cnt = np.bincount(y, minlength=k).astype(np.float64)
    p = 0.5 if mode == "sqrt" else 1.0
    w = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1) ** p, 0.0)
    if norm == "class":
        return (w / w[cnt > 0].mean())[y]
    w = w[y]
    return w / w.mean()


def train_net(net, X, idx, y, k, args, lr, cw, steps=None):
    """X: tensor (n, ...) on DEV (windows or embeddings); idx: numpy training indices; y: numpy labels for idx."""
    torch.manual_seed(args.seed)
    n = len(idx)
    bs = min(args.batch, n)
    spe = max(1, n // bs)
    total = steps or int(min(args.max_steps, max(args.min_steps, args.max_epochs * spe)))
    warm = max(1, int(0.05 * total))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=args.amp)
    weight = cw_tensor(y, k, cw)
    ig, yg = torch.from_numpy(np.asarray(idx)).to(DEV), torch.from_numpy(np.asarray(y)).long().to(DEV)
    net.train()
    step, perm, p = 0, torch.randperm(n, device=DEV), 0
    while step < total:
        if p + bs > n:
            perm, p = torch.randperm(n, device=DEV), 0
        j = perm[p:p + bs]; p += bs
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            loss = F.cross_entropy(net(X[ig[j]]).float(), yg[j], weight=weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        step += 1
    return net, total


@torch.no_grad()
def predict(net, X, idx, args, bs=1024):
    net.eval()
    ig = torch.from_numpy(np.asarray(idx)).to(DEV)
    out = []
    for s in range(0, len(ig), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            out.append(torch.softmax(net(X[ig[s:s + bs]]).float(), 1))
    return torch.cat(out).cpu().numpy()


def label_subset(rows, y, frac, min_per_class, rng):
    if frac >= 1.0:
        return rows
    out = []
    for c in np.unique(y[rows]):
        r = rows[y[rows] == c]
        out.append(rng.choice(r, size=min(len(r), max(min_per_class, int(round(frac * len(r))))), replace=False))
    return np.sort(np.concatenate(out))


def xgb(k, args):
    return XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1, tree_method="hist",
                         n_jobs=args.threads, random_state=args.seed,
                         objective="binary:logistic" if k == 2 else "multi:softprob")


def xgb_proba(clf, X):
    P = clf.predict_proba(X)
    return np.stack([1 - P, P], 1) if P.ndim == 1 else P


class Neural:
    """linear / ft / scratch on one encoder; embeddings cached for the linear probe."""

    def __init__(self, enc, Rg, args):
        self.enc, self.Rg, self.args = enc, Rg, args
        self.E = None

    def embeddings(self):
        if self.E is None:
            self.enc.eval()
            with torch.no_grad():
                out = []
                for s in range(0, len(self.Rg), 1024):
                    with torch.autocast("cuda", dtype=torch.float16, enabled=self.args.amp):
                        out.append(self.enc(self.Rg[s:s + 1024]).float())
                self.E = torch.cat(out)
        return self.E

    def run(self, method, fit, yfit, test, k, cw):
        a = self.args
        d = self.Rg.shape[2]
        if method == "linear":
            E = self.embeddings()
            fg = torch.from_numpy(fit).to(DEV)
            mu, sd = E[fg].mean(0), E[fg].std(0) + 1e-6
            Z = (E - mu) / sd
            torch.manual_seed(a.seed)
            net = nn.Linear(E.shape[1], k).to(DEV)
            net, steps = train_net(net, Z, fit, yfit, k, a, a.linear_lr, cw, steps=a.linear_steps)
            return predict(net, Z, test, a), steps
        if method == "ft":
            body = new_encoder(d, a); body.load_state_dict(self.enc.state_dict())
        else:
            body = new_encoder(d, a)
        net = Clf(body, k).to(DEV)
        net, steps = train_net(net, self.Rg, fit, yfit, k, a, a.lr, cw)
        return predict(net, self.Rg, test, a), steps


# ---------------------------------------------------------------- metrics
def ranking(score, y):
    out = dict(auroc=float(roc_auc_score(y, score)))
    s_a, s_b = score[y == 1], score[y == 0]
    for r in (0.99, 0.999):
        out[f"benignR@attR{r}"] = float((s_b < np.quantile(s_a, 1 - r)).mean())
    return out


# ---------------------------------------------------------------- modes
def run_main(args, ctx, log, results):
    pf, groups, labels, num_cols = ctx["pf"], ctx["groups"], ctx["labels"], ctx["num_cols"]
    data = ctx["data"]
    methods = args.methods.split(",")
    for W in [int(w) for w in args.windows.split(",")]:
        t0 = time.time()
        rng = np.random.default_rng(args.seed + W)
        gi, wk = select_windows(groups, labels, W, args.cap, rng)
        wmeta = pd.DataFrame({c: [groups[i][c] for i in gi] for c in ["label", "category", "is_attack", "file_id"]})
        wstart = np.array([groups[i]["start"] for i in gi]) + wk * W
        test, plan = B.file_split(wmeta, wstart, data, args.test_size, args.min_files, args.seed)
        if args.drop_block:
            # remove every window of a label that only gets the in-file block split (< min_files files), from
            # pretraining, training and test alike; the file holdout of the other labels is unchanged
            block = sorted(l for l, d in plan.items() if d.startswith("block split"))
            keep = ~wmeta["label"].astype(str).isin(block).to_numpy()
            gi, wk, wstart, test = gi[keep], wk[keep], wstart[keep], test[keep]
            wmeta = wmeta[keep].reset_index(drop=True)
            plan = {l: d for l, d in plan.items() if l not in block}
            plan["_dropped_block_split_labels"] = ", ".join(block)
            log(f"\nW={W}: --drop-block removes {len(block)} block-split labels ({(~keep).sum():,} windows): {', '.join(block)}")
        R, Xw, _ = read_windows(pf, groups, gi, wk, W, num_cols, rng, args.rows_per_window, test)
        tr_all, te_all = np.flatnonzero(~test), np.flatnonzero(test)
        Rg = torch.from_numpy(preprocess(R, tr_all)).to(DEV); del R
        log(f"\nW={W}: {len(gi):,} windows ({len(te_all):,} test); read+preprocess {time.time() - t0:.0f}s")
        enc, curve, pre_s = None, [], 0.0
        if any(m in ("linear", "ft") for m in methods):
            log(f"  pretraining on {len(tr_all):,} training windows (labels unused)")
            enc, curve, pre_s = pretrain(Rg, tr_all, args, log)
            torch.save(enc.state_dict(), Path(args.out) / f"encoder_W{W}.pt")
        nn_ = Neural(enc, Rg, args) if enc is not None else None
        benign_w = wmeta["is_attack"].to_numpy().astype(int) == 0
        for task in args.tasks.split(","):
            y_raw = wmeta[B.TASK_COL[task]].astype(str).to_numpy()
            classes, y = np.unique(y_raw, return_inverse=True)
            for frac in [float(f) for f in args.fractions.split(",")]:
                fit = label_subset(tr_all, y, frac, args.min_per_class, np.random.default_rng(args.seed))
                tr_classes = np.unique(y[fit])
                remap = -np.ones(len(classes), int); remap[tr_classes] = np.arange(len(tr_classes))
                k = len(tr_classes)
                te = te_all[remap[y[te_all]] >= 0]
                yfit, yte = remap[y[fit]], remap[y[te]]
                names = list(classes[tr_classes])
                pred_benign = np.isin(names, list(set(y_raw[benign_w])))
                tb = benign_w[te]
                log(f"  W={W} {task} ({k} classes) labels={frac:.0%}: {len(fit):,} training windows, {len(te):,} test")
                for m in methods:
                    for cw in args.weights.split(","):
                        t1 = time.time()
                        steps = None
                        if m == "xgb":
                            clf = xgb(k, args); clf.fit(Xw[fit], yfit, sample_weight=sample_weights(yfit, k, cw, "class"))
                            P = xgb_proba(clf, Xw[te])
                        else:
                            if m == "scratch" and nn_ is None:
                                nn_ = Neural(None, Rg, args)
                            P, steps = nn_.run(m, fit, yfit, te, k, cw)
                        p = P.argmax(1)
                        pb = pred_benign[p]
                        r = dict(W=W, task=task, fraction=frac, model=m, class_weight=cw, n_classes=int(k),
                                 train_windows=int(len(fit)), test_windows=int(len(te)), steps=steps,
                                 macro_f1=float(f1_score(yte, p, average="macro")),
                                 benign_recall=float(pb[tb].mean()) if tb.any() else None,
                                 attack_recall=float((~pb[~tb]).mean()) if (~tb).any() else None,
                                 seconds=round(time.time() - t1, 1))
                        r["per_class_f1"] = dict(zip(names, map(float, f1_score(yte, p, labels=np.arange(k), average=None,
                                                                                zero_division=0))))
                        if task == "category":
                            for a_, b_ in [("DoS", "DDoS"), ("DDoS", "DoS")]:
                                if a_ in names and b_ in names:
                                    mm = yte == names.index(a_)
                                    r[f"{a_}->{b_}"] = float((p[mm] == names.index(b_)).mean()) if mm.any() else None
                        results.append(r)
                        log(f"    {m:<8}[{cw:<4}] F1={r['macro_f1']:.4f} benR={B.fmt(r['benign_recall'])} "
                            f"attR={B.fmt(r['attack_recall'])}"
                            + (f" DoS->DDoS={B.fmt(r.get('DoS->DDoS'))} DDoS->DoS={B.fmt(r.get('DDoS->DoS'))}"
                               if task == "category" else "") + f" {r['seconds']:.0f}s")
        ctx["pretrain"][f"W{W}"] = dict(loss=curve, seconds=round(pre_s, 1))
        ctx["split_plan"][f"W{W}"] = plan
        del Rg, nn_, enc; torch.cuda.empty_cache()
        yield W


def run_loo(args, ctx, log, results):
    pf, groups, labels, num_cols, data = ctx["pf"], ctx["groups"], ctx["labels"], ctx["num_cols"], ctx["data"]
    fname = B.read_file_names(data)
    methods = args.methods.split(",")
    for W in [int(w) for w in args.windows.split(",")]:
        t0 = time.time()
        rng = np.random.default_rng(args.seed + W)
        gi, wk = select_windows(groups, labels, W, args.cap, rng)
        wmeta = pd.DataFrame({c: [groups[i][c] for i in gi] for c in ["label", "category", "is_attack", "file_id"]})
        wstart = np.array([groups[i]["start"] for i in gi]) + wk * W
        test_attack, plan = B.file_split(wmeta, wstart, data, args.test_size, args.min_files, args.seed, cap=args.test_cap)
        R, Xw, sub = read_windows(pf, groups, gi, wk, W, num_cols, rng, args.rows_per_window, None)
        y = wmeta["is_attack"].to_numpy().astype(int)
        fid = wmeta["file_id"].to_numpy().astype(int)
        benign = y == 0
        bfiles = sorted(set(fid[benign].tolist()))
        log(f"\nW={W}: {len(gi):,} windows ({benign.sum():,} benign in {len(bfiles)} captures, "
            f"{(test_attack & ~benign).sum():,} attack test); read {time.time() - t0:.0f}s")
        ctx["split_plan"][f"W{W}"] = plan
        for f in bfiles:
            test = (test_attack & ~benign) | (benign & (fid == f))
            tr_all, te = np.flatnonzero(~test), np.flatnonzero(test)
            yte = y[te]
            cname = fname.get(f, str(f))
            log(f"  fold {cname}: train {len(tr_all):,} windows ({(benign & ~test).sum():,} benign), "
                f"test {len(te):,} ({(yte == 0).sum():,} benign)")
            Rg = torch.from_numpy(preprocess(R, tr_all)).to(DEV)  # statistics from this fold's training rows
            encs = {}
            if any(m in ("linear", "ft") for m in methods):
                for lp in args.loo_pretrain.split(","):
                    pre_idx = tr_all if lp == "fold" else np.arange(len(gi))
                    log(f"    pretraining [{lp}] on {len(pre_idx):,} windows (labels unused)")
                    enc, curve, pre_s = pretrain(Rg, pre_idx, args, log)
                    encs[lp] = Neural(enc, Rg, args)
                    ctx["pretrain"][f"W{W}/{cname}/{lp}"] = dict(loss=curve, seconds=round(pre_s, 1))
            for frac in [float(x) for x in args.fractions.split(",")]:
                fit = label_subset(tr_all, y, frac, args.min_per_class, np.random.default_rng(args.seed))
                yfit = y[fit]
                for cw in args.weights.split(","):
                    runs = []
                    for m in methods:
                        if m in ("linear", "ft"):
                            runs += [(f"{m}-{lp}", m, nn_) for lp, nn_ in encs.items()]
                        else:
                            runs.append((m, m, None))
                    for name, m, nn_ in runs:
                        t1 = time.time(); steps = None
                        if m == "xgb":
                            clf = xgb(2, args); clf.fit(Xw[fit], yfit, sample_weight=sample_weights(yfit, 2, cw))
                            s = xgb_proba(clf, Xw[te])[:, 1]
                        elif m == "vote":
                            rows_tr = sub[fit]  # (nfit, W) mask
                            Xr = R[fit][rows_tr]
                            yr = np.repeat(yfit, rows_tr.sum(1))
                            clf = xgb(2, args); clf.fit(Xr, yr, sample_weight=sample_weights(yr, 2, cw))
                            s = np.concatenate([xgb_proba(clf, R[c].reshape(-1, R.shape[2]))[:, 1].reshape(len(c), W).mean(1)
                                                for c in np.array_split(te, max(1, len(te) * W // 2_000_000))])
                        elif m == "scratch":
                            P, steps = Neural(None, Rg, args).run("scratch", fit, yfit, te, 2, cw); s = P[:, 1]
                        else:
                            P, steps = nn_.run(m, fit, yfit, te, 2, cw); s = P[:, 1]
                        p = (s >= 0.5).astype(int)
                        r = dict(W=W, fold=cname, fraction=frac, model=name, class_weight=cw, steps=steps,
                                 train_windows=int(len(fit)), test_windows=int(len(te)), test_benign=int((yte == 0).sum()),
                                 macro_f1=float(f1_score(yte, p, average="macro")),
                                 benign_recall=float((p[yte == 0] == 0).mean()),
                                 attack_recall=float((p[yte == 1] == 1).mean()),
                                 seconds=round(time.time() - t1, 1), **ranking(s, yte))
                        results.append(r)
                        log(f"    W={W} {frac:.0%} {name:<13}[{cw:<4}] F1={r['macro_f1']:.4f} benR={r['benign_recall']:.4f} "
                            f"attR={r['attack_recall']:.4f} AUC={r['auroc']:.4f} benR@.99={r['benignR@attR0.99']:.4f} "
                            f"{r['seconds']:.0f}s")
            del Rg, encs; torch.cuda.empty_cache()
        del R
        yield W


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="main", choices=["main", "loo"])
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--drop", default="IAT,Number")
    ap.add_argument("--windows", default="10,100")
    ap.add_argument("--cap", type=int, default=10000)
    ap.add_argument("--rows-per-window", type=int, default=10)
    ap.add_argument("--tasks", default="binary,category,label")
    ap.add_argument("--fractions", default=None, help="default 0.01,0.1,1.0 (main) / 0.1,1.0 (loo)")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--methods", default=None, help="default xgb,linear,ft,scratch (main) / + vote (loo)")
    ap.add_argument("--weights", default=None, help="default none,sqrt (main) / sqrt,bal (loo)")
    ap.add_argument("--loo-pretrain", default="fold", help="fold and/or trans")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--test-cap", type=float, default=0.3, help="loo mode only (as benign_window.py)")
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--drop-block", type=int, default=0,
                    help="main mode: 1 = drop labels in < min-files files (in-file block split) entirely (§6.22)")
    # encoder / SSL
    ap.add_argument("--ssl", default="both", choices=["mask", "contrast", "both"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--proj", type=int, default=128)
    ap.add_argument("--mask-rate", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--subset", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--linear-lr", type=float, default=1e-2)
    ap.add_argument("--linear-steps", type=int, default=2000)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max-epochs", type=float, default=15)
    ap.add_argument("--min-steps", type=int, default=1500)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    loo = args.mode == "loo"
    args.fractions = args.fractions or ("0.1,1.0" if loo else "0.01,0.1,1.0")
    args.methods = args.methods or ("xgb,vote,linear,ft,scratch" if loo else "xgb,linear,ft,scratch")
    args.weights = args.weights or ("sqrt,bal" if loo else "none,sqrt")
    args.amp = bool(args.amp) and DEV.type == "cuda"
    if loo:
        args.tasks = "binary"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "ssl_window.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    data = os.path.expanduser(args.data)
    pf = pq.ParquetFile(data)
    meta_json, _ = B.resolve_meta(data, "auto")
    num_cols, _ = B.choose_columns(pf.schema_arrow.names, meta_json, [c for c in args.drop.split(",") if c])
    groups, start = [], 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        t = pf.read_row_group(g, columns=["file_id", "label", "category", "is_attack"]).slice(0, 1).to_pylist()[0]
        groups.append(dict(g=g, start=start, n=n, **t))
        start += n
    ctx = dict(pf=pf, groups=groups, labels=sorted({x["label"] for x in groups}), num_cols=num_cols, data=data,
               pretrain={}, split_plan={})
    log(f"mode={args.mode} seed={args.seed} device={DEV} ({torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'cpu'}) "
        f"ssl={args.ssl} methods={args.methods} weights={args.weights} fractions={args.fractions}")
    results = []
    for _ in (run_loo if loo else run_main)(args, ctx, log, results):
        (out / "ssl_window.json").write_text(json.dumps(dict(args=vars(args), features=num_cols, pretrain=ctx["pretrain"],
                                                             split_plan=ctx["split_plan"], results=results), indent=1))
    log(f"\nssl_window.json in {out.resolve()}")


if __name__ == "__main__":
    main()
