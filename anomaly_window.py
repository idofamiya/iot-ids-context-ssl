#!/usr/bin/env python
"""Benign-only anomaly scores on multi-flow windows, CICIoT2023 (REPORT 6.23).

Questions
  A  unseen benign capture: does a score fitted on benign windows only recognise an unseen benign capture
     (BenignTraffic) better than supervised voting (6.19), alone or combined with it?
  B  unseen attack type: with one attack category removed from training, does the same score catch it where
     the supervised models miss it?

Windows, preprocessing, encoder and the supervised references are those of ssl_window.py (W = 100, label-pure,
cap per label, rng = seed + W), so xgb / vote reproduce 6.19 / 6.20 LOO.

Benign-only scorers (higher = more attack-like), all fitted on the training benign windows only:
  iforest    Isolation Forest on window aggregates (mean/std/min/max, signed log1p, median fill)
  knn-agg    mean distance to the k nearest training benign windows (standardised aggregates)
  flow-knn   per flow: mean distance to the k nearest training benign flows (--rows-per-window rows of each
             training benign window), averaged over --flow-rows random flows of the window (voting without labels)
  ssl-recon  set encoder pretrained on benign windows only (mask + contrastive, as 6.20); score = masked
             reconstruction error + mask BCE, averaged over --score-reps corruptions
  ssl-knn    the same encoder: distance to the k nearest training benign embeddings
Supervised references: xgb (window aggregates), vote (per-row XGBoost, mean probability), threshold 0.5.
Hybrids with vote (per weighting): and (attack if vote >= .5 AND score >= thr), or (vote >= .5 OR score >= thr),
rank (mean of test-set percentile ranks; ranking metrics only).

Threshold of a benign-only scorer: inner leave-one-benign-capture-out over the training benign captures - fit
on the others, 99th percentile (--quantile) of the held-out capture's scores, mean over captures. No test data.

Part A: folds = the 4 benign captures (test = that capture + attack test files, file_split --test-cap).
Part B: folds = attack categories; test = all windows of the category + file_split test of everything else
        (benign included); the category is absent from training. Benign-only scorers are fitted once.

Usage: python anomaly_window.py --seed 42 --out results/anomwin_s42
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

import baselines as B
from ssl_window import DEV, select_windows, read_windows, new_encoder, xgb, xgb_proba, sample_weights, ranking

SCORERS = ["iforest", "knn-agg", "flow-knn", "ssl-recon", "ssl-knn"]


# ---------------------------------------------------------------- preprocessing (stats from the benign reference)
def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Prep:
    """signed log1p -> NaN to median -> standardise -> clip +-10; statistics from reference rows."""

    def __init__(self, rows):
        x = slog(rows)
        med = np.nanmedian(x, 0); self.med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
        x = np.where(np.isnan(x), self.med, x)
        self.mu = x.mean(0).astype(np.float32); sd = x.std(0); sd[sd < 1e-6] = 1.0; self.sd = sd.astype(np.float32)

    def __call__(self, x):
        x = slog(x)
        x = np.where(np.isnan(x), self.med, x)
        return np.clip((x - self.mu) / self.sd, -10, 10).astype(np.float32)


def to_dev(fn, n, chunk=4000):
    """concatenate fn(slice) results on the GPU without holding the full numpy copy."""
    parts = [torch.from_numpy(fn(slice(s, min(n, s + chunk)))).to(DEV) for s in range(0, n, chunk)]
    return torch.cat(parts)


@torch.no_grad()
def knn_score(Q, Ref, k, chunk=2048):
    out = []
    for s in range(0, len(Q), chunk):
        d = torch.cdist(Q[s:s + chunk], Ref)
        out.append(d.topk(min(k, Ref.shape[0]), dim=1, largest=False).values.mean(1))
    return torch.cat(out).cpu().numpy()


# ---------------------------------------------------------------- benign-only SSL
def pretrain_benign(Rg, n_ref, args, log):
    """6.20 objective (mask + contrastive) on Rg[:n_ref]; returns encoder and heads."""
    n, W, d = Rg.shape
    enc = new_encoder(d, args)
    h = args.hidden
    torch.manual_seed(args.seed)
    mask_head, rec_head = nn.Linear(h, d).to(DEV), nn.Linear(h, d).to(DEV)
    proj = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, args.proj)).to(DEV)
    params = list(enc.parameters()) + list(mask_head.parameters()) + list(rec_head.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    B_ = min(args.batch, n_ref)
    spe = max(1, n_ref // B_)
    total = spe * args.ssl_epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=args.amp)
    V = max(2, int(round(W * args.subset)))
    tgt = torch.arange(B_, device=DEV)

    def view(x):
        b = len(x)
        sel = torch.rand(b, W, device=DEV).argsort(1)[:, :V]
        x = torch.gather(x, 1, sel[..., None].expand(-1, -1, d))
        repl = Rg[torch.randint(n_ref, (b, V), device=DEV), torch.randint(W, (b, V), device=DEV)]
        m = torch.rand(b, V, d, device=DEV) < args.mask_rate
        return x, torch.where(m, repl, x), m

    t0 = time.time(); last = None
    for ep in range(args.ssl_epochs):
        enc.train()
        perm = torch.randperm(n_ref, device=DEV)
        tot = np.zeros(3)
        for b in range(spe):
            x = Rg[perm[b * B_:(b + 1) * B_]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                x1, xc1, m1 = view(x)
                t1 = enc.tokens(xc1)
                lm = (F.binary_cross_entropy_with_logits(mask_head(t1).float(), m1.float())
                      + args.alpha * F.mse_loss(rec_head(t1).float(), x1.float()))
                _, xc2, _ = view(x)
                z1 = F.normalize(proj(enc.pool(t1)).float(), dim=1)
                z2 = F.normalize(proj(enc(xc2)).float(), dim=1)
                logits = z1 @ z2.T / args.tau
                lc = 0.5 * (F.cross_entropy(logits, tgt[:len(x)]) + F.cross_entropy(logits.T, tgt[:len(x)]))
                loss = lm + lc
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += [loss.item(), lm.item(), lc.item()]
        last = (tot / spe).tolist()
    log(f"      ssl pretrain {n_ref:,} benign windows, {args.ssl_epochs} ep ({total} steps): loss {last[0]:.4f} "
        f"(mask {last[1]:.4f}, contrast {last[2]:.4f}) {time.time() - t0:.0f}s")
    return enc, mask_head, rec_head, V


@torch.no_grad()
def ssl_scores(enc, mask_head, rec_head, V, Rg, n_ref, idx, args):
    """recon score and pooled embedding for windows Rg[idx] (idx: positions in Rg)."""
    enc.eval()
    n, W, d = Rg.shape
    g = torch.Generator(device=DEV); g.manual_seed(args.seed)
    rec, emb = [], []
    for s in range(0, len(idx), 1024):
        x = Rg[torch.as_tensor(idx[s:s + 1024], device=DEV)]
        b = len(x)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            emb.append(enc(x).float())
            err = torch.zeros(b, device=DEV)
            for _ in range(args.score_reps):
                sel = torch.rand(b, W, device=DEV, generator=g).argsort(1)[:, :V]
                xs = torch.gather(x, 1, sel[..., None].expand(-1, -1, d))
                repl = Rg[torch.randint(n_ref, (b, V), device=DEV, generator=g),
                          torch.randint(W, (b, V), device=DEV, generator=g)]
                m = torch.rand(b, V, d, device=DEV, generator=g) < args.mask_rate
                t = enc.tokens(torch.where(m, repl, xs))
                err += (F.mse_loss(rec_head(t).float(), xs.float(), reduction="none").mean((1, 2))
                        + F.binary_cross_entropy_with_logits(mask_head(t).float(), m.float(), reduction="none").mean((1, 2)))
        rec.append(err / args.score_reps)
    return torch.cat(rec).cpu().numpy(), torch.cat(emb)


# ---------------------------------------------------------------- one fit of all benign-only scorers
def anomaly_scores(D, ref, targets, args, log):
    """ref: benign reference window indices; targets: {name: window indices}. Returns {scorer: {name: scores}}."""
    R, Xw, sub = D["R"], D["Xw"], D["sub"]
    n_w, W, d = R.shape
    rng = np.random.default_rng(args.seed)
    want = [s for s in args.scorers.split(",")]
    out = {s: {} for s in want}
    t0 = time.time()
    # window aggregates
    pa = Prep(Xw[ref])
    if "iforest" in want:
        fill = lambda X: np.where(np.isnan(slog(X)), pa.med, slog(X))
        iso = IsolationForest(n_estimators=args.if_trees, random_state=args.seed, n_jobs=args.threads).fit(fill(Xw[ref]))
        for k_, ix in targets.items():
            out["iforest"][k_] = -iso.score_samples(fill(Xw[ix]))
    if "knn-agg" in want:
        Ar = torch.from_numpy(pa(Xw[ref])).to(DEV)
        for k_, ix in targets.items():
            out["knn-agg"][k_] = knn_score(torch.from_numpy(pa(Xw[ix])).to(DEV), Ar, args.k)
        del Ar
    # flows
    wi, ri = np.nonzero(sub[ref])
    ref_rows = R[ref[wi], ri]
    pr = Prep(ref_rows[rng.choice(len(ref_rows), size=min(len(ref_rows), 300_000), replace=False)])
    if "flow-knn" in want:
        Fr = torch.from_numpy(pr(ref_rows)).to(DEV)
        fr = min(W, args.flow_rows)
        for k_, ix in targets.items():
            pick = rng.random((len(ix), W)).argsort(1)[:, :fr]
            Q = to_dev(lambda sl: pr(R[ix[sl, None], pick[sl]]).reshape(-1, d), len(ix), chunk=2000)
            out["flow-knn"][k_] = knn_score(Q, Fr, args.k).reshape(len(ix), fr).mean(1)
            del Q
        del Fr
    if "ssl-recon" in want or "ssl-knn" in want:
        allix = np.concatenate([ref] + list(targets.values()))
        Rg = to_dev(lambda sl: pr(R[allix[sl]]), len(allix))
        enc, mh, rh, V = pretrain_benign(Rg, len(ref), args, log)
        _, Eref = ssl_scores(enc, mh, rh, V, Rg, len(ref), np.arange(len(ref)), args)
        mu, sd = Eref.mean(0), Eref.std(0) + 1e-6
        pos = len(ref)
        for k_, ix in targets.items():
            rec, E = ssl_scores(enc, mh, rh, V, Rg, len(ref), np.arange(pos, pos + len(ix)), args)
            pos += len(ix)
            if "ssl-recon" in want:
                out["ssl-recon"][k_] = rec
            if "ssl-knn" in want:
                out["ssl-knn"][k_] = knn_score((E - mu) / sd, (Eref - mu) / sd, args.k)
        del Rg, enc, Eref
        torch.cuda.empty_cache()
    log(f"      scorers on {len(ref):,} benign ref windows, targets "
        + ", ".join(f"{k_}={len(v):,}" for k_, v in targets.items()) + f": {time.time() - t0:.0f}s")
    return out


def fit_with_threshold(D, ref, targets, fid, args, log):
    """outer fit on all of ref + inner leave-one-benign-capture-out thresholds."""
    caps = sorted(set(fid[ref].tolist()))
    inner = {s: [] for s in args.scorers.split(",")}
    for c in caps:
        rin, held = ref[fid[ref] != c], ref[fid[ref] == c]
        sc = anomaly_scores(D, rin, {"held": held}, args, log)
        for s in inner:
            inner[s].append(float(np.quantile(sc[s]["held"], args.quantile)))
    sc = anomaly_scores(D, ref, targets, args, log)
    thr = {s: float(np.mean(v)) for s, v in inner.items()}
    return sc, thr, inner


# ---------------------------------------------------------------- supervised references
def supervised(D, m, fit, yfit, te, cw, args):
    R, Xw, sub = D["R"], D["Xw"], D["sub"]
    W = R.shape[1]
    clf = xgb(2, args)
    if m == "xgb":
        clf.fit(Xw[fit], yfit, sample_weight=sample_weights(yfit, 2, cw))
        return xgb_proba(clf, Xw[te])[:, 1]
    wi, ri = np.nonzero(sub[fit])
    yr = yfit[wi]
    clf.fit(R[fit[wi], ri], yr, sample_weight=sample_weights(yr, 2, cw))
    return np.concatenate([xgb_proba(clf, R[c].reshape(-1, R.shape[2]))[:, 1].reshape(len(c), W).mean(1)
                           for c in np.array_split(te, max(1, len(te) * W // 2_000_000))])


# ---------------------------------------------------------------- metrics
def evaluate(s, pred, yte, cat, heldout=None):
    r = ranking(s, yte) if s is not None else {}
    if pred is not None:
        r.update(benign_recall=float((pred[yte == 0] == 0).mean()), attack_recall=float((pred[yte == 1] == 1).mean()),
                 per_category_recall={c: float(pred[cat == c].mean()) for c in sorted(set(cat[yte == 1]))})
    if heldout is not None:
        h = cat == heldout
        r["heldout_recall"] = float(pred[h].mean()) if pred is not None else None
        r["seen_attack_recall"] = float(pred[(yte == 1) & ~h].mean()) if pred is not None and ((yte == 1) & ~h).any() else None
        if s is not None:
            sb, sh = s[yte == 0], s[h]
            r["auroc_heldout"] = float(roc_auc_score(np.r_[np.zeros(len(sb)), np.ones(len(sh))], np.r_[sb, sh]))
            for q in (0.95, 0.99):
                r[f"heldoutR@benR{q}"] = float((sh > np.quantile(sb, q)).mean())
    return r


def emit(results, log, base, s, pred, yte, cat, heldout=None, thr=None):
    r = dict(base, threshold=thr, **evaluate(s, pred, yte, cat, heldout))
    results.append(r)
    msg = f"    {r['fold']:<26} {r['model']:<22} AUC={B.fmt(r.get('auroc'))} benR@.99={B.fmt(r.get('benignR@attR0.99'))}"
    if pred is not None:
        msg += f" benR={r['benign_recall']:.4f} attR={r['attack_recall']:.4f}"
    if heldout is not None:
        msg += f" heldR={B.fmt(r.get('heldout_recall'))} heldR@b.99={B.fmt(r.get('heldoutR@benR0.99'))}"
    log(msg)


def score_block(results, log, base, sup, anom, thr, yte, cat, heldout=None):
    """sup: {name: vote/xgb score}; anom: {scorer: score}; thr: {scorer: threshold}."""
    for name, s in sup.items():
        emit(results, log, dict(base, model=name), s, (s >= 0.5).astype(int), yte, cat, heldout, 0.5)
    for sc, s in anom.items():
        emit(results, log, dict(base, model=sc), s, (s >= thr[sc]).astype(int), yte, cat, heldout, thr[sc])
    for vname in [n for n in sup if n.startswith("vote")]:
        v = sup[vname] >= 0.5
        for sc, s in anom.items():
            a = s >= thr[sc]
            emit(results, log, dict(base, model=f"and:{vname}+{sc}"), None, (v & a).astype(int), yte, cat, heldout)
            emit(results, log, dict(base, model=f"or:{vname}+{sc}"), None, (v | a).astype(int), yte, cat, heldout)
            rk = (rankdata(sup[vname]) + rankdata(s)) / (2 * len(s))
            emit(results, log, dict(base, model=f"rank:{vname}+{sc}"), rk, None, yte, cat, heldout)


# ---------------------------------------------------------------- parts
def part_a(D, args, log, results):
    wmeta, fid, y, cat = D["wmeta"], D["fid"], D["y"], D["cat"]
    benign = y == 0
    test_attack = D["test"] & ~benign
    for f in sorted(set(fid[benign].tolist())):
        t0 = time.time()
        cname = D["fname"].get(f, str(f))
        test = test_attack | (benign & (fid == f))
        tr, te = np.flatnonzero(~test), np.flatnonzero(test)
        ref = np.flatnonzero(benign & ~test)
        log(f"\n  [A] fold {cname}: train {len(tr):,} ({len(ref):,} benign), test {len(te):,} ({(y[te] == 0).sum():,} benign)")
        sup = {}
        for cw in args.weights.split(","):
            for m in ("xgb", "vote"):
                sup[f"{m}[{cw}]"] = supervised(D, m, tr, y[tr], te, cw, args)
        sc, thr, inner = fit_with_threshold(D, ref, {"test": te}, fid, args, log)
        base = dict(part="A", fold=cname, test_windows=int(len(te)), test_benign=int((y[te] == 0).sum()))
        score_block(results, log, base, sup, {k_: v["test"] for k_, v in sc.items()}, thr, y[te], cat[te])
        D["thresholds"][f"A/{cname}"] = dict(threshold=thr, inner=inner)
        log(f"  [A] fold {cname} done in {time.time() - t0:.0f}s")
        yield


def part_b(D, args, log, results):
    fid, y, cat = D["fid"], D["y"], D["cat"]
    benign = y == 0
    base_test = D["test"]
    ref = np.flatnonzero(benign & ~base_test)
    cats = [c for c in sorted(set(cat.tolist())) if c != "Benign"]
    folds = {c: np.flatnonzero((cat == c) | (base_test & (cat != c))) for c in cats}
    log(f"\n  [B] benign ref {len(ref):,} windows in captures {sorted(set(fid[ref].tolist()))}; "
        f"benign test {(benign & base_test).sum():,}; categories {cats}")
    t0 = time.time()
    # benign-only scorers do not depend on the held-out category: score the union of all fold test sets once
    union = np.unique(np.concatenate(list(folds.values())))
    sc, thr, inner = fit_with_threshold(D, ref, {"union": union}, fid, args, log)
    D["thresholds"]["B"] = dict(threshold=thr, inner=inner)
    pos = {w: i for i, w in enumerate(union)}
    log(f"  [B] benign-only scorers {time.time() - t0:.0f}s")
    for c in cats:
        t1 = time.time()
        te = folds[c]
        tr = np.flatnonzero(~np.isin(np.arange(len(y)), te) & (cat != c))
        sup = {}
        for cw in args.weights_b.split(","):
            for m in ("xgb", "vote"):
                sup[f"{m}[{cw}]"] = supervised(D, m, tr, y[tr], te, cw, args)
        loc = np.array([pos[w] for w in te])
        base = dict(part="B", fold=f"no-{c}", heldout=c, test_windows=int(len(te)), test_heldout=int((cat[te] == c).sum()),
                    test_benign=int((y[te] == 0).sum()))
        score_block(results, log, base, sup, {k_: v["union"][loc] for k_, v in sc.items()}, thr, y[te], cat[te], heldout=c)
        log(f"  [B] no-{c} done in {time.time() - t1:.0f}s")
        yield


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--drop", default="IAT,Number")
    ap.add_argument("--parts", default="A,B")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--cap", type=int, default=10000)
    ap.add_argument("--rows-per-window", type=int, default=10)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--test-cap", type=float, default=0.3)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--weights", default="sqrt,bal", help="supervised weighting, part A")
    ap.add_argument("--weights-b", default="sqrt", help="supervised weighting, part B")
    ap.add_argument("--scorers", default=",".join(SCORERS))
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--flow-rows", type=int, default=25)
    ap.add_argument("--if-trees", type=int, default=300)
    ap.add_argument("--ssl-epochs", type=int, default=50)
    ap.add_argument("--score-reps", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--proj", type=int, default=128)
    ap.add_argument("--mask-rate", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--subset", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.amp = bool(args.amp) and DEV.type == "cuda"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False  # exact distances for kNN
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "anomaly_window.log", "w")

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
    labels = sorted({x["label"] for x in groups})
    W = args.window
    t0 = time.time()
    rng = np.random.default_rng(args.seed + W)
    gi, wk = select_windows(groups, labels, W, args.cap, rng)
    wmeta = pd.DataFrame({c: [groups[i][c] for i in gi] for c in ["label", "category", "is_attack", "file_id"]})
    wstart = np.array([groups[i]["start"] for i in gi]) + wk * W
    test, plan = B.file_split(wmeta, wstart, data, args.test_size, args.min_files, args.seed, cap=args.test_cap)
    R, Xw, sub = read_windows(pf, groups, gi, wk, W, num_cols, rng, args.rows_per_window, None)
    D = dict(R=R, Xw=Xw, sub=sub, wmeta=wmeta, test=test, fid=wmeta["file_id"].to_numpy().astype(int),
             y=wmeta["is_attack"].to_numpy().astype(int), cat=wmeta["category"].astype(str).to_numpy(),
             fname=B.read_file_names(data), thresholds={})
    log(f"seed={args.seed} device={DEV} W={W}: {len(gi):,} windows ({(D['y'] == 0).sum():,} benign); read {time.time() - t0:.0f}s; "
        f"scorers={args.scorers} parts={args.parts}")
    results = []

    def save():
        (out / "anomaly_window.json").write_text(json.dumps(dict(args=vars(args), features=num_cols, split_plan=plan,
                                                                 thresholds=D["thresholds"], results=results), indent=1))

    for p in args.parts.split(","):
        for _ in (part_a if p == "A" else part_b)(D, args, log, results):
            save()
    save()
    log(f"\nanomaly_window.json in {out.resolve()} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
