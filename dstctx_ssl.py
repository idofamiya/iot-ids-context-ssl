#!/usr/bin/env python
"""Learned per-destination context on BoT-IoT (REPORT 6.24).

Question: 6.17-6.18 showed that the signal for DoS vs DDoS is a hand-made aggregate - how many distinct sources /
ports hit the same destination in the recent past. Can a set encoder learn that from the raw past-only flows to
the destination, (C1) replacing the aggregates, or (C2) adding to them; and (C3) does self-supervised pretraining
on unlabelled context sets help at few labels?

Samples and split are those of mixed_window.py (same --cap sampling with rng = seed, baselines.file_split), so the
XGBoost references reproduce 6.18 (trailing mode) at 100% labels.

Context set of a flow (causal): the flows with the same daddr and stime in (t - --delta, t], the flow itself
included, most recent --set-size of them (computed over ALL flows of the file, before sampling). Token 0 = the
flow itself. Token features:
  signed log1p of the numeric flow features; log1p of the age (t - t_j, ms); same saddr / sport / dport as the
  query flow (0/1); one-hot of the --cat-vocab most frequent proto / state / flgs values (+ other).
  Identity of saddr / sport / dport inside the set: per-set group codes, embedded with a fresh random
  relabelling at every forward pass, so the network can test equality (count distinct values) but never sees an
  address or port value.
Encoder: token MLP + 3 identity embeddings, --layers pre-norm Transformer layers with padding mask, LayerNorm;
pooled = [token 0, masked mean, masked max] (3h).
Pretraining (labels unused, training flows only): masked-cell corruption (predict mask + reconstruct, as 6.20) on
one view, InfoNCE between two views that each keep token 0 and a random --subset of the other tokens.

Methods per task (category 5, label 11) and label fraction (--fractions, >= --min-per-class per class), √ weights:
  xgb:row, xgb:row+dst (trailing dst1+dst10 aggregates), xgb:row+all1 (6.18 recommended setting),
  xgb:row+all1+emb (+ PCA-32 of the frozen pretrained embedding), scratch, ft.
Metrics: macro-F1, macro-F1 over the file-split labels only (labels in >= --min-files files), per-class F1,
benign / attack recall, DoS->DDoS and DDoS->DoS (category).

Usage: python dstctx_ssl.py --seed 42 --out results/dstctx_s42
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score

import baselines as B
from mixed_window import trailing, class_weights, IDS
from ssl_window import DEV, cw_tensor, label_subset, xgb

ID_COLS = ["saddr", "sport", "dport"]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------- context sets
def dst_sets(df, loc, D, K, num_cols, vocab):
    """tokens (n, K, d) float16 (not yet standardised), identity codes (n, K, 3) uint8, padding mask (n, K)."""
    st = df["stime"].to_numpy(np.float64)
    st = st - st.min()
    N = len(st)
    ar = np.arange(N)
    key = pd.factorize(df["daddr"].astype(str))[0].astype(np.int64)
    order = np.lexsort((ar, st, key))  # by destination, then time, then file order (as mixed_window.trailing)
    ks, ts = key[order], st[order]
    s2 = ks * (ts.max() + D + 1.0) + ts
    pos = np.empty(N, np.int64); pos[order] = ar
    q = pos[loc]
    lo = np.searchsorted(s2, s2[q] - D, side="right")
    J = q[:, None] - np.arange(K)[None, :]
    valid = J >= lo[:, None]
    rows = np.where(valid, order[np.maximum(J, 0)], loc[:, None])  # padded tokens point at the query (masked)
    X = slog(df[num_cols].to_numpy(np.float64))
    age = np.log1p(1000.0 * np.maximum(st[loc][:, None] - st[rows], 0.0))
    ids = {c: pd.factorize(df[c].astype(str))[0].astype(np.int64) for c in ID_COLS}
    same = [(ids[c][rows] == ids[c][loc][:, None]).astype(np.float32) for c in ID_COLS]
    oh = []
    for c, voc in vocab.items():
        v = df[c].astype(str).to_numpy()
        code = np.full(N, len(voc), np.int64)
        for i, val in enumerate(voc):
            code[v == val] = i
        oh.append(np.eye(len(voc) + 1, dtype=np.float32)[code[rows]])
    tok = np.concatenate([X[rows].astype(np.float32), age[..., None].astype(np.float32),
                          np.stack(same, -1)] + oh, -1).astype(np.float16)
    codes = np.empty(rows.shape + (len(ID_COLS),), np.uint8)
    for i, c in enumerate(ID_COLS):
        V = np.where(valid, ids[c][rows], -1)
        o = np.argsort(V, axis=1, kind="stable")
        Vs = np.take_along_axis(V, o, 1)
        g = np.concatenate([np.zeros((len(V), 1), np.int64), np.cumsum(Vs[:, 1:] != Vs[:, :-1], 1)], 1)
        cc = np.empty_like(g); np.put_along_axis(cc, o, g, 1)
        codes[..., i] = cc.astype(np.uint8)
    return tok, codes, ~valid, valid.sum(1)


def standardise(T, pad, tr, n_cont):
    """median fill + standardise the continuous token columns (first n_cont), statistics from valid training tokens."""
    rng = np.random.default_rng(0)
    pick = rng.choice(tr, size=min(len(tr), 40000), replace=False)
    S = T[pick][~pad[pick]][:, :n_cont].astype(np.float32)
    med = np.nanmedian(S, 0); med = np.where(np.isfinite(med), med, 0.0)
    S = np.where(np.isnan(S), med, S)
    mu, sd = S.mean(0), S.std(0); sd[sd < 1e-6] = 1.0
    for s in range(0, len(T), 20000):
        x = T[s:s + 20000, :, :n_cont].astype(np.float32)
        x = np.where(np.isnan(x), med, x)
        T[s:s + 20000, :, :n_cont] = np.clip((x - mu) / sd, -10, 10).astype(np.float16)
    T[np.isnan(T)] = 0
    return T


# ---------------------------------------------------------------- model
class DstEncoder(nn.Module):
    def __init__(self, d, K, h, layers, heads, drop):
        super().__init__()
        self.K = K
        self.inp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h))
        self.emb = nn.ModuleList([nn.Embedding(K, h) for _ in ID_COLS])
        layer = nn.TransformerEncoderLayer(h, heads, 2 * h, drop, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(h)
        self.out_dim = 3 * h

    def tokens(self, x, c, pad, gen=None):
        t = self.inp(x)
        b = x.shape[0]
        for i, e in enumerate(self.emb):
            relabel = torch.rand(b, self.K, device=x.device, generator=gen).argsort(1)
            t = t + e(torch.gather(relabel, 1, c[..., i].long()))
        return self.norm(self.tf(t, src_key_padding_mask=pad))

    @staticmethod
    def pool(t, pad):
        keep = (~pad).unsqueeze(-1).to(t.dtype)
        mean = (t * keep).sum(1) / keep.sum(1).clamp(min=1)
        mx = t.masked_fill(pad.unsqueeze(-1), -1e4).amax(1)
        return torch.cat([t[:, 0], mean, mx], 1)

    def forward(self, x, c, pad, gen=None):
        return self.pool(self.tokens(x, c, pad, gen), pad)


class Clf(nn.Module):
    def __init__(self, enc, k):
        super().__init__()
        self.enc, self.head = enc, nn.Linear(enc.out_dim, k)

    def forward(self, x, c, pad, gen=None):
        return self.head(self.enc(x, c, pad, gen))


def new_encoder(d, args):
    torch.manual_seed(args.seed)
    return DstEncoder(d, args.set_size, args.hidden, args.layers, args.heads, args.dropout).to(DEV)


def sched_for(opt, total):
    warm = max(1, int(0.05 * total))
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))


def pretrain(G, tr, args, log):
    Xg, Cg, Pg = G
    n, K, d = Xg.shape
    enc = new_encoder(d, args)
    h = args.hidden
    mask_head, rec_head = nn.Linear(h, d).to(DEV), nn.Linear(h, d).to(DEV)
    proj = nn.Sequential(nn.Linear(3 * h, 3 * h), nn.ReLU(), nn.Linear(3 * h, args.proj)).to(DEV)
    params = [p for m in (enc, mask_head, rec_head, proj) for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    trg = torch.from_numpy(np.asarray(tr)).to(DEV)
    B_ = min(args.batch, len(tr))
    spe = len(tr) // B_
    total = spe * args.pretrain_epochs
    sched = sched_for(opt, total)
    scaler = torch.amp.GradScaler(enabled=bool(args.amp))
    tgt = torch.arange(B_, device=DEV)

    def view(x, pad):
        b = len(x)
        drop = torch.rand(b, K, device=DEV) > args.subset
        drop[:, 0] = False
        p = pad | drop
        repl = Xg[trg[torch.randint(len(trg), (b, K), device=DEV)], torch.randint(K, (b, K), device=DEV)].float()
        m = (torch.rand(b, K, d, device=DEV) < args.mask_rate) & ~p.unsqueeze(-1)
        return torch.where(m, repl, x), m, p

    t0 = time.time(); curve = []
    for ep in range(args.pretrain_epochs):
        enc.train()
        perm = trg[torch.randperm(len(trg), device=DEV)]
        tot = np.zeros(3)
        for b in range(spe):
            j = perm[b * B_:(b + 1) * B_]
            x, c, pad = Xg[j].float(), Cg[j], Pg[j]
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
                xc1, m1, p1 = view(x, pad)
                t1 = enc.tokens(xc1, c, p1)
                w = (~p1).unsqueeze(-1).float()
                bce = F.binary_cross_entropy_with_logits(mask_head(t1).float(), m1.float(), reduction="none")
                mse = F.mse_loss(rec_head(t1).float(), x, reduction="none")
                lm = ((bce + args.alpha * mse) * w).sum() / (w.sum() * d)
                xc2, _, p2 = view(x, pad)
                z1 = F.normalize(proj(enc.pool(t1, p1)).float(), dim=1)
                z2 = F.normalize(proj(enc(xc2, c, p2)).float(), dim=1)
                logits = z1 @ z2.T / args.tau
                lc = 0.5 * (F.cross_entropy(logits, tgt[:len(j)]) + F.cross_entropy(logits.T, tgt[:len(j)]))
                loss = lm + lc
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += [loss.item(), lm.item(), lc.item()]
        tot /= spe
        curve.append(tot.tolist())
        log(f"    pretrain epoch {ep + 1}/{args.pretrain_epochs} loss {tot[0]:.4f} (mask {tot[1]:.4f}, "
            f"contrast {tot[2]:.4f}) {time.time() - t0:.0f}s")
    return enc, curve, time.time() - t0


def train_net(net, G, idx, y, k, args, cw):
    Xg, Cg, Pg = G
    torch.manual_seed(args.seed)
    n = len(idx)
    bs = min(args.batch, n)
    spe = max(1, n // bs)
    total = int(min(args.max_steps, max(args.min_steps, args.max_epochs * spe)))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = sched_for(opt, total)
    scaler = torch.amp.GradScaler(enabled=bool(args.amp))
    weight = cw_tensor(y, k, cw)
    ig, yg = torch.from_numpy(np.asarray(idx)).to(DEV), torch.from_numpy(np.asarray(y)).long().to(DEV)
    net.train()
    step, perm, p = 0, torch.randperm(n, device=DEV), 0
    while step < total:
        if p + bs > n:
            perm, p = torch.randperm(n, device=DEV), 0
        j = perm[p:p + bs]; p += bs
        r = ig[j]
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
            loss = F.cross_entropy(net(Xg[r].float(), Cg[r], Pg[r]).float(), yg[j], weight=weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        step += 1
    return net, total


@torch.no_grad()
def apply(fn, G, idx, args, bs=2048):
    Xg, Cg, Pg = G
    gen = torch.Generator(device=DEV); gen.manual_seed(args.seed)
    ig = torch.from_numpy(np.asarray(idx)).to(DEV)
    out = []
    for s in range(0, len(ig), bs):
        r = ig[s:s + bs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(args.amp)):
            out.append(fn(Xg[r].float(), Cg[r], Pg[r], gen).float())
    return torch.cat(out).cpu().numpy()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/BoT-IoT.parquet")
    ap.add_argument("--cap", type=int, default=50000)
    ap.add_argument("--tasks", default="category,label")
    ap.add_argument("--fractions", default="0.01,0.1,1.0")
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--methods", default="xgb:row,xgb:row+dst,xgb:row+all1,xgb:row+all1+emb,scratch,ft")
    ap.add_argument("--weight", default="sqrt")
    ap.add_argument("--delta", type=float, default=10.0, help="context window (t - delta, t], seconds")
    ap.add_argument("--set-size", type=int, default=64, help="most recent flows to the destination (incl. itself)")
    ap.add_argument("--cat-vocab", type=int, default=8)
    ap.add_argument("--emb-pca", type=int, default=32)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--proj", type=int, default=128)
    ap.add_argument("--mask-rate", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--subset", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--pretrain-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max-epochs", type=float, default=15)
    ap.add_argument("--min-steps", type=int, default=1500)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke test: use only the first N sampled flows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "dstctx.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0 = time.time()
    data = os.path.expanduser(args.data)
    pf = pq.ParquetFile(data)
    meta_json, _ = B.resolve_meta(data, "auto")
    num_cols, cat_cols = B.choose_columns(pf.schema_arrow.names, meta_json, [])
    rng = np.random.default_rng(args.seed)
    log(f"seed={args.seed} device={DEV} delta={args.delta}s set_size={args.set_size}; numeric {num_cols}; cats {cat_cols}")

    # ---- sampling exactly as mixed_window.py
    lab = pf.read(columns=["label"]).column("label").combine_chunks().dictionary_encode()
    lab_all = lab.indices.to_numpy().astype(np.int64)
    lab_names = lab.dictionary.to_pylist()
    idx = []
    for k in range(len(lab_names)):
        r = np.flatnonzero(lab_all == k)
        idx.append(r if len(r) <= args.cap else rng.choice(r, args.cap, replace=False))
    idx = np.sort(np.concatenate(idx))
    if args.max_rows:
        idx = np.sort(np.random.default_rng(0).choice(idx, args.max_rows, replace=False))
    log(f"sampled {len(idx):,} of {len(lab_all):,} flows")

    vocab = {}
    for c in cat_cols:
        vc = pc.value_counts(pf.read(columns=[c]).column(c).combine_chunks().cast("string")).to_pylist()
        vc.sort(key=lambda d: -d["counts"])
        vocab[c] = [d["values"] for d in vc[:args.cat_vocab]]
    log(f"categorical vocab: {vocab}")

    # ---- per file: hand trailing context (6.18) + context sets
    cols = list(dict.fromkeys(num_cols + cat_cols + IDS + ["proto", "label", "category", "is_attack", "file_id"]))
    parts, ctx_parts, toks, codes, pads, sizes, start = [], [], [], [], [], [], 0
    t_ctx = t_set = 0.0
    for g in range(pf.metadata.num_row_groups):
        size = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(idx, [start, start + size])
        if hi > lo:
            df = pf.read_row_group(g, columns=cols).to_pandas()
            loc = idx[lo:hi] - start
            t1 = time.time()
            feats, _ = trailing(df, [1, 10], lab_all[start:start + size], loc)
            t_ctx += time.time() - t1; t1 = time.time()
            tk, cd, pd_, sz = dst_sets(df, loc, args.delta, args.set_size, num_cols, vocab)
            t_set += time.time() - t1
            parts.append(df.iloc[loc][num_cols + cat_cols + ["label", "category", "is_attack", "file_id"]])
            ctx_parts.append(pd.DataFrame(feats)); toks.append(tk); codes.append(cd); pads.append(pd_); sizes.append(sz)
        start += size
    df = pd.concat(parts, ignore_index=True)
    ctx = pd.concat(ctx_parts, ignore_index=True)
    T, C, P, S = np.concatenate(toks), np.concatenate(codes), np.concatenate(pads), np.concatenate(sizes)
    del parts, ctx_parts, toks, codes, pads, sizes
    log(f"hand context {ctx.shape[1]} features ({t_ctx:.0f}s); sets {T.shape} ({t_set:.0f}s); "
        f"set size median {np.median(S):.0f}, share full {np.mean(S == args.set_size):.2f}; total {time.time() - t0:.0f}s")

    meta = df[["label", "category", "is_attack", "file_id"]].reset_index(drop=True)
    test, plan = B.file_split(meta, idx, data, args.test_size, args.min_files, args.seed)
    (out / "split_plan.json").write_text(json.dumps(plan, indent=1))
    block = sorted(l for l, p in plan.items() if p.startswith("block split"))
    tr_idx = np.flatnonzero(~test)
    log(f"train {len(tr_idx):,} / test {test.sum():,} flows; block-split labels {block}")
    Xcat, _ = B.encode_categoricals({c: df[c] for c in cat_cols}, tr_idx, 64)
    Xrow = df[num_cols].to_numpy(np.float32)
    Xrow[~np.isfinite(Xrow)] = np.nan
    Xrow = np.column_stack([Xrow, Xcat]) if Xcat is not None else Xrow
    n_cont = len(num_cols) + 1  # numeric + age
    T = standardise(T, P, tr_idx, n_cont)
    G = (torch.from_numpy(T).to(DEV), torch.from_numpy(C).to(DEV), torch.from_numpy(P).to(DEV))
    del T
    sets = {"row": [], "row+dst": [c for c in ctx.columns if c.startswith(("dst1_", "dst10_"))],
            "row+all1": [c for c in ctx.columns if c.startswith(("slice1_", "dst1_", "src1_"))]}
    methods = args.methods.split(",")

    enc, curve, t_pre = None, None, 0.0
    if any(m in ("ft", "xgb:row+all1+emb") for m in methods):
        enc, curve, t_pre = pretrain(G, tr_idx, args, log)
        E = apply(lambda x, c, p, g: enc(x, c, p, g), G, np.arange(len(df)), args)
        pca = PCA(args.emb_pca, random_state=args.seed).fit(E[tr_idx[np.random.default_rng(1).permutation(len(tr_idx))[:50000]]])
        Emb = pca.transform(E).astype(np.float32)
        log(f"  pretrain {t_pre:.0f}s; embedding PCA-{args.emb_pca} explains {pca.explained_variance_ratio_.sum():.3f}")
        del E

    results = []
    benign = meta["is_attack"].to_numpy().astype(int) == 0
    for task in args.tasks.split(","):
        y_raw = meta[B.TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        tr_classes = np.unique(y[~test])
        remap = -np.ones(len(classes), int); remap[tr_classes] = np.arange(len(tr_classes))
        k = len(tr_classes)
        yy = remap[y]
        te = np.flatnonzero(test & (yy >= 0))
        tr_all = np.flatnonzero(~test & (yy >= 0))
        names = list(classes[tr_classes])
        pred_benign = np.isin(names, list(set(y_raw[benign])))
        file_lab = [i for i, nm in enumerate(names) if task != "label" or nm not in block]
        if task == "category":  # a category is block-split if all of its labels are
            cat_of = meta["label"].astype(str).groupby(meta["category"].astype(str)).agg(set)
            file_lab = [i for i, nm in enumerate(names) if not cat_of[nm] <= set(block)]
        for frac in [float(f) for f in args.fractions.split(",")]:
            fit = label_subset(tr_all, yy, frac, args.min_per_class, np.random.default_rng(args.seed + int(1000 * frac)))
            yfit = yy[fit]
            log(f"\n  {task} frac={frac}: {len(fit):,} labelled flows, {k} classes")
            for m in methods:
                t1 = time.time()
                steps = None
                if m.startswith("xgb:"):
                    fs = m[4:]
                    base = fs.replace("+emb", "")
                    X = np.column_stack([Xrow, ctx[sets[base]].to_numpy(np.float32)]) if sets[base] else Xrow
                    if fs.endswith("+emb"):
                        X = np.column_stack([X, Emb])
                    clf = xgb(k, args)
                    clf.fit(X[fit], yfit, sample_weight=class_weights(yfit, k) if args.weight == "sqrt" else None)
                    p = clf.predict(X[te])
                else:
                    body = new_encoder(G[0].shape[2], args)
                    if m == "ft":
                        body.load_state_dict(enc.state_dict())
                    net = Clf(body, k).to(DEV)
                    net, steps = train_net(net, G, fit, yfit, k, args, args.weight)
                    net.eval()
                    p = apply(lambda x, c, pp, g: net(x, c, pp, g), G, te, args).argmax(1)
                yte = yy[te]
                pcf = f1_score(yte, p, average=None, labels=range(k), zero_division=0)
                pb, tb = pred_benign[p], benign[te]
                r = dict(task=task, fraction=frac, method=m, n_classes=int(k), labelled=int(len(fit)), test=int(len(te)),
                         macro_f1=float(pcf.mean()), macro_f1_file=float(pcf[file_lab].mean()),
                         per_class_f1=dict(zip(names, map(float, pcf))),
                         benign_recall=float(pb[tb].mean()) if tb.any() else None,
                         attack_recall=float((~pb[~tb]).mean()) if (~tb).any() else None,
                         steps=steps, seconds=round(time.time() - t1, 1))
                if task == "category":
                    for a, b_ in [("DoS", "DDoS"), ("DDoS", "DoS")]:
                        m_ = yte == names.index(a)
                        r[f"{a}->{b_}"] = float((p[m_] == names.index(b_)).mean()) if m_.any() else None
                results.append(r)
                log(f"    {m:<18} macroF1={r['macro_f1']:.4f} file-split={r['macro_f1_file']:.4f} "
                    f"benignR={B.fmt(r['benign_recall'])}"
                    + (f" DoS->DDoS={B.fmt(r.get('DoS->DDoS'))} DDoS->DoS={B.fmt(r.get('DDoS->DoS'))}" if task == "category" else "")
                    + f"  {r['seconds']:.0f}s")
                (out / "dstctx.json").write_text(json.dumps(dict(
                    args=vars(args), block_split_labels=block, pretrain_curve=curve, pretrain_seconds=t_pre,
                    set_size_median=float(np.median(S)), set_full_share=float(np.mean(S == args.set_size)),
                    results=results), indent=1))
    log(f"\ndstctx.json in {out.resolve()}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
