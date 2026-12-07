#!/usr/bin/env python
"""CIC IoT-DIAD 2024: unseen captures with past-only per-host context and voting in mixed traffic (REPORT 6.26, analysis A).

Data: build_diad.py; only `clean` captures (4 BenignTraffic captures + the flood families DoS-SYN / DoS-UDP / DoS-HTTP,
DDoS-ACK_Fragmentation, DDoS-HTTP), with per-flow labels from the attack-pair rule: inside an attack capture, flows of
the attack host pairs are attacks and all other flows (ordinary device traffic) are benign.

Sampling (per seed): up to --cap-benign benign flows per capture and up to --cap flows per attack label.
Split: held-out attack captures = baselines.file_split over the attack labels with --test-cap (whole captures for
labels with >= --min-files captures; for the others the last --test-size of each capture's rows in time, as 6.7).
ALL sampled flows of the held-out captures (attack and their own background) are test flows, and the time block rule
applies to the background of block-split captures too. Benign: leave one benign capture out (--fold-prefix); in fold f
the test set is the held-out capture flows plus all sampled flows of benign capture f; nothing of either is trained on.

Features (ts / addresses / ports are never features, only used to form groups):
  row   - the 77 CICFlowMeter features (meta feature_columns, Protocol included as a number)
  ctx   - causal context over ALL flows of the capture (before sampling, label-free): for the groups slice (all
          flows), src (same src_ip), dst (same dst_ip), the flows with ts in (t-D, t] up to and including the flow:
          log #flows, log #distinct src_ip / dst_ip / dst_port (over the most recent <= --nu-cap flows of the window),
          mean / std of log1p(packets, bytes, packet rate) and duration (s), share of tcp / udp and of flows with
          SYN / RST / FIN flags.
Models (binary, weighting none / sqrt / bal):
  xgb-row, rf-row          per-flow models on row features
  xgb-vote, rf-vote        the row model's mean attack probability over the same source host's most recent
                           <= --vote-max flows with ts in (t - --vote-delta, t] (all flows of the capture,
                           labelled or not, including the flow itself)
  ctx-src<D>, ctx-all<D>   XGBoost on row + src context resp. row + slice/src/dst context
  ens                      mean of xgb-vote and ctx-all<max D>
Metrics per fold: macro-F1, benign / attack recall at 0.5, AUROC, benign recall at attack recall 0.99 / 0.999, each
also for the two kinds of benign test flows separately: `bg` = background of the held-out attack captures (mixed
traffic) and `cap` = the held-out benign capture; plus benign recall split by whether the flow's src window also
holds attack flows.

Usage: python diad_window.py --seed 42 --threads 14 --out results/diadwin_s42
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

import baselines as B

HOSTS = {"src": "src_ip", "dst": "dst_ip"}
CODE_COLS = ["src_ip", "dst_ip", "dst_port"]
DISTINCT = {"slice": ["src_ip", "dst_ip", "dst_port"], "src": ["dst_ip", "dst_port"], "dst": ["src_ip", "dst_port"]}
CTX_RAW = ["Protocol", "Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
           "Total Length of Bwd Packet", "SYN Flag Count", "RST Flag Count", "FIN Flag Count"]


def weights(y, mode):
    if mode == "none":
        return None
    cnt = np.bincount(y, minlength=2).astype(np.float64)
    p = 0.5 if mode == "sqrt" else 1.0
    w = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1) ** p, 0.0)[y]
    return w / w.mean()


def ranking(score, y):
    s_a, s_b = score[y == 1], score[y == 0]
    out = dict(auroc=float(roc_auc_score(y, score)))
    for r in (0.99, 0.999):
        out[f"benignR@attR{r}"] = float((s_b < np.quantile(s_a, 1 - r)).mean())
    return out


def codes_of(col):
    """dictionary codes of a column (strings, bools, ...); nulls -> -1. Returns (codes, levels)."""
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_integer(arr.type) and arr.null_count == 0:
        u, inv = np.unique(arr.to_numpy(), return_inverse=True)
        return inv.ravel().astype(np.int64), [str(x) for x in u]
    if pa.types.is_dictionary(arr.type):
        arr = pc.cast(arr, arr.type.value_type)
    if not pa.types.is_string(arr.type):
        arr = pc.cast(arr, pa.string())
    d = pc.dictionary_encode(arr)
    return pc.fill_null(d.indices, -1).to_numpy(zero_copy_only=False).astype(np.int64), d.dictionary.to_pylist()


def global_codes(pf, col):
    """codes of a string column over the whole file, read one row group at a time."""
    out = np.empty(pf.metadata.num_rows, np.int32)
    names, s = {}, 0
    for g in range(pf.metadata.num_row_groups):
        c, dic = codes_of(pf.read_row_group(g, columns=[col]).column(col))
        gmap = np.array([names.setdefault(v, len(names)) for v in dic] + [-1], np.int32)
        out[s:s + len(c)] = gmap[c]
        s += len(c)
    return out, list(names)


def num_of(col):
    return pc.cast(col, pa.float64()).to_numpy(zero_copy_only=False)


def window_distinct(prev, lo, hi, K, chunk=20000):
    """distinct values among positions [max(lo, hi-K), hi) of a group-sorted array; prev[j] = previous
    position with the same group and value (-1 if none). A position is new in [a, hi) iff prev < a."""
    a_all = np.maximum(lo, hi - K)
    out = np.empty(len(lo), np.int64)
    ar = np.arange(K)
    for s in range(0, len(lo), chunk):
        a, b = a_all[s:s + chunk], hi[s:s + chunk]
        idx = a[:, None] + ar[None, :]
        v = prev[np.minimum(idx, len(prev) - 1)]
        out[s:s + chunk] = ((idx < b[:, None]) & (v < a[:, None])).sum(1)
    return out


def capture_context(C, loc, vloc, deltas, nu_cap, vote_delta, vote_max):
    """Causal context for rows `loc` of one capture (arrays in C, file order), plus vote neighbours
    (same src host) for rows `vloc`, and per-row 'src window holds attack flows' flags."""
    st = C["ts"] - np.nanmin(C["ts"])
    st = np.nan_to_num(st)
    N = len(st)
    ar = np.arange(N)
    feats, mixed, nb = {}, {}, None
    for kname in ["slice", "src", "dst"]:
        key = np.zeros(N, np.int64) if kname == "slice" else C[HOSTS[kname]]
        order = np.lexsort((ar, st, key))
        ks, ts = key[order], st[order]
        span = ts.max() + max(deltas + [vote_delta]) + 1.0
        s2 = ks * span + ts
        pos = np.empty(N, np.int64); pos[order] = ar
        q = pos[loc]
        hi = q + 1
        csum = lambda v: np.concatenate([[0.0], np.cumsum(v[order])])
        P = {c: (csum(v), csum(v * v)) for c, v in C["vals"].items()}
        S = {c: csum(v) for c, v in C["shares"].items()}
        A = csum(C["is_attack"].astype(np.float64))
        prev = {}
        for c in DISTINCT[kname]:
            co = C[c][order]
            o2 = np.lexsort((ar, co, ks))
            same = (ks[o2][1:] == ks[o2][:-1]) & (co[o2][1:] == co[o2][:-1])
            p = np.full(N, -1, np.int64)
            p[o2[1:][same]] = o2[:-1][same]
            prev[c] = p
        for D in deltas:
            lo = np.searchsorted(s2, s2[q] - D, side="right")
            n = (hi - lo).astype(np.float64)
            f = {"n": np.log1p(n)}
            for c, p in prev.items():
                f[f"nu_{c.split('.')[-1]}"] = np.log1p(window_distinct(p, lo, hi, nu_cap))
            for c, (s, s_2) in P.items():
                m = (s[hi] - s[lo]) / n
                f[f"mean_{c}"] = m
                f[f"std_{c}"] = np.sqrt(np.maximum((s_2[hi] - s_2[lo]) / n - m * m, 0))
            for c, s in S.items():
                f[f"share_{c}"] = (s[hi] - s[lo]) / n
            for name, arr in f.items():
                feats[f"{kname}{D}_{name}"] = arr.astype(np.float32)
            na = A[hi] - A[lo]
            mixed[f"{kname}{D}"] = (na > 0) & (na < n)
        if kname == "src":
            qv = pos[vloc]
            lo_v = np.searchsorted(s2, s2[qv] - vote_delta, side="right")
            start = np.maximum(lo_v, qv - vote_max + 1)
            ln = qv - start + 1
            flat = order[np.repeat(start - np.cumsum(np.r_[0, ln[:-1]]), ln) + np.arange(ln.sum())]
            nb = (ln, flat)  # neighbours of vloc[i]: flat[off[i]:off[i]+ln[i]] (rows of this capture)
    return feats, mixed, nb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CIC-IoT-DIAD-2024.parquet")
    ap.add_argument("--deltas", default="1,10,60", help="trailing context widths in seconds")
    ap.add_argument("--sets", default="src10,all10,all60", help="context feature sets to train")
    ap.add_argument("--cap", type=int, default=200000, help="max sampled flows per attack label")
    ap.add_argument("--cap-benign", type=int, default=20000, help="max sampled benign flows per capture")
    ap.add_argument("--fold-prefix", default="BenignTraffic", help="benign folds: captures whose name starts with this")
    ap.add_argument("--nu-cap", type=int, default=1000)
    ap.add_argument("--vote-delta", type=float, default=60.0)
    ap.add_argument("--vote-max", type=int, default=50)
    ap.add_argument("--weights", default="none,sqrt,bal")
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--rf-trees", type=int, default=100)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--test-cap", type=float, default=0.3)
    ap.add_argument("--min-files", type=int, default=4)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--max-levels", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-folds", type=int, default=0, help="smoke test: only the first N folds")
    ap.add_argument("--max-captures", type=int, default=0,
                    help="smoke test: only use the N smallest captures that have both benign and attack flows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "diad_window.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0 = time.time()
    data = os.path.expanduser(args.data)
    pf = pq.ParquetFile(data)
    meta_json, _ = B.resolve_meta(data, "auto")
    num_cols, cat_cols = B.choose_columns(pf.schema_arrow.names, meta_json, [])
    fname = B.read_file_names(data)
    deltas = [int(x) for x in args.deltas.split(",")]
    rng = np.random.default_rng(args.seed)
    log(f"numeric {num_cols}\ncategorical {cat_cols}")

    # ---- sample: benign per capture, attack per label
    lab_c, lab_names = global_codes(pf, "label")
    cat_c, cat_names = global_codes(pf, "category")
    t = pf.read(columns=["is_attack", "file_id", "clean"])
    att_all = t.column("is_attack").to_numpy().astype(np.int8)
    fid_all = t.column("file_id").to_numpy().astype(np.int64)
    clean_f = np.bincount(fid_all, weights=t.column("clean").to_numpy(zero_copy_only=False).astype(float)) > 0
    del t
    allowed = clean_f.copy()
    log(f"clean captures {clean_f.sum()} of {len(clean_f)}")
    if args.max_captures:
        n_f = np.bincount(fid_all)
        has_b = np.bincount(fid_all, weights=(att_all == 0)) > 0
        has_a = np.bincount(fid_all, weights=(att_all == 1)) > 0
        both = [f for f in np.argsort(n_f) if has_b[f] and has_a[f] and clean_f[f]][:args.max_captures]
        both += [f for f in range(len(n_f)) if fname.get(f, "").startswith(args.fold_prefix)][:1]
        allowed[:] = False; allowed[both] = True
        log(f"smoke: captures {[fname.get(int(f), f) for f in both]}")
    ok = allowed[fid_all]
    idx = []
    for f in np.unique(fid_all[ok & (att_all == 0)]):
        r = np.flatnonzero((fid_all == f) & (att_all == 0))
        idx.append(r if len(r) <= args.cap_benign else rng.choice(r, args.cap_benign, replace=False))
    for k in np.unique(lab_c[ok & (att_all == 1)]):
        r = np.flatnonzero((lab_c == k) & (att_all == 1) & ok)
        idx.append(r if len(r) <= args.cap else rng.choice(r, args.cap, replace=False))
    idx = np.sort(np.concatenate(idx))
    N_s = len(idx)
    is_att = att_all[idx].astype(int)
    fid = fid_all[idx]
    log(f"sampled {N_s:,} of {len(lab_c):,} flows ({(is_att == 0).sum():,} benign, {is_att.sum():,} attack) "
        f"{time.time() - t0:.0f}s")

    # ---- attack split (same rule as 6.7 / 6.19), benign folds
    meta = pd.DataFrame(dict(label=np.array(lab_names, dtype=object)[lab_c[idx]],
                             category=np.array(cat_names, dtype=object)[cat_c[idx]],
                             is_attack=is_att, file_id=fid))
    del cat_c
    benign = is_att == 0
    # file_split over the attack labels only (benign flows are spread over all captures)
    am = ~benign
    t_a, plan = B.file_split(meta[am].reset_index(drop=True), idx[am], data, args.test_size, args.min_files,
                             args.seed, cap=args.test_cap)
    labs = meta["label"].to_numpy()
    rank, file_rows = B.within_file_rank(data, idx)
    pos = rank / file_rows[fid]
    test_files = set(fid[am][t_a].tolist())
    held = np.zeros(N_s, bool)                  # all sampled flows of the held-out attack captures (or time blocks)
    for lab_, p_ in plan.items():
        lf = np.unique(fid[am & (labs == lab_)])
        if p_.startswith("file holdout"):
            held |= np.isin(fid, [f for f in lf if f in test_files])
        else:                                   # block split: last test_size of the capture in time, all flows
            held |= np.isin(fid, lf) & (pos >= 1 - args.test_size)
    test_att = held & ~benign
    bg = held & benign
    folds = [f for f in sorted(fname) if fname[f].startswith(args.fold_prefix) and allowed[f]]
    if args.max_folds:
        folds = folds[:args.max_folds]
    n_ben = np.bincount(fid[benign], minlength=fid_all.max() + 1)
    log(f"held-out capture flows {held.sum():,}: attack {test_att.sum():,} of {(~benign).sum():,}, background benign "
        f"{bg.sum():,}; {len(folds)} benign folds: " + ", ".join(f"{fname.get(f, f)}={n_ben[f]:,}" for f in folds))
    for lab_, p_ in sorted(plan.items()):
        lf = np.unique(fid[am & (labs == lab_)])
        log(f"  {lab_:<26} {p_}; test: " + ", ".join(fname.get(int(f), str(f)) for f in lf
                                                      if (held & (fid == f)).any()))
    vote_q = benign | held  # flows that are test in some fold -> need vote neighbours

    # ---- per capture: read all its flows, context for the sampled ones, neighbours for the vote flows
    rg_off = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
    cols = sorted(set(num_cols + cat_cols + CODE_COLS + CTX_RAW + ["ts", "is_attack"]))
    levels = {c: {} for c in cat_cols}
    X_parts, G_parts, ctx_parts, mix_parts, gidx_parts = [], [], [], [], []
    nb_len = np.zeros(N_s, np.int64); nb_start = np.zeros(N_s, np.int64)
    NBX, NBG, nb_ref, nb_store, nb_flat = [], [], [], 0, 0
    for f in np.unique(fid):
        t1 = time.time()
        rows_f = np.flatnonzero(fid_all == f)
        rgs = sorted(set(np.searchsorted(rg_off, rows_f, side="right") - 1))
        tab = pf.read_row_groups(rgs, columns=cols)
        g_rows = np.concatenate([np.arange(rg_off[g], rg_off[g + 1]) for g in rgs])
        keep = fid_all[g_rows] == f
        tab = tab.filter(pa.array(keep)); g_rows = g_rows[keep]
        C = {"ts": num_of(tab.column("ts")), "is_attack": tab.column("is_attack").to_numpy().astype(np.int8)}
        for c in CODE_COLS:
            C[c] = codes_of(tab.column(c))[0]
        nz = lambda c: np.nan_to_num(num_of(tab.column(c)))
        pk = nz("Total Fwd Packet") + nz("Total Bwd packets")
        by = nz("Total Length of Fwd Packet") + nz("Total Length of Bwd Packet")
        du = np.clip(nz("Flow Duration"), 0, None) / 1e6          # CICFlowMeter: microseconds
        C["vals"] = {"pkts": np.log1p(np.clip(pk, 0, None)), "bytes": np.log1p(np.clip(by, 0, None)),
                     "rate": np.log1p(np.clip(pk, 0, None) / np.maximum(du, 1e-3)), "dur": du}
        pr = nz("Protocol")
        C["shares"] = {"tcp": (pr == 6).astype(np.float64), "udp": (pr == 17).astype(np.float64)}
        C["shares"].update({fl: (nz(f"{fl.upper()} Flag Count") > 0).astype(np.float64) for fl in ["syn", "rst", "fin"]})
        sel = np.flatnonzero(fid == f)                     # sampled flows of this capture (positions in idx)
        loc = np.searchsorted(g_rows, idx[sel])            # their rows in this capture
        vsel = sel[vote_q[sel]]
        vloc = np.searchsorted(g_rows, idx[vsel])
        feats, mixed, (ln, flat) = capture_context(C, loc, vloc, deltas, args.nu_cap, args.vote_delta, args.vote_max)
        # row features (numeric + global categorical codes) for sampled rows and unique neighbour rows
        nb_rows, nb_inv = np.unique(flat, return_inverse=True)
        Xn = np.column_stack([num_of(tab.column(c)) for c in num_cols]).astype(np.float32)
        Xn[~np.isfinite(Xn)] = np.nan
        Gc = []
        for c in cat_cols:
            cc, dic = codes_of(tab.column(c))
            gmap = np.array([levels[c].setdefault(v, len(levels[c])) for v in dic] + [-1], np.int64)
            Gc.append(gmap[cc])                             # -1 (null) indexes the appended -1
        Gc = np.column_stack(Gc) if Gc else np.zeros((len(du), 0), np.int64)
        X_parts.append(Xn[loc]); G_parts.append(Gc[loc]); gidx_parts.append(sel)
        ctx_parts.append(np.column_stack([feats[k] for k in feats]))
        mix_parts.append(np.column_stack([mixed[k] for k in mixed]))
        # neighbour references index the global store NBX/NBG; nb_ref is the flat list of them
        nb_ref.append(nb_inv.ravel() + nb_store)
        nb_len[vsel] = ln
        nb_start[vsel] = nb_flat + np.r_[0, np.cumsum(ln)[:-1]]
        NBX.append(Xn[nb_rows]); NBG.append(Gc[nb_rows])
        nb_store += len(nb_rows); nb_flat += len(flat)
        ctx_names = list(feats); mix_names = list(mixed)
        log(f"  {fname.get(int(f), f):<32} {len(g_rows):>11,} flows, {len(sel):>7,} sampled, "
            f"{len(nb_rows):>8,} vote rows  {time.time() - t1:.0f}s")
        del tab, C, Xn, Gc
    order = np.argsort(np.concatenate(gidx_parts))
    assert np.array_equal(np.concatenate(gidx_parts)[order], np.arange(N_s))
    Xnum = np.concatenate(X_parts)[order]; Gcat = np.concatenate(G_parts)[order]
    CTX = np.concatenate(ctx_parts)[order]; MIX = np.concatenate(mix_parts)[order]
    NBX = np.concatenate(NBX); NBG = np.concatenate(NBG); nb_ref = np.concatenate(nb_ref)
    del X_parts, G_parts, ctx_parts, mix_parts
    # categoricals: ordinal codes by frequency among the sampled flows (label-free), rare -> one code
    def ordinal(Gs, G_list):
        outs = []
        for j, c in enumerate(cat_cols):
            L = len(levels[c])
            cnt = np.bincount(Gs[:, j][Gs[:, j] >= 0], minlength=L)
            top = np.argsort(-cnt, kind="stable")[:args.max_levels]
            lut = np.full(L + 1, len(top), np.float32); lut[top] = np.arange(len(top)); lut[-1] = np.nan
            outs.append([lut[np.where(G[:, j] >= 0, G[:, j], L)] for G in G_list])
        return [np.column_stack([o[i] for o in outs]) if outs else np.zeros((len(G_list[i]), 0), np.float32)
                for i in range(len(G_list))]
    Xc, NBc = ordinal(Gcat, [Gcat, NBG])
    Xrow = np.column_stack([Xnum, Xc]).astype(np.float32)
    NBrow = np.column_stack([NBX, NBc]).astype(np.float32)
    del Gcat, NBG, NBX, Xnum, Xc, NBc
    log(f"features: row {Xrow.shape[1]}, context {CTX.shape[1]}, vote store {len(NBrow):,} rows; "
        f"read + context {time.time() - t0:.0f}s")

    ci = {n: i for i, n in enumerate(ctx_names)}
    sets = {}
    for s in args.sets.split(","):
        kind, D = s[:3], s[3:]
        pre = (f"src{D}_",) if kind == "src" else (f"slice{D}_", f"src{D}_", f"dst{D}_")
        sets[f"ctx-{s}"] = [ci[n] for n in ctx_names if n.startswith(pre)]
    ens_set = f"ctx-all{max(int(s[3:]) for s in args.sets.split(',') if s.startswith('all'))}" \
        if any(s.startswith("all") for s in args.sets.split(",")) else None
    mix_src = MIX[:, mix_names.index(f"src{min(deltas, key=lambda d: abs(d - args.vote_delta))}")]

    def vote(model, te, fill=False):
        """mean attack probability of the row model over each test flow's neighbour flows."""
        ln, st = nb_len[te], nb_start[te]
        ref = nb_ref[np.repeat(st - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())]
        u, inv = np.unique(ref, return_inverse=True)
        Xu = np.nan_to_num(NBrow[u], nan=-1) if fill else NBrow[u]
        p = model.predict_proba(Xu)[:, 1][inv.ravel()]
        owner = np.repeat(np.arange(len(te)), ln)
        return np.bincount(owner, weights=p, minlength=len(te)) / np.maximum(ln, 1)

    results = []
    for f in folds:
        cname = fname.get(f, str(f))
        test = held | (fid == f)
        train = ~test
        tr, te = np.flatnonzero(train), np.flatnonzero(test)
        ytr, yte = is_att[tr], is_att[te]
        kind = np.where(held[te], 1, 2) * (yte == 0)        # 0 attack, 1 background benign, 2 benign capture
        log(f"\n  fold {cname}: train {len(tr):,} ({(ytr == 0).sum():,} benign, {ytr.sum():,} attack), "
            f"test {len(te):,} ({(kind == 1).sum():,} background + {(kind == 2).sum():,} capture benign; "
            f"{mix_src[te][kind == 1].mean():.3f} / {mix_src[te][kind == 2].mean():.3f} of them in src windows with "
            f"attack flows)")
        for cw in args.weights.split(","):
            w = weights(ytr, cw)
            mk = lambda: XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1, tree_method="hist",
                                       n_jobs=args.threads, random_state=args.seed, objective="binary:logistic")
            scores, secs = {}, {}
            t1 = time.time()
            m = mk(); m.fit(Xrow[tr], ytr, sample_weight=w)
            scores["xgb-row"] = m.predict_proba(Xrow[te])[:, 1]
            scores["xgb-vote"] = vote(m, te)
            secs["xgb-row"] = secs["xgb-vote"] = time.time() - t1
            if not args.no_rf:
                t1 = time.time()
                m = RandomForestClassifier(n_estimators=args.rf_trees, n_jobs=args.threads, random_state=args.seed)
                m.fit(np.nan_to_num(Xrow[tr], nan=-1), ytr, sample_weight=w)
                scores["rf-row"] = m.predict_proba(np.nan_to_num(Xrow[te], nan=-1))[:, 1]
                scores["rf-vote"] = vote(m, te, fill=True)
                secs["rf-row"] = secs["rf-vote"] = time.time() - t1
            for name, cidx in sets.items():
                t1 = time.time()
                X = np.column_stack([Xrow, CTX[:, cidx]])
                m = mk(); m.fit(X[tr], ytr, sample_weight=w)
                scores[name] = m.predict_proba(X[te])[:, 1]
                secs[name] = time.time() - t1
                if cw == "none" and name == ens_set:
                    imp = dict(zip(num_cols + cat_cols + [ctx_names[i] for i in cidx],
                                   map(float, m.feature_importances_)))
                    top = sorted(imp.items(), key=lambda kv: -kv[1])[:10]
                    log("    top features " + ", ".join(f"{k}={v:.3f}" for k, v in top))
            if ens_set:
                scores["ens"] = (scores["xgb-vote"] + scores[ens_set]) / 2
                secs["ens"] = secs["xgb-vote"] + secs[ens_set]
            mb = mix_src[te]
            for model, s in scores.items():
                p = (s >= 0.5).astype(int)
                r = dict(fold=cname, model=model, class_weight=cw, train=len(tr), test=len(te),
                         test_benign=int((yte == 0).sum()),
                         macro_f1=float(f1_score(yte, p, average="macro")),
                         benign_recall=float((p[yte == 0] == 0).mean()),
                         attack_recall=float((p[yte == 1] == 1).mean()),
                         benign_recall_mixedsrc=float((p[(yte == 0) & mb] == 0).mean()) if ((yte == 0) & mb).any() else None,
                         benign_recall_puresrc=float((p[(yte == 0) & ~mb] == 0).mean()) if ((yte == 0) & ~mb).any() else None,
                         seconds=round(secs[model], 1), **ranking(s, yte))
                for k, nm in ((1, "bg"), (2, "cap")):
                    sub = (kind == 0) | (kind == k)
                    r[f"benign_recall_{nm}"] = float((p[kind == k] == 0).mean())
                    r.update({f"{key}_{nm}": v for key, v in ranking(s[sub], yte[sub]).items()})
                results.append(r)
                log(f"    {model:<11}[{cw:<4}] F1={r['macro_f1']:.4f} attR={r['attack_recall']:.4f} "
                    f"benR bg/cap={r['benign_recall_bg']:.4f}/{r['benign_recall_cap']:.4f} "
                    f"AUC bg/cap={r['auroc_bg']:.4f}/{r['auroc_cap']:.4f} "
                    f"benR@.99 bg/cap={r['benignR@attR0.99_bg']:.4f}/{r['benignR@attR0.99_cap']:.4f} "
                    f"benR mixed/pure={B.fmt(r['benign_recall_mixedsrc'])}/{B.fmt(r['benign_recall_puresrc'])} "
                    f"{r['seconds']:.0f}s")
            (out / "diad_window.json").write_text(json.dumps(dict(
                args=vars(args), row_features=num_cols + cat_cols, context_features=ctx_names,
                folds={fname.get(g, str(g)): int(n_ben[g]) for g in folds}, split_plan=plan,
                held_out={fname.get(int(g), str(g)): int((held & (fid == g)).sum()) for g in np.unique(fid[held])},
                results=results), indent=1))
    log(f"\ndiad_window.json in {out.resolve()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
