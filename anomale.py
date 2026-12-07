#!/usr/bin/env python
"""Review step 3: re-run a published self-supervised NIDS (Anomal-E, Caville et al., Knowledge-Based Systems 258, 2022,
code github.com/waimorris/Anomal-E @60510826) under the published protocol and under ours.

Anomal-E (ported 1:1 from the authors' notebook, DGL replaced by index_add so it runs on our CentOS 7 / torch 2.5 env):
  * graph: nodes = IP addresses, every flow is an edge, the multigraph is made directed (each flow -> u->v and v->u),
    node features = ones(edim), edge features = flow features after a row-wise L2 Normalizer
  * E-GraphSAGE layer: h_neigh(n) = mean of the features of edges arriving at n; h(n) = ReLU(W_apply[1, h_neigh]) (128-d);
    edge embedding = W_edge[h(u), h(v)] (256-d)  -- note: it does not contain the flow's own features
  * Deep Graph Infomax: corruption = permuting edge features, summary = sigmoid(mean edge embedding), bilinear
    discriminator, BCE; Adam 1e-3, 4000 full-batch epochs, best-loss weights
  * detectors (PyOD / sklearn): Isolation Forest, HBOS, PCA, CBLOF, fitted on benign training edges ("benign") or on all
    training edges ("all"); the test graph is built from test flows only and embedded with the trained encoder.

Protocols
  pub : as published -- stratified random 70/30 row split; categoricals target-encoded WITH the attack label
        (category_encoders defaults); detector hyperparameters and contamination picked by best macro-F1 ON THE TEST SET;
        both directions of every test flow scored (each flow counted twice).
  ours: file split of baselines.py (test cap 0.3) -- whole capture files held out; categoricals ordinal-encoded from
        training rows without labels; fixed detector hyperparameters; every flow scored once (its forward edge);
        threshold-free metrics, plus macro-F1 at the 99th percentile of the benign training scores.

Inputs given to the same detectors
  raw      : the normalised flow features (what Anomal-E compares against)
  anomale  : Anomal-E edge embedding (DGI-trained)
  untrained: the same encoder with its random initial weights (tests whether DGI training matters)
  ctx      : [mean edge features at u, mean edge features at v] -- the encoder's input without any learning
  raw+ctx  : [flow, ctx]
Supervised reference (ours only): XGBoost, binary, sqrt class weighting, on raw and raw+ctx.

Usage (env torch): python anomale.py --data ~/datasets/UNSW-NB15.parquet --seed 42 --out results/anomale_unsw_s42
"""
import argparse, json, os, sys, time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer

sys.path.insert(0, os.path.expanduser("~/ciciot2023"))
from baselines import encode_categoricals, file_split  # noqa: E402

IP_COLS = {"UNSW-NB15": ("srcip", "dstip"), "IoT-23": ("id.orig_h", "id.resp_h"), "BoT-IoT": ("saddr", "daddr"),
           "MQTT-IoT-IDS2020_biflow": ("ip_src", "ip_dst"), "MQTT-IoT-IDS2020_uniflow": ("ip_src", "ip_dst")}
META = ["label", "category", "is_attack", "file_id"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ data
def load(path, n, seed):
    name = os.path.basename(path).replace(".parquet", "")
    meta = json.load(open(path.replace(".parquet", ".meta.json")))
    num, cat = meta["feature_columns"], meta.get("categorical_columns", [])
    src, dst = IP_COLS[name]
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    idx = np.arange(total)
    if n and n < total:  # same row sample as baselines.load_sample for the same seed
        idx = np.sort(np.random.default_rng(seed).choice(total, size=n, replace=False))
    cols = num + cat + [src, dst] + META
    parts, start = [], 0
    for g in range(pf.metadata.num_row_groups):
        size = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(idx, [start, start + size])
        if hi > lo:
            parts.append(pf.read_row_group(g, columns=cols).take(idx[lo:hi] - start))
        start += size
    df = pa.concat_tables(parts).to_pandas()
    X = df[num].to_numpy(dtype=np.float64)
    X[~np.isfinite(X)] = 0.0  # notebook: inf -> NaN -> 0
    cats = {c: df[c] for c in cat}
    ips = (df[src].astype(str).to_numpy(), df[dst].astype(str).to_numpy())
    lab = df[META].reset_index(drop=True)
    log(f"{name}: loaded {len(df):,} of {total:,} rows, {len(num)} numeric + {len(cat)} categorical")
    return name, X, cats, ips, lab, idx, num, cat


def target_encode(cats, tr, y, min_samples_leaf=20, smoothing=10.0):
    """category_encoders.TargetEncoder defaults (as used by the notebook), fitted on training rows with the label."""
    out = []
    prior = y[tr].mean()
    for c, s in cats.items():
        v = s.astype(str).to_numpy()
        vt, yt = v[tr], y[tr]
        uniq, inv = np.unique(vt, return_inverse=True)
        cnt = np.bincount(inv); mean = np.bincount(inv, weights=yt) / cnt
        smoove = 1 / (1 + np.exp(-(cnt - min_samples_leaf) / smoothing))
        enc = prior * (1 - smoove) + mean * smoove
        enc[cnt == 1] = prior
        lut = dict(zip(uniq, enc))
        out.append(np.array([lut.get(x, prior) for x in v]))
    return np.column_stack(out) if out else np.zeros((len(y), 0))


# ------------------------------------------------------------------------------------------------ graph + model
class Graph:
    """Directed multigraph as in the notebook: flow i -> edge i (u->v) and edge n+i (v->u)."""

    def __init__(self, src_ip, dst_ip, feats, device):
        nodes, inv = np.unique(np.concatenate([src_ip, dst_ip]), return_inverse=True)
        n = len(src_ip)
        u, v = inv[:n], inv[n:]
        self.n_nodes, self.n_flows = len(nodes), n
        self.src = torch.as_tensor(np.concatenate([u, v]), device=device)
        self.dst = torch.as_tensor(np.concatenate([v, u]), device=device)
        f = torch.as_tensor(feats, dtype=torch.float32, device=device)
        self.efeat = torch.cat([f, f], 0)
        self.indeg = torch.zeros(self.n_nodes, device=device).index_add_(0, self.dst, torch.ones_like(self.dst, dtype=torch.float32))

        # sparse operators (CSR, no atomic adds; much faster with few nodes or hub nodes, same values):
        # M_in: mean over incoming edges; GT_src / GT_dst: transposes of the edge->node gathers, for their backward pass
        E, ar = len(self.src), torch.arange(len(self.src), device=device)
        csr = lambda r, c, v: torch.sparse_coo_tensor(torch.stack([r, c]), v, (self.n_nodes, E)).coalesce().to_sparse_csr()
        self.M_in = csr(self.dst, ar, 1.0 / self.indeg.clamp(min=1)[self.dst])
        self.GT_src = csr(self.src, ar, torch.ones(E, device=device))
        self.GT_dst = csr(self.dst, ar, torch.ones(E, device=device))

    def mean_in(self, e):
        return self.M_in @ e


class Gather(torch.autograd.Function):
    """A[idx] whose backward is a CSR product with the precomputed transpose instead of an atomic index_add."""

    @staticmethod
    def forward(ctx, A, idx, GT):
        ctx.GT = GT
        return A[idx]

    @staticmethod
    def backward(ctx, g):
        return ctx.GT @ g, None, None


class SAGELayer(nn.Module):
    def __init__(self, ndim_in, edims, ndim_out=128):
        super().__init__()
        self.W_apply = nn.Linear(ndim_in + edims, ndim_out)
        self.W_edge = nn.Linear(128 * 2, 256)
        nn.init.xavier_uniform_(self.W_apply.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, g, nfeats, efeats):
        h_neigh = g.mean_in(efeats)                       # update_all(copy edge h, mean)
        h = F.relu(self.W_apply(torch.cat([nfeats, h_neigh], 1)))
        # W_edge([h_u, h_v]) = W1 h_u + W2 h_v + b: project per node, then gather (identical up to float rounding,
        # avoids a (2 x flows) x 512 matmul)
        W1, W2 = self.W_edge.weight[:, :128], self.W_edge.weight[:, 128:]
        return h, Gather.apply(h @ W1.T, g.src, g.GT_src) + Gather.apply(h @ W2.T, g.dst, g.GT_dst) + self.W_edge.bias


class DGI(nn.Module):
    def __init__(self, ndim_in, edim):
        super().__init__()
        self.layer = SAGELayer(ndim_in, edim)
        self.W = nn.Parameter(torch.empty(256, 256))
        b = 1.0 / np.sqrt(256)
        nn.init.uniform_(self.W, -b, b)
        self.bce = nn.BCEWithLogitsLoss()

    def encode(self, g, corrupt=False):
        e = g.efeat
        if corrupt:
            e = e[torch.randperm(e.shape[0], device=e.device)]
        nf = torch.ones(g.n_nodes, e.shape[1], device=e.device)
        return self.layer(g, nf, e)[1]

    def forward(self, g):
        pos, neg = self.encode(g), self.encode(g, corrupt=True)
        s = torch.sigmoid(pos.mean(0))
        lp, ln = pos @ (self.W @ s), neg @ (self.W @ s)
        return self.bce(lp, torch.ones_like(lp)) + self.bce(ln, torch.zeros_like(ln))


def train_dgi(g, edim, epochs, seed, device):
    torch.manual_seed(seed)
    m = DGI(edim, edim).to(device)
    untrained = {k: v.clone() for k, v in m.state_dict().items()}
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=0.0)
    best, best_state, curve, t0 = 1e9, None, [], time.time()
    for ep in range(epochs):
        m.train(); opt.zero_grad()
        loss = m(g); loss.backward(); opt.step()
        if loss.item() < best:
            best, best_ep = loss.item(), ep
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if ep % 100 == 0 or ep == epochs - 1:
            curve.append((ep, round(loss.item(), 5)))
        if ep % 500 == 0:
            log(f"  DGI epoch {ep} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    m.load_state_dict(best_state)
    return m, untrained, dict(curve=curve, best_loss=best, best_epoch=best_ep, seconds=round(time.time() - t0, 1))


@torch.no_grad()
def embed(m, g):
    m.eval()
    return m.encode(g).cpu().numpy()


def ctx_feats(g):
    f = g.efeat[: g.n_flows]
    mn = g.mean_in(g.efeat)
    u, v = g.src, g.dst
    ctx = torch.cat([mn[u], mn[v]], 1).cpu().numpy()            # for all directed edges
    raw = g.efeat.cpu().numpy()
    return raw, ctx


# ------------------------------------------------------------------------------------------------ detectors + metrics
def make_detector(name, p, seed):
    from pyod.models.cblof import CBLOF
    from pyod.models.hbos import HBOS
    from pyod.models.pca import PCA
    if name == "iforest":
        return IsolationForest(n_estimators=p, random_state=seed, n_jobs=14)
    if name == "hbos":
        return HBOS(n_bins=p)
    if name == "pca":
        return PCA(n_components=p, random_state=seed)
    if name == "cblof":
        return CBLOF(n_clusters=p, random_state=seed)


GRID = {"iforest": [20, 50, 100, 150], "hbos": [5, 10, 15, 20, 25, 30], "pca": [5, 10, 15, 20, 25, 30],
        "cblof": [2, 3, 5, 7, 9, 10]}
FIXED = {"iforest": 100, "hbos": 10, "pca": 10, "cblof": 8}
FALLBACK = {"cblof": [10, 5, 3, 2]}  # fixed order, used only if the setting before it raises
CONT = [0.001, 0.01, 0.04, 0.05, 0.1, 0.2]


def fit_score(det, p, Xfit, Xtest, seed):
    if det == "pca":
        p = min(p, Xfit.shape[1])
    d = make_detector(det, p, seed)
    d.fit(Xfit)
    if det == "iforest":
        return -d.score_samples(Xfit), -d.score_samples(Xtest)
    return d.decision_scores_, d.decision_function(Xtest)


def metrics(y, s):
    s = np.nan_to_num(s, nan=0.0, posinf=1e30, neginf=-1e30)
    a, b = s[y == 1], s[y == 0]
    out = dict(auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)))
    t = np.quantile(a, 0.01)
    out["benignR@attR0.99"] = float((b < t).mean())
    t = np.quantile(b, 0.99)
    out["attackR@benR0.99"] = float((a > t).mean())
    return out


def at_threshold(y, s, t):
    p = (s > t).astype(int)
    return dict(macro_f1=float(f1_score(y, p, average="macro")), benign_recall=float((p[y == 0] == 0).mean()),
                attack_recall=float((p[y == 1] == 1).mean()))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--protocols", default="ours,pub")
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--fit-cap", type=int, default=200_000, help="max training rows a detector is fitted on")
    ap.add_argument("--test-cap", type=float, default=0.3)
    ap.add_argument("--detectors", default="iforest,hbos,pca,cblof")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed)
    name, X, cats, (sip, dip), lab, idx, num, cat = load(os.path.expanduser(a.data), a.sample, a.seed)
    y_all = lab["is_attack"].to_numpy().astype(int)
    res, info = [], dict(args=vars(a), dataset=name, rows=len(y_all), attack_share=float(y_all.mean()))

    for proto in a.protocols.split(","):
        T0 = time.time()
        if proto == "pub":
            strat = lab["label"].astype(str).to_numpy().copy()
            u_, c_ = np.unique(strat, return_counts=True)
            strat[np.isin(strat, u_[c_ < 2])] = "_rare"     # stratification needs >= 2 rows per class
            if (strat == "_rare").sum() == 1:                 # a single rare row: put it in the majority class
                strat[strat == "_rare"] = u_[c_.argmax()]
            tr, te = train_test_split(np.arange(len(y_all)), test_size=0.3, random_state=a.seed, stratify=strat)
            C = target_encode(cats, tr, y_all)
            split_desc = "stratified random 70/30"
        else:
            test_mask, plan = file_split(lab, idx, os.path.expanduser(a.data), 0.2, 4, a.seed, cap=a.test_cap)
            tr, te = np.where(~test_mask)[0], np.where(test_mask)[0]
            C, _ = encode_categoricals(cats, tr, 64)
            C = np.nan_to_num(C, nan=0.0) if C is not None else np.zeros((len(y_all), 0))
            split_desc = plan
        F_all = np.column_stack([X, C])
        nz = Normalizer().fit(F_all[tr])
        Ftr, Fte = nz.transform(F_all[tr]), nz.transform(F_all[te])
        ytr, yte = y_all[tr], y_all[te]
        info[f"{proto}/split"] = split_desc
        info[f"{proto}/sizes"] = dict(train=len(tr), test=len(te), test_attack_share=float(yte.mean()),
                                      train_benign=int((ytr == 0).sum()), test_benign=int((yte == 0).sum()))
        log(f"[{proto}] train {len(tr):,} test {len(te):,} (attack share test {yte.mean():.3f}), features {F_all.shape[1]}")
        gtr = Graph(sip[tr], dip[tr], Ftr, dev); gte = Graph(sip[te], dip[te], Fte, dev)
        info[f"{proto}/graph"] = dict(train_nodes=gtr.n_nodes, test_nodes=gte.n_nodes)
        m, init_state, tinfo = train_dgi(gtr, F_all.shape[1], a.epochs, a.seed, dev)
        info[f"{proto}/dgi"] = tinfo
        log(f"[{proto}] DGI best loss {tinfo['best_loss']:.4f} at epoch {tinfo['best_epoch']} ({tinfo['seconds']}s); "
            f"graph nodes train {gtr.n_nodes} test {gte.n_nodes}")
        E = {"anomale": (embed(m, gtr), embed(m, gte))}
        m.load_state_dict(init_state)
        E["untrained"] = (embed(m, gtr), embed(m, gte))
        rtr, ctr = ctx_feats(gtr); rte, cte = ctx_feats(gte)
        E["raw"] = (rtr, rte); E["ctx"] = (ctr, cte)
        E["raw+ctx"] = (np.hstack([rtr, ctr]), np.hstack([rte, cte]))
        del m; torch.cuda.empty_cache()
        # edges evaluated: pub = both directions (as published), ours = forward edge of each flow
        ntr, nte = gtr.n_flows, gte.n_flows
        if proto == "pub":
            ytr_e, yte_e, sel_tr, sel_te = np.r_[ytr, ytr], np.r_[yte, yte], slice(None), slice(None)
        else:
            ytr_e, yte_e, sel_tr, sel_te = ytr, yte, slice(0, ntr), slice(0, nte)
        for inp, (A, B) in E.items():
            A, B = A[sel_tr], B[sel_te]
            for fit in ["benign", "all"]:
                pool = np.where(ytr_e == 0)[0] if fit == "benign" else np.arange(len(ytr_e))
                if len(pool) > a.fit_cap:
                    pool = np.sort(rng.choice(pool, a.fit_cap, replace=False))
                for det in a.detectors.split(","):
                    t0 = time.time()
                    try:
                        if proto == "pub":   # published: grid incl. contamination, best macro-F1 on the test set
                            best = None
                            for p in GRID[det]:
                                try:  # the notebook skips settings that raise (CBLOF)
                                    s_fit, s_te = fit_score(det, p, A[pool], B, a.seed)
                                except ValueError:
                                    continue
                                for c in CONT:
                                    r = at_threshold(yte_e, s_te, np.quantile(s_fit, 1 - c))
                                    if best is None or r["macro_f1"] > best["macro_f1"]:
                                        best = dict(r, param=p, contamination=c, **metrics(yte_e, s_te))
                            if best is None:
                                raise ValueError("no grid setting could be fitted")
                            row = best
                        else:
                            for p in [FIXED[det]] + FALLBACK.get(det, []):
                                try:
                                    s_fit, s_te = fit_score(det, p, A[pool], B, a.seed)
                                    break
                                except ValueError:
                                    if p == ([FIXED[det]] + FALLBACK.get(det, []))[-1]:
                                        raise
                            row = dict(metrics(yte_e, s_te), param=p)
                            if fit == "benign":
                                row.update({f"{k}@benign99": v for k, v in
                                            at_threshold(yte_e, s_te, np.quantile(s_fit, 0.99)).items()})
                    except Exception as ex:  # e.g. CBLOF cannot separate large/small clusters
                        row = dict(error=repr(ex)[:200])
                    row.update(protocol=proto, input=inp, fit=fit, detector=det, seconds=round(time.time() - t0, 1),
                               n_fit=len(pool), n_test=len(yte_e))
                    res.append(row)
                    log(f"[{proto}] {inp:<9} {fit:<6} {det:<7} " + " ".join(
                        f"{k} {row[k]:.3f}" for k in ["auroc", "benignR@attR0.99", "attackR@benR0.99", "macro_f1",
                                                       "macro_f1@benign99"] if k in row) + f" ({row['seconds']}s)")
                    json.dump(dict(info=info, results=res), open(f"{a.out}/anomale.json", "w"), indent=1)
        if proto == "ours":  # supervised reference on the same rows
            from xgboost import XGBClassifier
            spw = float(np.sqrt((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
            for inp in ["raw", "raw+ctx"]:
                A, B = E[inp][0][:ntr], E[inp][1][:nte]
                t0 = time.time()
                clf = XGBClassifier(n_estimators=200, tree_method="hist", n_jobs=14, random_state=a.seed,
                                    scale_pos_weight=spw, eval_metric="logloss")
                clf.fit(A, ytr)
                s = clf.predict_proba(B)[:, 1]
                row = dict(metrics(yte, s), **at_threshold(yte, s, 0.5), protocol=proto, input=inp, fit="supervised",
                           detector="xgboost", seconds=round(time.time() - t0, 1), n_fit=len(ytr), n_test=len(yte))
                res.append(row)
                log(f"[{proto}] {inp:<9} supervised xgboost auroc {row['auroc']:.3f} macro_f1 {row['macro_f1']:.3f} "
                    f"benR {row['benign_recall']:.3f} attR {row['attack_recall']:.3f}")
        info[f"{proto}/seconds"] = round(time.time() - T0, 1)
        json.dump(dict(info=info, results=res), open(f"{a.out}/anomale.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
