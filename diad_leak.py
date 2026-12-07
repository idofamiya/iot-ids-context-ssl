#!/usr/bin/env python
"""CIC IoT-DIAD 2024: can a per-flow model tell an attack capture from a benign capture WITHOUT attack traffic?
(REPORT 6.26, analysis B; pre-registration prereg_diad.md)

B1  capture-artefact test. Benign-by-behaviour flows only:
      class 0 = flows of the 4 BenignTraffic captures,
      class 1 = background flows of the clean attack captures (is_attack 0 and attack_host False: they touch no host
                of an attack pair) - ordinary device traffic that the dataset's per-capture label calls "attack".
    XGBoost on the 77 row features; whole captures held out. AUROC near 0.5 = no capture artefact; high AUROC = a
    per-flow model can learn the capture label from non-attack traffic (date, device mix, network state).
    B1-pib: class 1 restricted to directed host pairs that also occur in the benign captures.
    B1-other: the non-clean attack captures (ICMP floods, Mirai, web, spoofing, recon, brute force; per-capture label
              only), class 1 = their flows of host pairs that occur in benign captures (may still hold attack flows).
B2  consequence: XGBoost trained on the per-capture label (capture_attack, all flows of the training captures) vs on
    the per-flow label (is_attack), both on clean captures; share of held-out background flows (attack_host False) and
    of the held-out benign capture flagged as attack at 0.5, attack recall on the held-out attack flows.

Split (per seed and fold): fold f holds out benign capture f; the held-out attack captures are a random
ceil(--test-share * n) of each family's clean captures (families with one capture stay in training), the same
for all folds of a seed. Sampling: up to --cap flows per capture and class.

Usage: python diad_leak.py --seed 42 --threads 14 --out results/diadleak_s42
"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

import baselines as B


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CIC-IoT-DIAD-2024.parquet")
    ap.add_argument("--cap", type=int, default=20000, help="max sampled flows per capture and class")
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--xgb-rounds", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "diad_leak.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0 = time.time()
    data = os.path.expanduser(args.data)
    meta_json, _ = B.resolve_meta(data, "auto")
    feats = list(meta_json["feature_columns"])
    rng = np.random.default_rng(args.seed)
    t = pq.read_table(data, columns=["file_id", "family", "clean", "capture_attack", "is_attack", "attack_host",
                                     "pair_in_benign"])
    fid = t["file_id"].to_numpy().astype(np.int64)
    fam_all = t["family"].to_numpy(zero_copy_only=False)
    clean = t["clean"].to_numpy(zero_copy_only=False).astype(bool)
    capatt = t["capture_attack"].to_numpy().astype(np.int8)
    isatt = t["is_attack"].to_numpy().astype(np.int8)
    ahost = t["attack_host"].to_numpy(zero_copy_only=False).astype(bool)
    pib = t["pair_in_benign"].to_numpy(zero_copy_only=False).astype(bool)
    del t
    nF = fid.max() + 1
    fam_of = {int(f): fam_all[np.flatnonzero(fid == f)[0]] for f in range(nF)}
    fname = B.read_file_names(data)
    ben_caps = [f for f in range(nF) if fam_of[f] == "Benign"]
    clean_att = [f for f in range(nF) if fam_of[f] != "Benign" and clean[np.flatnonzero(fid == f)[0]]]
    other_att = [f for f in range(nF) if fam_of[f] != "Benign" and f not in clean_att]

    def heldout(caps):
        by = {}
        for f in caps:
            by.setdefault(fam_of[f], []).append(f)
        held = []
        for fam, fs in sorted(by.items()):
            if len(fs) >= 2:
                held += list(rng.permutation(fs)[:math.ceil(args.test_share * len(fs))])
        return set(int(x) for x in held)

    held_clean, held_other = heldout(clean_att), heldout(other_att)
    log(f"benign captures {len(ben_caps)}, clean attack captures {len(clean_att)} (held out {len(held_clean)}), "
        f"other attack captures {len(other_att)} (held out {len(held_other)})")
    log("held out: " + ", ".join(sorted(fname.get(f, str(f)) for f in held_clean | held_other)))

    def sample(mask):
        rows = []
        for f in np.unique(fid[mask]):
            r = np.flatnonzero(mask & (fid == f))
            rows.append(r if len(r) <= args.cap else rng.choice(r, args.cap, replace=False))
        return np.sort(np.concatenate(rows)) if rows else np.zeros(0, np.int64)

    is_ben_cap = np.isin(fid, ben_caps)
    bgmask = np.isin(fid, clean_att) & (isatt == 0) & ~ahost
    sets = {
        "B1": (sample(is_ben_cap), sample(bgmask), np.isin(fid, clean_att)),
        "B1-pib": (None, sample(bgmask & pib), np.isin(fid, clean_att)),
        "B1-other": (None, sample(np.isin(fid, other_att) & pib), np.isin(fid, other_att)),
    }
    ben_rows = sets["B1"][0]
    # B2: all flows of clean captures (benign captures + clean attack captures), capped per capture and label
    b2_rows = np.sort(np.concatenate([sample(is_ben_cap), sample(np.isin(fid, clean_att) & (isatt == 1)),
                                      sample(bgmask), sample(np.isin(fid, clean_att) & (isatt == 0) & ahost)]))
    need = np.unique(np.concatenate([ben_rows] + [s[1] for s in sets.values()] + [b2_rows]))
    log(f"reading {len(need):,} rows of {len(fid):,}  {time.time() - t0:.0f}s")
    pf = pq.ParquetFile(data)
    rg_off = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
    X = np.empty((len(need), len(feats)), np.float32)
    for g in range(pf.metadata.num_row_groups):
        a, b = np.searchsorted(need, [rg_off[g], rg_off[g + 1]])
        if a == b:
            continue
        tab = pf.read_row_group(g, columns=feats)
        M = np.column_stack([tab[c].to_numpy(zero_copy_only=False) for c in feats]).astype(np.float32)
        X[a:b] = M[need[a:b] - rg_off[g]]
    X[~np.isfinite(X)] = np.nan
    row_of = lambda r: np.searchsorted(need, r)
    log(f"features read {time.time() - t0:.0f}s")

    mk = lambda: XGBClassifier(n_estimators=args.xgb_rounds, max_depth=8, learning_rate=0.1, tree_method="hist",
                               n_jobs=args.threads, random_state=args.seed, objective="binary:logistic")

    def bal(y):
        cnt = np.bincount(y, minlength=2).astype(float)
        w = (1.0 / cnt)[y]
        return w / w.mean()

    results = []
    for fb in ben_caps:
        cb = fname.get(fb, str(fb))
        log(f"\n  fold {cb}")
        for name, (_, pos_rows, _) in sets.items():
            held_att = held_clean if name != "B1-other" else held_other
            r0, r1 = ben_rows, pos_rows
            tr0, te0 = r0[fid[r0] != fb], r0[fid[r0] == fb]
            tr1, te1 = r1[~np.isin(fid[r1], list(held_att))], r1[np.isin(fid[r1], list(held_att))]
            if len(te1) == 0 or len(te0) == 0:
                log(f"    {name}: empty test side, skipped"); continue
            Xtr = X[row_of(np.concatenate([tr0, tr1]))]; ytr = np.r_[np.zeros(len(tr0), int), np.ones(len(tr1), int)]
            Xte = X[row_of(np.concatenate([te0, te1]))]; yte = np.r_[np.zeros(len(te0), int), np.ones(len(te1), int)]
            m = mk(); m.fit(Xtr, ytr, sample_weight=bal(ytr))
            s = m.predict_proba(Xte)[:, 1]
            auc = float(roc_auc_score(yte, s))
            per = {fname.get(int(f), str(f)): float((s[len(te0):][fid[te1] == f] >= 0.5).mean()) for f in np.unique(fid[te1])}
            imp = sorted(zip(feats, map(float, m.feature_importances_)), key=lambda kv: -kv[1])[:5]
            r = dict(analysis=name, fold=cb, train=[len(tr0), len(tr1)], test=[len(te0), len(te1)], auroc=auc,
                     flag_benign_capture=float((s[:len(te0)] >= 0.5).mean()),
                     flag_attack_capture=float((s[len(te0):] >= 0.5).mean()), flag_per_capture=per,
                     top_features=imp)
            results.append(r)
            log(f"    {name:<9} train {len(tr0):,}/{len(tr1):,} test {len(te0):,}/{len(te1):,}  AUROC={auc:.4f}  "
                f"flagged: benign cap {r['flag_benign_capture']:.3f}, attack-capture background {r['flag_attack_capture']:.3f}"
                f"  top " + ", ".join(f"{k}={v:.2f}" for k, v in imp[:3]))
        # B2
        rows = b2_rows
        test = ((fid[rows] == fb) | np.isin(fid[rows], list(held_clean)))
        train = ~np.isin(fid[rows], list(held_clean)) & (fid[rows] != fb)
        tr, te = rows[train], rows[test]
        kind_te = np.where(fid[te] == fb, "bencap", np.where(isatt[te] == 1, "attack",
                                                           np.where(ahost[te], "bg_attackhost", "bg")))
        for lab_name, y_all in (("capture", capatt), ("flow", isatt)):
            ytr = y_all[tr].astype(int)
            m = mk(); m.fit(X[row_of(tr)], ytr, sample_weight=np.sqrt(bal(ytr)))
            p = m.predict_proba(X[row_of(te)])[:, 1] >= 0.5
            r = dict(analysis="B2", label=lab_name, fold=cb, train=int(len(tr)),
                     **{f"flag_{k}": float(p[kind_te == k].mean()) for k in ["bencap", "bg", "bg_attackhost", "attack"]
                        if (kind_te == k).any()},
                     n={k: int((kind_te == k).sum()) for k in ["bencap", "bg", "bg_attackhost", "attack"]})
            results.append(r)
            log(f"    B2 {lab_name:<7} label: flagged benign cap {r.get('flag_bencap', float('nan')):.3f}, background "
                f"{r.get('flag_bg', float('nan')):.3f}, background of attack hosts {r.get('flag_bg_attackhost', float('nan')):.3f}, "
                f"attack (recall) {r.get('flag_attack', float('nan')):.3f}")
        (out / "diad_leak.json").write_text(json.dumps(dict(
            args=vars(args), held_clean=sorted(fname.get(f, str(f)) for f in held_clean),
            held_other=sorted(fname.get(f, str(f)) for f in held_other), results=results), indent=1))
    log(f"\ndiad_leak.json in {out.resolve()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
