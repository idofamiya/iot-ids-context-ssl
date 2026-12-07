#!/usr/bin/env python
"""Tables and pre-registered tests for review step 3 (prereg_anomale.md) from results/anomale_<d>_s<seed>/anomale.json.
95% Student-t CIs over seeds; paired differences: mean [CI] (seeds > 0 / n)."""
import glob, json, os
import numpy as np
from scipy import stats

os.chdir(os.path.expanduser("~/ciciot2023"))
SEEDS = [42, 1, 2, 3, 4]
DETS = ["iforest", "hbos", "pca", "cblof"]
INPUTS = ["raw", "anomale", "untrained", "ctx", "raw+ctx"]


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan, len(v)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h, len(v)


def f(v, d=3):
    m, lo, hi, n = ci(v)
    return "-" if n == 0 else (f"{m:.{d}f}" if n == 1 else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]")


def fd(a, b, d=3):
    ks = [s for s in SEEDS if s in a and s in b and np.isfinite(a[s]) and np.isfinite(b[s])]
    dv = [a[s] - b[s] for s in ks]
    m, lo, hi, n = ci(dv)
    return (f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}] ({sum(x > 0 for x in dv)}/{n})" if n > 1 else "-"), dv


R = {}
for p in sorted(glob.glob("results/anomale_*_s*/anomale.json")):
    if "smoke" in p or "timing" in p:
        continue
    j = json.load(open(p))
    d, s = j["info"]["dataset"], j["info"]["args"]["seed"]
    R.setdefault(d, {})[s] = j

for d, runs in R.items():
    print(f"\n######## {d}: seeds {sorted(runs)}")
    for s, j in sorted(runs.items()):
        i = j["info"]
        print(f"  seed {s}: " + "  ".join(f"{p}: train {i[p+'/sizes']['train']:,} test {i[p+'/sizes']['test']:,} "
                                          f"(attack {i[p+'/sizes']['test_attack_share']:.3f}), nodes {i[p+'/graph']['train_nodes']}/"
                                          f"{i[p+'/graph']['test_nodes']}, DGI loss {i[p+'/dgi']['best_loss']:.4f} @ {i[p+'/dgi']['best_epoch']}, "
                                          f"{i.get(p+'/seconds', 0)/60:.0f} min"
                                          for p in ["ours", "pub"] if p + "/sizes" in i))

    def get(proto, inp, fit, det, key):
        out = {}
        for s, j in runs.items():
            for r in j["results"]:
                if (r["protocol"], r["input"], r["fit"], r["detector"]) == (proto, inp, fit, det) and key in r:
                    out[s] = r[key]
        return out

    def detmean(proto, inp, fit, key):
        out = {}
        for s in runs:
            v = [get(proto, inp, fit, det, key).get(s) for det in DETS]
            v = [x for x in v if x is not None]
            if len(v) == len(DETS):
                out[s] = float(np.mean(v))
        return out

    for proto, keys in [("pub", ["macro_f1", "auroc"]), ("ours", ["auroc", "benignR@attR0.99", "attackR@benR0.99",
                                                                  "macro_f1@benign99"])]:
        for fit in ["benign", "all"]:
            print(f"\n## {d} / {proto} / detector fitted on {fit} training edges")
            for key in keys:
                if fit == "all" and key.endswith("@benign99"):
                    continue
                print(f"  {key}")
                print("    | input | " + " | ".join(DETS) + " | mean of 4 |")
                for inp in INPUTS:
                    print(f"    | {inp} | " + " | ".join(f(list(get(proto, inp, fit, det, key).values())) for det in DETS)
                          + f" | {f(list(detmean(proto, inp, fit, key).values()))} |")
        errs = [(s, r["input"], r["fit"], r["detector"]) for s, j in runs.items() for r in j["results"]
                if r["protocol"] == proto and "error" in r]
        if errs:
            print(f"  errors ({proto}): {errs}")
        if proto == "pub":
            ps = [(r["input"], r["fit"], r["detector"], r.get("param"), r.get("contamination")) for j in runs.values()
                  for r in j["results"] if r["protocol"] == "pub" and r["input"] in ("raw", "anomale") and r["fit"] == "benign"]
            print("  test-selected settings (input, fit, detector, param, contamination), all seeds:", ps[:16], "...")
    print(f"\n## {d} / ours / supervised XGBoost (sqrt weighting)")
    for inp in ["raw", "raw+ctx"]:
        print(f"  {inp:<8} " + "  ".join(f"{k} {f(list(get('ours', inp, 'supervised', 'xgboost', k).values()))}"
                                        for k in ["auroc", "benignR@attR0.99", "attackR@benR0.99", "macro_f1"]))

    print(f"\n## {d}: pre-registered tests (benign-fitted detectors, mean over the 4 detectors, paired by seed)")
    a, b = detmean("pub", "anomale", "benign", "macro_f1"), detmean("pub", "raw", "benign", "macro_f1")
    t, dv = fd(a, b); print(f"  H1 pub, anomale - raw, best-on-test macro-F1: {t}  -> {'holds' if np.mean(dv) > 0 and sum(x > 0 for x in dv) >= 4 else 'fails'}")
    for det in DETS:
        print(f"       {det:<8} {fd(get('pub', 'anomale', 'benign', det, 'macro_f1'), get('pub', 'raw', 'benign', det, 'macro_f1'))[0]}")
    gp = {s: x - detmean("pub", "raw", "benign", "auroc")[s] for s, x in detmean("pub", "anomale", "benign", "auroc").items()}
    go = {s: x - detmean("ours", "raw", "benign", "auroc")[s] for s, x in detmean("ours", "anomale", "benign", "auroc").items()}
    print(f"  anomale - raw AUROC: pub {f(list(gp.values()))}, ours {f(list(go.values()))}")
    t, dv = fd(go, gp); print(f"  H2 (ours gain) - (pub gain): {t}  -> {'holds' if np.mean(dv) < 0 and sum(x < 0 for x in dv) >= 4 else 'fails'}")
    c, an = detmean("ours", "ctx", "benign", "auroc"), detmean("ours", "anomale", "benign", "auroc")
    t, dv = fd(c, an); print(f"  H3 ours, ctx - anomale AUROC: {t}  -> {'holds' if np.mean(dv) >= -0.01 and sum(x >= -0.01 for x in dv) >= 4 else 'fails'}")
    for det in DETS:
        print(f"       {det:<8} {fd(get('ours', 'ctx', 'benign', det, 'auroc'), get('ours', 'anomale', 'benign', det, 'auroc'))[0]}")
    u = detmean("ours", "untrained", "benign", "auroc")
    t, dv = fd(an, u); print(f"  H4 ours, anomale - untrained AUROC: {t}  -> {'holds' if abs(np.mean(dv)) < 0.01 and sum(abs(x) < 0.01 for x in dv) >= 4 else 'fails'}")
    x = get("ours", "raw", "supervised", "xgboost", "auroc")
    best = {}
    for s in runs:
        cand = [get("ours", inp, fit, det, "auroc").get(s) for inp in INPUTS for fit in ["benign", "all"] for det in DETS]
        cand = [v for v in cand if v is not None]
        if cand:
            best[s] = max(cand)
    t, dv = fd(x, best); print(f"  H5 ours, XGBoost(raw) - best self-supervised cell (per seed max over inputs, fits, detectors) AUROC: {t}"
                               f"  -> {'holds' if np.mean(dv) > 0.05 and sum(v > 0.05 for v in dv) >= 4 else 'fails'}")
