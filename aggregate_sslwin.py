#!/usr/bin/env python
"""Tables for REPORT 6.20 from results/sslwin_main_s*/ and results/sslwin_loo_s*/ (ssl_window.json).
Usage: python aggregate_sslwin.py [--main results/sslwin_main] [--loo results/sslwin_loo] [--include-partial] > compare_sslwin.log
ssl_window.py rewrites its JSON after every window size, so a seed still running looks like a finished one
with fewer W. Such seeds are skipped (reported on stderr) unless --include-partial is given.
Directories that are not <prefix>_s<int> (e.g. sslwin_main_s1_partial_20261127) are ignored."""
import argparse, glob, json, re, sys
from collections import defaultdict

import numpy as np

CW_ORDER = ["none", "sqrt", "bal"]


def cw_key(c):
    return CW_ORDER.index(c) if c in CW_ORDER else len(CW_ORDER)


def load(prefix, include_partial=False):
    runs = {}
    for f in sorted(glob.glob(f"{prefix}_s*/ssl_window.json")):
        mt = re.search(r"_s(\d+)[/\\]ssl_window\.json$", f)
        if not mt:
            print(f"skip {f} (not a seed directory)", file=sys.stderr)
            continue
        seed = int(mt.group(1))
        js = json.load(open(f))
        want = {int(w) for w in str(js["args"]["windows"]).split(",")}
        have = {r["W"] for r in js["results"]}
        if have != want:
            msg = f"seed {seed} in {prefix}: W {sorted(have)} of {sorted(want)} (run incomplete)"
            if not include_partial:
                print(f"skip {msg}", file=sys.stderr)
                continue
            print(f"partial {msg}", file=sys.stderr)
        runs[seed] = js
    return runs


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def m(v):
    v = [x for x in v if x is not None]
    return f"{np.mean(v):.3f}" if v else "-"


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return "-"
    d = np.array([a[s] - b[s] for s in seeds])
    return f"{d.mean():+.3f} [{int((d > 0).sum())}/{len(d)}]"


def main_tables(runs):
    print(f"# Main mode (file split), seeds {sorted(runs)}\n")
    R = defaultdict(dict)  # (W, task, frac, model, cw) -> seed -> result
    for s, js in runs.items():
        for r in js["results"]:
            R[(r["W"], r["task"], r["fraction"], r["model"], r["class_weight"])][s] = r
    Ws = sorted({k[0] for k in R}); tasks = ["binary", "category", "label"]
    fracs = sorted({k[2] for k in R}); models = ["xgb", "linear", "ft", "scratch"]
    cws = sorted({k[4] for k in R}, key=cw_key)
    for W in Ws:
        for cw in cws:
            print(f"## W={W}, weighting {cw}: macro-F1 mean ± std")
            print("| task | labels | " + " | ".join(models) + " |")
            print("|---|---|" + "---|" * len(models))
            for t in tasks:
                for f in fracs:
                    cells = [ms([r["macro_f1"] for r in R[(W, t, f, mo, cw)].values()]) for mo in models]
                    print(f"| {t} | {f:.0%} | " + " | ".join(cells) + " |")
            print()
            print(f"## W={W}, weighting {cw}: paired Δ macro-F1 [seeds > 0]")
            print("| task | labels | ft − xgb | ft − scratch | linear − xgb | scratch − xgb |")
            print("|---|---|---|---|---|---|")
            for t in tasks:
                for f in fracs:
                    g = lambda mo: {s: r["macro_f1"] for s, r in R[(W, t, f, mo, cw)].items()}
                    print(f"| {t} | {f:.0%} | {paired(g('ft'), g('xgb'))} | {paired(g('ft'), g('scratch'))} | "
                          f"{paired(g('linear'), g('xgb'))} | {paired(g('scratch'), g('xgb'))} |")
            print()
            print(f"## W={W}, weighting {cw}: category DoS->DDoS / DDoS->DoS, binary benign recall (means)")
            print("| labels | model | DoS->DDoS | DDoS->DoS | binary benign R | binary attack R |")
            print("|---|---|---|---|---|---|")
            for f in fracs:
                for mo in models:
                    c = R[(W, "category", f, mo, cw)].values(); b = R[(W, "binary", f, mo, cw)].values()
                    print(f"| {f:.0%} | {mo} | {m([r.get('DoS->DDoS') for r in c])} | {m([r.get('DDoS->DoS') for r in c])} | "
                          f"{m([r['benign_recall'] for r in b])} | {m([r['attack_recall'] for r in b])} |")
            print()
    # pretraining
    for s, js in sorted(runs.items()):
        for k, v in js.get("pretrain", {}).items():
            if v["loss"]:
                print(f"pretrain seed {s} {k}: final loss {v['loss'][-1][0]:.4f} (mask {v['loss'][-1][1]:.4f}, "
                      f"contrast {v['loss'][-1][2]:.4f}) {v['seconds']:.0f}s")
    print()


def loo_tables(runs):
    print(f"# Benign leave-one-capture-out (binary), seeds {sorted(runs)}\n")
    R = defaultdict(lambda: defaultdict(dict))  # (W, frac, model, cw) -> seed -> fold -> result
    for s, js in runs.items():
        for r in js["results"]:
            R[(r["W"], r["fraction"], r["model"], r["class_weight"])][s][r["fold"]] = r
    keys = sorted(R)
    order = ["xgb", "vote", "scratch", "linear-fold", "ft-fold", "linear-trans", "ft-trans"]
    Ws = sorted({k[0] for k in keys}); fracs = sorted({k[1] for k in keys})
    cws = sorted({k[3] for k in keys}, key=cw_key)
    models = [mo for mo in order if any(k[2] == mo for k in keys)]
    folds = sorted({f for v in R.values() for d in v.values() for f in d})
    hard = [f for f in folds if f.startswith("BenignTraffic.")]

    def per_seed(key, metric, agg="mean", fold=None):
        out = {}
        for s, d in R[key].items():
            v = [d[f][metric] for f in (fold or d) if f in d]  # a fold can be missing if a run was cut short
            if v:
                out[s] = float(np.mean(v) if agg == "mean" else np.min(v))
        return out

    for W in Ws:
        for f in fracs:
            for cw in cws:
                print(f"## W={W}, labels {f:.0%}, weighting {cw}: mean over folds | worst fold | BenignTraffic (mean over seeds)")
                print("| model | macro-F1 | benign R | benign R worst | benign R hard | attack R | AUROC | benR@attR.99 | benR@.99 hard |")
                print("|---|---|---|---|---|---|---|---|---|")
                for mo in models:
                    k = (W, f, mo, cw)
                    if k not in R:
                        continue
                    c = lambda met, agg="mean", fold=None: m(list(per_seed(k, met, agg, fold).values()))
                    print(f"| {mo} | {c('macro_f1')} | {c('benign_recall')} | {c('benign_recall', 'min')} | "
                          f"{c('benign_recall', fold=hard)} | {c('attack_recall')} | {c('auroc')} | "
                          f"{c('benignR@attR0.99')} | {c('benignR@attR0.99', fold=hard)} |")
                print()
                print(f"## W={W}, labels {f:.0%}, {cw}: paired Δ (fold mean) [seeds > 0]")
                for mo in models:
                    if mo in ("vote",):
                        continue
                    k = (W, f, mo, cw)
                    parts = []
                    for ref in ("vote", "xgb", "scratch"):
                        if ref == mo or (W, f, ref, cw) not in R:
                            continue
                        r_ = (W, f, ref, cw)
                        parts.append(f"{mo}−{ref}: F1 {paired(per_seed(k, 'macro_f1'), per_seed(r_, 'macro_f1'))} "
                                     f"benR {paired(per_seed(k, 'benign_recall'), per_seed(r_, 'benign_recall'))} "
                                     f"benR.99 {paired(per_seed(k, 'benignR@attR0.99'), per_seed(r_, 'benignR@attR0.99'))}")
                    print("  " + "; ".join(parts))
                print()
        print(f"## W={W}: benign recall per held-out capture (mean over seeds)")
        print("| labels | weighting | model | " + " | ".join(x.replace(".pcap.csv", "") for x in folds) + " |")
        print("|---|---|---|" + "---|" * len(folds))
        for f in fracs:
            for cw in cws:
                for mo in models:
                    k = (W, f, mo, cw)
                    if k in R:
                        print(f"| {f:.0%} | {cw} | {mo} | " + " | ".join(
                            m(list(per_seed(k, 'benign_recall', fold=[fo]).values())) for fo in folds) + " |")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/sslwin_main")
    ap.add_argument("--loo", default="results/sslwin_loo")
    ap.add_argument("--include-partial", action="store_true", help="also use seeds whose run is not finished")
    a = ap.parse_args()
    mr, lr = load(a.main, a.include_partial), load(a.loo, a.include_partial)
    if not (mr or lr):
        sys.exit(f"no finished runs under {a.main}_s* or {a.loo}_s*")
    if mr:
        main_tables(mr)
    if lr:
        loo_tables(lr)


if __name__ == "__main__":
    main()
