#!/usr/bin/env python
"""Aggregate dstctx_ssl.py runs (REPORT 6.24) -> compare_dstctx.log.

Usage: python aggregate_dstctx.py [--pattern 'results/dstctx_s*'] [--include-partial]
"""
import argparse, glob, json, re
from collections import defaultdict

import numpy as np

ORDER = ["xgb:row", "xgb:row+dst", "xgb:row+all1", "xgb:row+all1+emb", "scratch", "ft"]


def load(pattern, partial):
    runs = {}
    for d in sorted(glob.glob(pattern)):
        m = re.search(r"_s(\d+)$", d)
        if not m:
            continue
        try:
            J = json.load(open(f"{d}/dstctx.json"))
        except FileNotFoundError:
            continue
        done = bool(re.search(r"s total\)", open(f"{d}/dstctx.log").read()))
        if not done and not partial:
            print(f"skip {d} (running)"); continue
        runs[int(m.group(1))] = J
    return runs


def ms(v):
    v = [x for x in v if x is not None]
    return "-" if not v else (f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="results/dstctx_s*")
    ap.add_argument("--include-partial", action="store_true")
    a = ap.parse_args()
    runs = load(a.pattern, a.include_partial)
    seeds = sorted(runs)
    R = defaultdict(dict)  # (task, frac, method) -> seed -> result
    for s, J in runs.items():
        for r in J["results"]:
            R[(r["task"], r["fraction"], r["method"])][s] = r
    tasks = sorted({k[0] for k in R}, key=lambda t: ["category", "label"].index(t))
    fracs = sorted({k[1] for k in R})
    meths = [m for m in ORDER if any(k[2] == m for k in R)]
    print(f"# §6.24 learned per-destination context, BoT-IoT; seeds {seeds}")
    if runs:
        J = next(iter(runs.values()))
        print(f"block-split labels: {J['block_split_labels']}; set size {J['args']['set_size']}, delta {J['args']['delta']} s; "
              f"sets full: " + ", ".join(f"{runs[s]['set_full_share']:.2f}" for s in seeds) + "\n")

    def get(t, f, m, key):
        return {s: r.get(key) for s, r in R[(t, f, m)].items()}

    for key, title in [("macro_f1", "macro-F1"), ("macro_f1_file", "macro-F1 over file-split labels only")]:
        print(f"## {title} (mean ± std over seeds)")
        print("| task | labels | " + " | ".join(meths) + " |")
        print("|---|---|" + "---|" * len(meths))
        for t in tasks:
            for f in fracs:
                print(f"| {t} | {f:g} | " + " | ".join(ms(get(t, f, m, key).values()) for m in meths) + " |")
        print()

    def paired(t, f, m1, m2, key="macro_f1"):
        x, y = get(t, f, m1, key), get(t, f, m2, key)
        c = [s for s in x if s in y and x[s] is not None and y[s] is not None]
        if not c:
            return None, 0, 0
        d = np.array([x[s] - y[s] for s in c])
        return d.mean(), int((d > 0).sum()), len(c)

    pairs = [("ft", "xgb:row+dst"), ("scratch", "xgb:row+dst"), ("ft", "xgb:row+all1"), ("ft", "scratch"),
             ("xgb:row+all1+emb", "xgb:row+all1"), ("xgb:row+dst", "xgb:row"), ("xgb:row+all1", "xgb:row")]
    for key in ("macro_f1", "macro_f1_file"):
        print(f"## paired Δ {key} [seeds > 0 / n]")
        print("| task | labels | " + " | ".join(f"{p} − {q}" for p, q in pairs) + " |")
        print("|---|---|" + "---|" * len(pairs))
        for t in tasks:
            for f in fracs:
                cells = []
                for p, q in pairs:
                    d, w, n = paired(t, f, p, q, key)
                    cells.append("-" if d is None else f"{d:+.3f} [{w}/{n}]")
                print(f"| {t} | {f:g} | " + " | ".join(cells) + " |")
        print()

    print("## criteria (pre-registered, prereg_6.24.md)")
    c1 = []
    for m in ("ft", "scratch"):
        x, y = get("category", 1.0, m, "macro_f1"), get("category", 1.0, "xgb:row+dst", "macro_f1")
        c = [s for s in x if s in y]
        w = sum(x[s] >= y[s] for s in c)
        c1.append(w >= 4)
        print(f"- C1 {m} ≥ xgb:row+dst, category 100%: {w}/{len(c)} seeds")
    print(f"  C1: {'MET' if any(c1) else 'NOT met'}")
    c2 = False
    for t in tasks:
        for f in fracs:
            x, y = get(t, f, "xgb:row+all1+emb", "macro_f1"), get(t, f, "xgb:row+all1", "macro_f1")
            c = [s for s in x if s in y]
            w = sum(x[s] - y[s] >= 0.01 for s in c)
            if c:
                print(f"- C2 {t} {f:g}: emb − all1 ≥ +0.01 on {w}/{len(c)} seeds")
            c2 |= w >= 4
    print(f"  C2: {'MET' if c2 else 'NOT met'}")
    c3 = bool(tasks)
    for t in tasks:
        d, w, n = paired(t, min(fracs), "ft", "scratch")
        print(f"- C3 {t} {min(fracs):g}: ft − scratch {d:+.3f} [{w}/{n}]" if d is not None else f"- C3 {t}: -")
        c3 &= w >= 4
    print(f"  C3: {'MET' if c3 else 'NOT met'}\n")

    print("## category task: DoS→DDoS / DDoS→DoS / benign recall (mean over seeds)")
    print("| labels | " + " | ".join(meths) + " |")
    print("|---|" + "---|" * len(meths))
    for f in fracs:
        row = []
        for m in meths:
            a_, b_, c_ = (np.mean([v for v in get("category", f, m, k).values() if v is not None] or [np.nan])
                          for k in ("DoS->DDoS", "DDoS->DoS", "benign_recall"))
            row.append(f"{a_:.3f} / {b_:.3f} / {c_:.3f}")
        print(f"| {f:g} | " + " | ".join(row) + " |")
    print()

    for t in tasks:
        print(f"## per-class F1, {t}, 100% labels (mean over seeds)")
        names = sorted({n for m in meths for r in R[(t, 1.0, m)].values() for n in r["per_class_f1"]})
        print("| class | " + " | ".join(meths) + " |")
        print("|---|" + "---|" * len(meths))
        for nm in names:
            print(f"| {nm} | " + " | ".join(
                f"{np.mean([r['per_class_f1'][nm] for r in R[(t, 1.0, m)].values()]):.3f}" for m in meths) + " |")
        print()

    print("## timing")
    for s in seeds:
        log = open(f"{a.pattern.rsplit('*', 1)[0]}{s}/dstctx.log").read()
        tot = re.search(r"\((\d+)s total\)", log)
        print(f"seed {s}: pretrain {runs[s]['pretrain_seconds']:.0f}s; total " + (f"{int(tot.group(1)) / 3600:.2f} h" if tot else "running"))


if __name__ == "__main__":
    main()
