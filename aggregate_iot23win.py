"""REPORT 6.21: IoT-23 benign leave-one-capture-out with causal per-host context and voting
(results/iot23win_s<seed>/iot23_window.json, from iot23_window.py).

Per (model, weighting): mean over seeds of the fold mean, the worst fold, the mean over the HARD captures
(the 3 with ~0 benign recall in 6.7), attack recall, AUROC, benign recall at attack recall 0.99, and benign
recall split by whether the flow's src window also holds attack flows. Then benign recall per held-out
capture, the pre-registered success criterion and paired differences.

Seeds whose JSON does not hold every fold x model x weighting are skipped (unfinished run) unless
--include-partial. Usage: python aggregate_iot23win.py > compare_iot23win.log
                          python aggregate_iot23win.py --pattern 'results/iot23win_smoke' --include-partial
"""
import argparse, glob, json, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pattern", default="results/iot23win_s*", help="result directories (glob)")
ap.add_argument("--include-partial", action="store_true")
ap.add_argument("--precheck", default="results/iot23_precheck.json")
args = ap.parse_args()
os.chdir(os.path.expanduser("~/ciciot2023"))

MODELS = ["xgb-row", "rf-row", "xgb-vote", "rf-vote", "ctx-src10", "ctx-all10", "ctx-all60", "ens"]
CWS = ["none", "sqrt", "bal"]
HARD = ["CTU-IoT-Malware-Capture-43-1", "CTU-IoT-Malware-Capture-33-1", "CTU-IoT-Malware-Capture-35-1"]
PAIRS = [("xgb-vote", "xgb-row"), ("rf-row", "xgb-row"), ("ctx-src10", "xgb-row"), ("ctx-all10", "xgb-row"),
         ("ctx-all60", "xgb-row"), ("ctx-all60", "ctx-src10"), ("ens", "ctx-all60")]

rows, seeds, folds_all = [], [], {}
for d in sorted(glob.glob(args.pattern)):
    f = os.path.join(d, "iot23_window.json")
    m = re.search(r"_s(\d+)$", d.rstrip("/"))
    if not os.path.exists(f):
        continue
    if not m and not args.include_partial:
        print(f"skip {f} (not a seed directory)", file=sys.stderr); continue
    js = json.load(open(f))
    s = int(m.group(1)) if m else d
    res = js["results"]
    want = len(js["folds"]) * len(js["args"]["weights"].split(","))
    got = {(r["fold"], r["class_weight"]) for r in res}
    if len(got) < want and not args.include_partial:
        print(f"skip seed {s}: {len(got)}/{want} fold x weighting cells done (use --include-partial)", file=sys.stderr)
        continue
    for r in res:
        r["seed"] = s
    rows += res; seeds.append(s); folds_all.update(js["folds"])
if not rows:
    sys.exit(f"no finished runs matching {args.pattern}")
models = [m for m in MODELS if any(r["model"] == m for r in rows)] + \
         sorted({r["model"] for r in rows} - set(MODELS))
cws = [c for c in CWS if any(r["class_weight"] == c for r in rows)]
folds = sorted(folds_all, key=lambda f: -folds_all[f])  # by sampled benign flows
hard = [f for f in HARD if f in folds]
pre = json.load(open(args.precheck)) if os.path.exists(args.precheck) else {}
pre_by_name = {v["name"]: v for v in pre.values()}
print(f"# IoT-23 benign leave-one-capture-out (6.21), seeds {seeds}, {len(folds)} folds; hard = "
      + ", ".join(h.replace("CTU-IoT-Malware-Capture-", "") for h in hard))

IDX = {}
for r in rows:
    IDX.setdefault((r["model"], r["class_weight"], r["seed"]), {})[r["fold"]] = r


def per_seed(m, cw, key, agg=np.mean, fold=None):
    """array over seeds of agg(key over the chosen folds); missing values skipped."""
    out = []
    for s in seeds:
        d = IDX.get((m, cw, s), {})
        v = [d[f][key] for f in (d if fold is None else fold) if f in d and d[f].get(key) is not None]
        if v:
            out.append(agg(v))
    return np.array(out)


def c(m, cw, key, agg=np.mean, fold=None, std=False):
    a = per_seed(m, cw, key, agg, fold)
    if not len(a):
        return "-"
    return f"{a.mean():.3f}" + (f" ± {a.std(ddof=1):.3f}" if std and len(a) > 1 else "")


for cw in cws:
    print(f"\n## weighting {cw}: mean over folds | worst fold | hard captures (mean over seeds)")
    print("| model | macro-F1 | benign R | benign R worst | benign R hard | attack R | AUROC | benR@attR.99 | "
          "benR@.99 hard | benign R mixed / pure src |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        if not per_seed(m, cw, "macro_f1").size:
            continue
        print(f"| {m} | {c(m, cw, 'macro_f1')} | {c(m, cw, 'benign_recall', std=True)} | "
              f"{c(m, cw, 'benign_recall', np.min)} | {c(m, cw, 'benign_recall', fold=hard)} | "
              f"{c(m, cw, 'attack_recall')} | {c(m, cw, 'auroc')} | {c(m, cw, 'benignR@attR0.99')} | "
              f"{c(m, cw, 'benignR@attR0.99', fold=hard)} | "
              f"{c(m, cw, 'benign_recall_mixedsrc')} / {c(m, cw, 'benign_recall_puresrc')} |")

short = lambda f: f.replace("CTU-IoT-Malware-Capture-", "").replace("CTU-Honeypot-Capture-", "hp")
for cw in [w for w in ["sqrt", "bal"] if w in cws]:
    print(f"\n## benign recall per held-out capture, weighting {cw} (mean over seeds); "
          "header: capture (sampled benign flows, S0 share of its benign flows)")
    print("| model | " + " | ".join(
        f"{short(f)} ({folds_all[f]:,}" + (f", S0 {pre_by_name[f]['s0_benign']:.2f})" if f in pre_by_name else ")")
        for f in folds) + " |")
    print("|---|" + "---|" * len(folds))
    for m in models:
        print(f"| {m} | " + " | ".join(c(m, cw, "benign_recall", fold=[f]) for f in folds) + " |")

print("\n## success criterion (set before the run): benign recall >= 0.5 with attack recall >= 0.95, "
      "on >= 2 of the hard captures (seed means)")
print("| model | " + " | ".join(cws) + " |")
print("|---|" + "---|" * len(cws))
for m in models:
    cells = []
    for cw in cws:
        att = per_seed(m, cw, "attack_recall")
        ok = [h for h in hard if per_seed(m, cw, "benign_recall", fold=[h]).size
              and per_seed(m, cw, "benign_recall", fold=[h]).mean() >= 0.5]
        n_ok = len(ok) if att.size and att.mean() >= 0.95 else 0
        cells.append(f"{n_ok}/{len(hard)}" + (" ✓" if n_ok >= 2 else "")
                     + ("" if not att.size or att.mean() >= 0.95 else f" (attR {att.mean():.2f})"))
    print(f"| {m} | " + " | ".join(cells) + " |")


def paired(a, b, cw, key, fold=None):
    x, y = per_seed(a, cw, key, fold=fold), per_seed(b, cw, key, fold=fold)
    if not len(x) or len(x) != len(y):
        return "-"
    d = x - y
    return f"{d.mean():+.3f} [{int((d > 0).sum())}/{len(d)}]"


print("\n## paired differences (fold mean unless 'hard'), Δ [seeds > 0]")
for cw in cws:
    print(f"\n### {cw}")
    print("| a − b | macro-F1 | benign R | benign R hard | attack R | AUROC | benR@.99 hard |")
    print("|---|---|---|---|---|---|---|")
    for a, b in PAIRS:
        if a in models and b in models:
            print(f"| {a} − {b} | {paired(a, b, cw, 'macro_f1')} | {paired(a, b, cw, 'benign_recall')} | "
                  f"{paired(a, b, cw, 'benign_recall', hard)} | {paired(a, b, cw, 'attack_recall')} | "
                  f"{paired(a, b, cw, 'auroc')} | {paired(a, b, cw, 'benignR@attR0.99', hard)} |")

r0 = next(iter(IDX.values()))
f0 = next(iter(r0.values()))
print(f"\nexample fold sizes: train {f0['train']:,} / test {f0['test']:,} flows ({f0['test_benign']:,} benign); "
      f"time per fold x weighting (s, seed mean): " + ", ".join(
          f"{m} {np.mean([r['seconds'] for r in rows if r['model'] == m]):.0f}" for m in models))
