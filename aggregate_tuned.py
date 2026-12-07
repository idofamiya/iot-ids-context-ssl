#!/usr/bin/env python
"""Tables and pre-registered tests for REPORT 6.27 (prereg_tuned.md) from results/tuned_{cpu,gpu}_s<seed>/tuned.json
and the SSL reference results/scarf2fix_cic_s<seed>/scarf.json. 95% Student-t CIs over seeds; paired differences
mean [CI] (seeds > 0 / n)."""
import glob, json, os
import numpy as np
from scipy import stats

os.chdir(os.path.expanduser("~/ciciot2023"))
SEEDS = [42, 1, 2, 3, 4]
CELLS = [(t, f) for t in ("category", "label") for f in (0.01, 0.1, 1.0)]


def ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h


R = {}  # (seed, task, frac, model) -> result
for kind in ("cpu", "gpu"):
    for s in SEEDS:
        p = f"results/tuned_{kind}_s{s}/tuned.json"
        if os.path.exists(p):
            for r in json.load(open(p))["results"]:
                R[(s, r["task"], r["fraction"], r["model"])] = r
for s in SEEDS:
    p = f"results/scarf2fix_cic_s{s}/scarf.json"
    if os.path.exists(p):
        for r in json.load(open(p))["results"]:
            if r["method"] in ("scarf_ft[sqrt]", "mlp_scratch[sqrt]"):
                R[(s, r["task"], r["fraction"], r["method"])] = r


def get(model, t, f, key="macro_f1"):
    return {s: R[(s, t, f, model)][key] for s in SEEDS if (s, t, f, model) in R and R[(s, t, f, model)].get(key) is not None}


def fmt(d):
    if not d:
        return "-"
    m, lo, hi = ci(list(d.values()))
    return f"{m:.3f}" if len(d) == 1 else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def diff(a, b):
    ks = [s for s in SEEDS if s in a and s in b]
    dv = {s: a[s] - b[s] for s in ks}
    if len(dv) < 2:
        return "-", dv
    m, lo, hi = ci(list(dv.values()))
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({sum(x > 0 for x in dv.values())}/{len(dv)})", dv


MODELS = ["scarf_ft[sqrt]", "mlp_scratch[sqrt]", "xgb-default[sqrt]", "xgb-default", "xgb-tuned", "lgbm-tuned",
          "cat-tuned", "ft[sqrt]", "tabpfn"]
print("seeds present:", sorted({k[0] for k in R if k[3] == "xgb-tuned"}), "(xgb-tuned);",
      sorted({k[0] for k in R if k[3] == "ft[sqrt]"}), "(ft)")
for key, name in (("macro_f1", "test macro-F1"), ("benign_recall", "benign recall")):
    print(f"\n--- {name} (95% CI over seeds)")
    print("| task | labels | " + " | ".join(MODELS) + " |")
    print("|---" * (len(MODELS) + 2) + "|")
    for t, f in CELLS:
        print(f"| {t} | {f:.0%} | " + " | ".join(fmt(get(m, t, f, key)) for m in MODELS) + " |")

print("\n--- oracle bound (best TEST macro-F1 over the tuning trials; not a fair score) and validation-selected result")
for m in ("xgb-tuned", "lgbm-tuned", "cat-tuned"):
    for t, f in CELLS:
        print(f"  {m:<10} {t:<8} {f:>5.0%}  selected {fmt(get(m, t, f))}  oracle {fmt(get(m, t, f, 'oracle_test_f1'))}  "
              f"trials {fmt(get(m, t, f, 'n_trials'))}  s {fmt(get(m, t, f, 'seconds'))}")

print("\n--- check: xgb-default[sqrt] here vs the XGBoost column of the paper table (category 0.608/0.640/0.680, "
      "label 0.515/0.561/0.584)")
for t, f in CELLS:
    print(f"  {t:<8} {f:>5.0%}  {fmt(get('xgb-default[sqrt]', t, f))}   rows fit/val/test "
          f"{sorted({(r['fit_rows'], r['val_rows'], r['test_rows']) for k, r in R.items() if k[1:] == (t, f, 'xgb-default[sqrt]')})}")


def verdict_cell(dv, cond):
    return cond(np.mean(list(dv.values()))) and sum(cond(x) for x in dv.values()) >= 4


print("\n--- pre-registered (paired by seed; a cell holds if the mean and >= 4/5 seeds satisfy it)")
rows = {"HT1": [], "HT2": [], "HT3": []}
for t, f in CELLS:
    s1, d1 = diff(get("xgb-tuned", t, f), get("xgb-default[sqrt]", t, f))
    s2, d2 = diff(get("xgb-tuned", t, f), get("scarf_ft[sqrt]", t, f))
    s3, d3 = diff(get("ft[sqrt]", t, f), get("xgb-tuned", t, f))
    h1 = len(d1) >= 4 and verdict_cell(d1, lambda x: x <= 0.02)
    h2 = len(d2) >= 4 and verdict_cell(d2, lambda x: x > 0)
    h3 = len(d3) >= 4 and verdict_cell(d3, lambda x: x < 0)
    rows["HT1"].append(h1); rows["HT2"].append(h2); rows["HT3"].append(h3)
    print(f"  {t:<8} {f:>5.0%}  tuned−default {s1} [{'ok' if h1 else 'X'}]   tuned−SCARF {s2} [{'ok' if h2 else 'X'}]   "
          f"FT−tuned {s3} [{'ok' if h3 else 'X'}]")
print(f"HT1 xgb-tuned − xgb-default[sqrt] <= +0.02 in all 6 cells: {sum(rows['HT1'])}/6 -> "
      f"{'HOLDS' if all(rows['HT1']) else 'FAILS'}")
print(f"HT2 xgb-tuned > scarf_ft[sqrt] in all 6 cells: {sum(rows['HT2'])}/6 -> {'HOLDS' if all(rows['HT2']) else 'FAILS'}")
print(f"HT3 ft[sqrt] < xgb-tuned in >= 4/6 cells: {sum(rows['HT3'])}/6 -> {'HOLDS' if sum(rows['HT3']) >= 4 else 'FAILS'}")
s4, d4 = diff(get("tabpfn", "category", 0.01), get("xgb-tuned", "category", 0.01))
h4 = len(d4) >= 4 and verdict_cell(d4, lambda x: x < 0)
print(f"HT4 tabpfn − xgb-tuned, category 1%: {s4} -> {'HOLDS' if h4 else 'FAILS'}")

print("\n--- secondary differences")
for t, f in CELLS:
    for a, b in (("lgbm-tuned", "xgb-tuned"), ("cat-tuned", "xgb-tuned"), ("ft[sqrt]", "scarf_ft[sqrt]"),
                 ("ft[sqrt]", "mlp_scratch[sqrt]"), ("tabpfn", "xgb-default[sqrt]")):
        s_, d_ = diff(get(a, t, f), get(b, t, f))
        if d_:
            print(f"  {t:<8} {f:>5.0%}  {a} − {b}: {s_}")
