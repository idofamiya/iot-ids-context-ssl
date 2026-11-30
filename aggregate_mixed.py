#!/usr/bin/env python
"""Tables for REPORT 6.17 / 6.18 from results/<prefix>_s*/mixed.json -> print (tee to a log).
Usage: python aggregate_mixed.py [prefix=mixed_bot] [reference prefix, e.g. mixed_bot for trail_bot]"""
import glob, json, sys
from collections import defaultdict
import numpy as np


def load(prefix):
    runs = {p.split("_s")[-1].split("/")[0]: json.load(open(p))
            for p in sorted(glob.glob(f"results/{prefix}_s*/mixed.json"))}
    R = defaultdict(dict)  # (task, cw, fs) -> seed -> result
    for s, j in runs.items():
        for r in j["results"]:
            R[(r["task"], r["class_weight"], r["features"])][s] = r
    return runs, R


prefix = sys.argv[1] if len(sys.argv) > 1 else "mixed_bot"
ref = sys.argv[2] if len(sys.argv) > 2 else None
runs, R = load(prefix)
print(f"{prefix}: seeds {sorted(runs)}")
sets = list(dict.fromkeys(r["features"] for j in runs.values() for r in j["results"]))
ms = lambda v: f"{np.mean(v):.3f}±{np.std(v):.3f}" if v else "-"
mn = lambda v: f"{np.mean(v):.3f}" if v else "-"

print("\n## Mixing: share of test flows whose group holds > 1 label (mean over seeds)")
for k in next(iter(runs.values()))["mixing"]:
    v = [j["mixing"][k] for j in runs.values()]
    print(f"  {k:<8} all {np.mean([x['test'] for x in v]):.3f}  benign {np.mean([x['test_benign'] for x in v]):.3f}"
          f"  attack {np.mean([x['test_attack'] for x in v]):.3f}")

for cw in ["none", "sqrt"]:
    print(f"\n## class weighting {cw}: macro-F1 mean±std [benign recall]")
    print("| features | binary | category | label | DoS→DDoS | DDoS→DoS |")
    print("|---|---|---|---|---|---|")
    for fs in sets:
        cells = []
        for t in ["binary", "category", "label"]:
            d = R.get((t, cw, fs), {})
            f1 = [r["macro_f1"] for r in d.values()]
            br = [r["benign_recall"] for r in d.values() if r["benign_recall"] is not None]
            cells.append(f"{ms(f1)} [{mn(br)}]")
        d = R.get(("category", cw, fs), {})
        dd = [r["DoS->DDoS"] for r in d.values() if r.get("DoS->DDoS") is not None]
        dd2 = [r["DDoS->DoS"] for r in d.values() if r.get("DDoS->DoS") is not None]
        print(f"| {fs} | " + " | ".join(cells) + f" | {mn(dd)} | {mn(dd2)} |")
    print("\nPaired Δ macro-F1 vs row [seeds > 0]")
    for fs in sets[1:]:
        parts = []
        for t in ["binary", "category", "label"]:
            a, b = R.get((t, cw, fs), {}), R.get((t, cw, "row"), {})
            dlt = [a[s]["macro_f1"] - b[s]["macro_f1"] for s in a if s in b]
            if dlt:
                parts.append(f"{t} {np.mean(dlt):+.3f} [{sum(x > 0 for x in dlt)}]")
        print(f"  {fs:<7} " + "  ".join(parts))

print("\n## category, sqrt: per-class F1 (mean over seeds)")
d0 = R.get(("category", "sqrt", "row"), {})
if d0:
    cls = list(next(iter(d0.values()))["per_class_f1"])
    print("| features | " + " | ".join(cls) + " |")
    print("|---|" + "---|" * len(cls))
    for fs in sets:
        d = R.get(("category", "sqrt", fs), {})
        print(f"| {fs} | " + " | ".join(mn([r["per_class_f1"].get(c) for r in d.values() if c in r["per_class_f1"]]) for c in cls) + " |")
if ref:
    _, Rr = load(ref)
    print(f"\n## {prefix} − {ref}: paired Δ macro-F1 per feature set [seeds > 0]; DoS→DDoS {prefix} / {ref}")
    for cw in ["none", "sqrt"]:
        print(f"class weighting {cw}")
        for fs in sets[1:]:
            parts = []
            for t in ["binary", "category", "label"]:
                a, b = R.get((t, cw, fs), {}), Rr.get((t, cw, fs), {})
                dlt = [a[s]["macro_f1"] - b[s]["macro_f1"] for s in a if s in b]
                if dlt:
                    parts.append(f"{t} {np.mean(dlt):+.3f} [{sum(x > 0 for x in dlt)}]")
            a, b = R.get(("category", cw, fs), {}), Rr.get(("category", cw, fs), {})
            dd = lambda d: mn([r["DoS->DDoS"] for r in d.values() if r.get("DoS->DDoS") is not None])
            print(f"  {fs:<7} " + "  ".join(parts) + f"  DoS→DDoS {dd(a)} / {dd(b)}")
for fs in sets:
    d = R.get(("category", "sqrt", fs), {})
    for s, r in d.items():
        if "top_features" in r:
            print(f"top features {fs} (seed {s}): " + ", ".join(f"{a} {b:.3f}" for a, b in r["top_features"]))
            break
