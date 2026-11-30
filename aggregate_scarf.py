"""Aggregate scarf.py runs over seeds: mean ± std per task x label fraction x method, plus paired deltas.

Usage: python aggregate_scarf.py results/scarf_cic_s{42,1,2,3,4} [--metric macro_f1]
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--metrics", default="macro_f1,benign_recall")
ap.add_argument("--methods", default=None, help="columns to show, e.g. xgb,xgb[none],xgb[sqrt] (default: all)")
ap.add_argument("--out", default=None)
a = ap.parse_args()

runs = [json.load(open(f"{r}/scarf.json")) for r in a.runs]
seeds = [r["args"]["seed"] for r in runs]
methods = a.methods.split(",") if a.methods else list(dict.fromkeys(x["method"] for x in runs[0]["results"]))
cells = list(dict.fromkeys((x["task"], x["fraction"]) for x in runs[0]["results"]))
print(f"{len(runs)} runs, seeds {seeds}; pretrain loss (last epoch) "
      + " ".join(f"{r['pretrain_loss'][-1]:.4f}" for r in runs if r["pretrain_loss"]))


def val(run, task, frac, m, metric):
    for x in run["results"]:
        if x["task"] == task and x["fraction"] == frac and x["method"] == m:
            return x[metric]
    return np.nan


summary = {}
for metric in a.metrics.split(","):
    print(f"\n## {metric}: mean ± std over seeds")
    print("| Task | Labels | " + " | ".join(methods) + " |")
    print("|---|---:|" + "---|" * len(methods))
    for task, frac in cells:
        vals = {m: np.array([val(r, task, frac, m, metric) for r in runs], dtype=float) for m in methods}
        summary[f"{metric}/{task}/{frac}"] = {m: dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
                                                    per_seed=v.tolist()) for m, v in vals.items()}
        best = max(methods, key=lambda m: np.nanmean(vals[m]))
        cell = lambda m: (f"**{np.nanmean(vals[m]):.3f}**" if m == best else f"{np.nanmean(vals[m]):.3f}") + \
            (f" ± {np.nanstd(vals[m], ddof=1):.3f}" if len(runs) > 1 else "")
        print(f"| {task} | {frac:.0%} | " + " | ".join(cell(m) for m in methods) + " |")
    if metric == "macro_f1":
        print("\n## paired Δ macro-F1 (mean over seeds; [wins/seeds])")
        pairs = [("scarf_linear", "raw_linear"), ("scarf_ft", "mlp_scratch"), ("scarf_linear", "xgb"), ("scarf_ft", "xgb")]
        pairs = [p for p in pairs if p[0] in methods and p[1] in methods]
        print("| Task | Labels | " + " | ".join(f"{p} − {q}" for p, q in pairs) + " |")
        print("|---|---:|" + "---|" * len(pairs))
        for task, frac in cells:
            row = []
            for p, q in pairs:
                d = np.array([val(r, task, frac, p, metric) - val(r, task, frac, q, metric) for r in runs])
                row.append(f"{d.mean():+.3f} [{int((d > 0).sum())}/{len(d)}]")
            print(f"| {task} | {frac:.0%} | " + " | ".join(row) + " |")
sel = [x for r in runs for x in r["results"] if "selected" in x]
if sel:
    print("\n## class weight chosen on validation (count of sqrt over seeds x fractions)")
    for m in dict.fromkeys(x["method"] for x in sel):
        for task in dict.fromkeys(x["task"] for x in sel):
            xs = [x for x in sel if x["method"] == m and x["task"] == task]
            print(f"  {m:<13} {task:<9} sqrt {sum(x['selected'] == 'sqrt' for x in xs)}/{len(xs)}")
if a.out:
    json.dump(dict(seeds=seeds, summary=summary), open(a.out, "w"), indent=1)
