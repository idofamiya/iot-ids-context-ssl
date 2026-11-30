"""Paired comparisons for step 1 (REPORT 6.12): fixed-budget neural runs (results/scarf2fix_*) vs
XGBoost with early stopping on the same fit/val rows (results/scarf2_*), and v1 (results/scarf_cic_*)."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")
SEEDS = [42, 1, 2, 3, 4]
load = lambda p: {s: json.load(open(f"{R}{p}_s{s}/scarf.json"))["results"] for s in SEEDS}
fix, es, v1 = load("scarf2fix_cic"), load("scarf2_cic"), load("scarf_cic")


def v(runs, s, m, task, frac, metric="macro_f1"):
    return next(x[metric] for x in runs[s] if x["method"] == m and x["task"] == task and x["fraction"] == frac)


rows = [("scarf_ft[none] − mlp_scratch[none]", fix, "scarf_ft[none]", fix, "mlp_scratch[none]"),
        ("scarf_ft[sqrt] − mlp_scratch[sqrt]", fix, "scarf_ft[sqrt]", fix, "mlp_scratch[sqrt]"),
        ("scarf_linear[none] − raw_linear[none]", fix, "scarf_linear[none]", fix, "raw_linear[none]"),
        ("scarf_ft[none] − xgb[none]", fix, "scarf_ft[none]", es, "xgb[none]"),
        ("scarf_ft[sqrt] − xgb[sqrt]", fix, "scarf_ft[sqrt]", es, "xgb[sqrt]"),
        ("scarf_ft fixed[none] − v1 scarf_ft", fix, "scarf_ft[none]", v1, "scarf_ft"),
        ("mlp_scratch fixed[none] − v1 mlp_scratch", fix, "mlp_scratch[none]", v1, "mlp_scratch")]
cells = [(t, f) for t in ["binary", "category", "label"] for f in [0.01, 0.1, 1.0]]
print("| Comparison | " + " | ".join(f"{t} {f:.0%}" for t, f in cells) + " |")
print("|---|" + "---|" * len(cells))
for name, ra, ma, rb, mb in rows:
    out = []
    for t, f in cells:
        d = np.array([v(ra, s, ma, t, f) - v(rb, s, mb, t, f) for s in SEEDS])
        out.append(f"{d.mean():+.3f} [{int((d > 0).sum())}]")
    print(f"| {name} | " + " | ".join(out) + " |")
print("\nXGBoost (early stopping, same fit/val rows) macro-F1 mean: ")
for m in ["xgb[none]", "xgb[sqrt]"]:
    print(f"  {m}: " + "  ".join(f"{t} {f:.0%} {np.mean([v(es, s, m, t, f) for s in SEEDS]):.3f}" for t, f in cells))
print("\nbinary 100%, seed 1 (BenignTraffic held out): benign recall / attack recall / macro-F1")
for runs, m in [(es, "xgb[none]"), (es, "xgb[sqrt]"), (fix, "scarf_ft[none]"), (fix, "scarf_ft[sqrt]"),
                (fix, "mlp_scratch[sqrt]"), (fix, "raw_linear[sqrt]"), (fix, "scarf_linear[sqrt]")]:
    print(f"  {m:<20} " + " / ".join(f"{v(runs, 1, m, 'binary', 1.0, k):.3f}" for k in ["benign_recall", "attack_recall", "macro_f1"]))
