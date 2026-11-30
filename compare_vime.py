"""REPORT 6.14: VIME-style masked-feature pretraining vs SCARF, same fixed budget (15 epochs, >= 4000 steps).
VIME: results/vime_cic_* (scarf_* names = VIME encoder). SCARF, scratch, raw linear: results/scarf2fix_cic_*.
XGBoost reference: results/scarf3xgb_cic_* (fixed 100 rounds) if present, else scarf2_cic_* (early stopping)."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")
SEEDS = [42, 1, 2, 3, 4]
load = lambda p: {s: json.load(open(f"{R}{p}_s{s}/scarf.json"))["results"] for s in SEEDS}
VI, SC = load("vime_cic"), load("scarf2fix_cic")
XG = load("scarf3xgb_cic") if all(os.path.exists(f"{R}scarf3xgb_cic_s{s}/scarf.json") for s in SEEDS) else load("scarf2_cic")
v = lambda r, s, m, t, f, k="macro_f1": next(x[k] for x in r[s] if x["method"] == m and x["task"] == t and x["fraction"] == f)
arr = lambda r, m, t, f, k="macro_f1": np.array([v(r, s, m, t, f, k) for s in SEEDS])
cells = [(t, f) for t in ["binary", "category", "label"] for f in [0.01, 0.1, 1.0]]
print("| Method | " + " | ".join(f"{t} {f:.0%}" for t, f in cells) + " |")
print("|---|" + "---|" * len(cells))
rows = [("VIME ft", VI, "scarf_ft"), ("SCARF ft", SC, "scarf_ft"), ("MLP scratch", SC, "mlp_scratch"),
        ("VIME linear", VI, "scarf_linear"), ("SCARF linear", SC, "scarf_linear"), ("raw linear", SC, "raw_linear"),
        ("XGBoost", XG, "xgb")]
for cw in ["none", "sqrt"]:
    for name, r, m in rows:
        print(f"| {name} [{cw}] | " + " | ".join(f"{(a := arr(r, f'{m}[{cw}]', t, f)).mean():.3f}±{a.std():.3f}" for t, f in cells) + " |")
print("\nPaired mean Δ [seeds > 0]")
for cw in ["none", "sqrt"]:
    for name, (ra, ma), (rb, mb) in [("VIME ft − SCARF ft", (VI, "scarf_ft"), (SC, "scarf_ft")),
                                     ("VIME ft − scratch", (VI, "scarf_ft"), (SC, "mlp_scratch")),
                                     ("VIME linear − SCARF linear", (VI, "scarf_linear"), (SC, "scarf_linear")),
                                     ("VIME linear − raw linear", (VI, "scarf_linear"), (SC, "raw_linear"))]:
        out = [f"{(d := arr(ra, f'{ma}[{cw}]', t, f) - arr(rb, f'{mb}[{cw}]', t, f)).mean():+.3f} [{int((d > 0).sum())}]" for t, f in cells]
        print(f"| {name} [{cw}] | " + " | ".join(out) + " |")
print("\nbinary 100% benign recall mean / seed 1: " + "  ".join(
    f"{n}[{cw}] {arr(r, f'{m}[{cw}]', 'binary', 1.0, 'benign_recall').mean():.3f}/{v(r, 1, f'{m}[{cw}]', 'binary', 1.0, 'benign_recall'):.3f}"
    for n, r, m in rows[:3] for cw in ["none", "sqrt"]))
pl = [json.load(open(f"{R}vime_cic_s{s}/scarf.json"))["pretrain_seconds"] for s in SEEDS]
print(f"VIME pretraining seconds mean {np.mean(pl):.0f}")
