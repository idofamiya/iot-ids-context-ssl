"""Step 2 (REPORT 6.13): (a) training budget at 1%/10% labels, (b) XGBoost on SCARF embeddings.
Budgets: ep = pure 15 epochs (results/scarf3ep_*), 1k = >= 1000 steps (scarf3m1k_*), 4k = >= 4000 steps (scarf2fix_*).
XGBoost: fixed 100 rounds, no validation (scarf3xgb_*)."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")
SEEDS = [42, 1, 2, 3, 4]
load = lambda p: {s: json.load(open(f"{R}{p}_s{s}/scarf.json"))["results"] for s in SEEDS}
B = {"15 ep": load("scarf3ep_cic"), ">=1k steps": load("scarf3m1k_cic"), ">=4k steps": load("scarf2fix_cic")}
X = load("scarf3xgb_cic")


def v(runs, s, m, task, frac, metric="macro_f1"):
    return next(x[metric] for x in runs[s] if x["method"] == m and x["task"] == task and x["fraction"] == frac)


def arr(runs, m, t, f, metric="macro_f1"):
    return np.array([v(runs, s, m, t, f, metric) for s in SEEDS])


ms = lambda a: f"{a.mean():.3f}±{a.std():.3f}"
TASKS = ["binary", "category", "label"]

print("## (a) Budget at low label fractions: test macro-F1 mean±std (5 seeds), [epochs actually trained]")
cells = [(t, f) for t in TASKS for f in [0.01, 0.1]]
print("| Method | Budget | " + " | ".join(f"{t} {f:.0%}" for t, f in cells) + " |")
print("|---|---|" + "---|" * len(cells))
for m in ["scarf_ft", "mlp_scratch", "scarf_linear", "raw_linear"]:
    for cw in ["none", "sqrt"]:
        for b, runs in B.items():
            out = [f"{ms(arr(runs, f'{m}[{cw}]', t, f))} [{arr(runs, f'{m}[{cw}]', t, f, 'epochs').mean():.0f}]" for t, f in cells]
            print(f"| {m}[{cw}] | {b} | " + " | ".join(out) + " |")
print("\nXGBoost (fixed 100 rounds) for reference: " + "  ".join(
    f"{t} {f:.0%} none {arr(X, 'xgb[none]', t, f).mean():.3f} / sqrt {arr(X, 'xgb[sqrt]', t, f).mean():.3f}" for t, f in cells))

print("\nPaired: scarf_ft − mlp_scratch per budget, mean Δ [seeds > 0]")
for cw in ["none", "sqrt"]:
    for b, runs in B.items():
        out = []
        for t, f in cells:
            d = arr(runs, f"scarf_ft[{cw}]", t, f) - arr(runs, f"mlp_scratch[{cw}]", t, f)
            out.append(f"{d.mean():+.3f} [{int((d > 0).sum())}]")
        print(f"  [{cw}] {b:<11} " + "  ".join(f"{t} {f:.0%}: {o}" for (t, f), o in zip(cells, out)))

print("\n## (b) XGBoost inputs, fixed 100 rounds: test macro-F1 mean±std (5 seeds)")
cells9 = [(t, f) for t in TASKS for f in [0.01, 0.1, 1.0]]
print("| Method | " + " | ".join(f"{t} {f:.0%}" for t, f in cells9) + " |")
print("|---|" + "---|" * len(cells9))
for m in ["xgb", "xgb_scarf", "xgb_emb"]:
    for cw in ["none", "sqrt"]:
        print(f"| {m}[{cw}] | " + " | ".join(ms(arr(X, f"{m}[{cw}]", t, f)) for t, f in cells9) + " |")
print("\nPaired Δ vs xgb (same class weighting), mean [seeds > 0]")
for m in ["xgb_scarf", "xgb_emb"]:
    for cw in ["none", "sqrt"]:
        out = []
        for t, f in cells9:
            d = arr(X, f"{m}[{cw}]", t, f) - arr(X, f"xgb[{cw}]", t, f)
            out.append(f"{d.mean():+.3f} [{int((d > 0).sum())}]")
        print(f"| {m}[{cw}] − xgb[{cw}] | " + " | ".join(out) + " |")
print("\nBest neural (scarf_ft fixed budget, 100%, results/scarf2fix) vs xgb fixed 100 rounds:")
for cw in ["none", "sqrt"]:
    print(f"  [{cw}] " + "  ".join(f"{t}: scarf_ft {arr(B['>=4k steps'], f'scarf_ft[{cw}]', t, 1.0).mean():.3f} "
                                  f"xgb {arr(X, f'xgb[{cw}]', t, 1.0).mean():.3f} "
                                  f"xgb_scarf {arr(X, f'xgb_scarf[{cw}]', t, 1.0).mean():.3f}" for t in TASKS))

print("\nBinary 100%: benign recall / attack recall, mean over seeds and seed 1 (BenignTraffic held out)")
for m in ["xgb", "xgb_scarf", "xgb_emb"]:
    for cw in ["none", "sqrt"]:
        n = f"{m}[{cw}]"
        br, ar = arr(X, n, "binary", 1.0, "benign_recall"), arr(X, n, "binary", 1.0, "attack_recall")
        print(f"  {n:<16} mean {br.mean():.3f} / {ar.mean():.4f}   seed 1 {br[1]:.3f} / {ar[1]:.4f}")
print("\nSeconds per fit (mean over seeds, 100%): " + "  ".join(
    f"{m}[none] {t} {arr(X, f'{m}[none]', t, 1.0, 'seconds').mean():.0f}s" for m in ["xgb", "xgb_scarf", "xgb_emb"] for t in TASKS))
