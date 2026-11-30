"""REPORT 6.19: benign generalisation with windows (results/benign_win_s*), leave-one-benign-capture-out.
Per (W, model, weighting): mean over seeds of the fold mean and of the worst fold. Uses whatever seeds exist."""
import json, os, sys
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")
SEEDS = [s for s in [42, 1, 2, 3, 4] if os.path.exists(f"{R}benign_win_s{s}/benign_window.json")]
rows = []
for s in SEEDS:
    for r in json.load(open(f"{R}benign_win_s{s}/benign_window.json"))["results"]:
        r["seed"] = s; rows.append(r)
print(f"seeds: {SEEDS}")
Ws = sorted({r["W"] for r in rows})
folds = sorted({r["fold"] for r in rows})
MODELS = ["row", "vote", "window", "ctx", "ens"]
CWS = ["none", "sqrt", "bal"]
HARD = "BenignTraffic.pcap.csv"


def sel(**k):
    return [r for r in rows if all(r[a] == b for a, b in k.items())]


def per_seed(W, m, cw, key, agg):
    """seed -> aggregate over folds"""
    out = []
    for s in SEEDS:
        v = [r[key] for r in sel(W=W, model=m, class_weight=cw, seed=s)]
        if v:
            out.append(agg(v))
    return np.array(out)


def cell(W, m, cw, key, agg=np.mean):
    a = per_seed(W, m, cw, key, agg)
    return f"{a.mean():.3f}" if len(a) else "-"


def hard(W, m, cw, key):
    a = np.array([r[key] for r in sel(W=W, model=m, class_weight=cw, fold=HARD)])
    return f"{a.mean():.3f}" if len(a) else "-"


for cw in CWS:
    print(f"\n## weighting {cw}: mean over folds | worst fold | {HARD} (mean over seeds)")
    print("| W | model | macro-F1 | benign R | benign R worst | benign R hard | attack R | AUROC | benR@attR.99 | benR@.99 hard |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for W in Ws:
        for m in MODELS:
            if not sel(W=W, model=m, class_weight=cw):
                continue
            if W == 1 and m == "window":
                continue  # same information as row at W = 1
            print(f"| {W} | {m} | {cell(W, m, cw, 'macro_f1')} | {cell(W, m, cw, 'benign_recall')} | "
                  f"{cell(W, m, cw, 'benign_recall', np.min)} | {hard(W, m, cw, 'benign_recall')} | "
                  f"{cell(W, m, cw, 'attack_recall')} | {cell(W, m, cw, 'auroc')} | "
                  f"{cell(W, m, cw, 'benignR@attR0.99')} | {hard(W, m, cw, 'benignR@attR0.99')} |")

print("\n## benign recall per held-out capture (sqrt, mean over seeds)")
print("| W | model | " + " | ".join(f.replace(".pcap.csv", "") for f in folds) + " |")
print("|---|---|" + "---|" * len(folds))
for W in Ws:
    for m in MODELS:
        if (W == 1 and m == "window") or not sel(W=W, model=m, class_weight="sqrt"):
            continue
        print(f"| {W} | {m} | " + " | ".join(hard_ if (hard_ := f"{np.mean([r['benign_recall'] for r in sel(W=W, model=m, class_weight='sqrt', fold=f)]):.3f}") else "-"
                                             for f in folds) + " |")


def paired(W, a, b, cw, key):
    x, y = per_seed(W, a, cw, key, np.mean), per_seed(W, b, cw, key, np.mean)
    d = x - y
    return f"{d.mean():+.3f} [{int((d > 0).sum())}/{len(d)}]"


print("\n## paired differences, fold-mean, Δ [seeds > 0]")
for W in [w for w in Ws if w > 1]:
    for cw in CWS:
        print(f"  W={W:<3} {cw:<4} " + "  ".join(
            f"{a}-{b}: F1 {paired(W, a, b, cw, 'macro_f1')} benR {paired(W, a, b, cw, 'benign_recall')} "
            f"AUC {paired(W, a, b, cw, 'auroc')}"
            for a, b in [("vote", "window"), ("ctx", "vote"), ("ens", "vote")]))
