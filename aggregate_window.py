"""REPORT 6.15: window models vs per-row voting (results/window_cic_s*), mean±std over 5 seeds."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")
SEEDS = [42, 1, 2, 3, 4]
runs = {s: json.load(open(f"{R}window_cic_s{s}/window.json"))["results"] for s in SEEDS}
get = lambda s, W, t, m, cw, k: next(r[k] for r in runs[s] if r["W"] == W and r["task"] == t and r["model"] == m
                                     and r["class_weight"] == cw)
arr = lambda *a: np.array([np.nan if get(s, *a) is None else get(s, *a) for s in SEEDS], dtype=float)
Ws = sorted({r["W"] for r in runs[SEEDS[0]]})
for cw in ["none", "sqrt"]:
    print(f"\n## class weighting {cw}: macro-F1 mean±std [benign recall] (5 seeds)")
    print("| W | model | binary | category | label | DoS→DDoS | DDoS→DoS |")
    print("|---|---|---|---|---|---|---|")
    for W in Ws:
        for m in (["row"] if W == 1 else ["row", "vote", "window"]):
            cells = []
            for t in ["binary", "category", "label"]:
                a, b = arr(W, t, m, cw, "macro_f1"), arr(W, t, m, cw, "benign_recall")
                cells.append(f"{a.mean():.3f}±{a.std():.3f} [{np.nanmean(b):.2f}]")
            c1, c2 = arr(W, "category", m, cw, "DoS->DDoS"), arr(W, "category", m, cw, "DDoS->DoS")
            print(f"| {W} | {m} | " + " | ".join(cells) + f" | {np.nanmean(c1):.3f} | {np.nanmean(c2):.3f} |")
    print("\nPaired window − vote, mean Δ macro-F1 [seeds > 0]")
    for W in Ws[1:]:
        print(f"  W={W}: " + "  ".join(
            f"{t} {(d := arr(W, t, 'window', cw, 'macro_f1') - arr(W, t, 'vote', cw, 'macro_f1')).mean():+.3f} [{int((d > 0).sum())}]"
            for t in ["binary", "category", "label"]))
print("\nTest windows per seed (W, task=label): " + "  ".join(
    f"W={W}: {int(np.mean([get(s, W, 'label', 'window', 'none', 'test_windows') for s in SEEDS]))}" for W in Ws))
