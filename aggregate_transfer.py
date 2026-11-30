"""REPORT 6.16: cross-dataset transfer on shared-v1 (results/transfer_s*), mean±std over 5 seeds."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "")
SEEDS = [42, 1, 2, 3, 4]
runs = {s: json.load(open(f"{R}transfer_s{s}/transfer.json"))["results"] for s in SEEDS}
T = list(dict.fromkeys(r["target"] for r in runs[SEEDS[0]]))
get = lambda s, t, m, f, k: next(r[k] for r in runs[s] if r["target"] == t and r["model"] == m and r["fraction"] == f)
arr = lambda *a: np.array([get(s, *a) for s in SEEDS])
for t in T:
    print(f"\n## target {t}: macro-F1 mean±std [benign recall / attack recall]")
    print("| model | " + " | ".join(["0 (zero-shot)", "1%", "10%", "100%"]) + " |")
    print("|---|---|---|---|---|")
    for m in ["xgb_src", "mlp_src", "xgb_T", "mlp_scratch", "ft_scarf_T", "ft_scarf_pool", "ft_sup_src"]:
        fr = [0.0] if m.endswith("_src") and not m.startswith("ft") else [0.01, 0.1, 1.0]
        cells = []
        for f in [0.0, 0.01, 0.1, 1.0]:
            if f not in fr:
                cells.append("–"); continue
            a = arr(t, m, f, "macro_f1")
            cells.append(f"{a.mean():.3f}±{a.std():.3f} [{arr(t, m, f, 'benign_recall').mean():.2f}/{arr(t, m, f, 'attack_recall').mean():.2f}]")
        print(f"| {m} | " + " | ".join(cells) + " |")
    print("Paired vs mlp_scratch, mean Δ [seeds > 0]: " + "  ".join(
        f"{m} {f:.0%} {(d := arr(t, m, f, 'macro_f1') - arr(t, 'mlp_scratch', f, 'macro_f1')).mean():+.3f} [{int((d > 0).sum())}]"
        for m in ["ft_scarf_T", "ft_scarf_pool", "ft_sup_src"] for f in [0.01, 0.1, 1.0]))
    same = sum(get(s, t, "ft_scarf_T", f, "macro_f1") == get(s, t, "ft_scarf_pool", f, "macro_f1") for s in SEEDS for f in [0.01, 0.1, 1.0])
    print(f"cells where ft_scarf_T and ft_scarf_pool give identical macro-F1: {same}/15")
