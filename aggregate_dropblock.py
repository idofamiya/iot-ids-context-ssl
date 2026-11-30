"""REPORT 6.22: is the 34-class W=100 neural gain of 6.20 an in-capture artefact?
Compares the label task of the original 6.20 main runs (34 labels, 17 of them block-split inside their capture)
with the --drop-block runs (the 17 block-split labels removed; only whole-file-held-out labels remain).
Usage: python aggregate_dropblock.py [--orig results/sslwin_main] [--drop results/sslwin_dropblock] [--include-partial]"""
import argparse, sys
from collections import defaultdict
import numpy as np
from aggregate_sslwin import load, ms, paired, cw_key

MODELS = ["xgb", "linear", "ft", "scratch"]
PAIRS = [("ft", "xgb"), ("scratch", "xgb"), ("ft", "scratch"), ("linear", "xgb")]


def index(runs):
    R = defaultdict(dict)  # (W, frac, model, cw) -> seed -> result
    for s, js in runs.items():
        for r in js["results"]:
            if r["task"] == "label":
                R[(r["W"], r["fraction"], r["model"], r["class_weight"])][s] = r
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="results/sslwin_main")
    ap.add_argument("--drop", default="results/sslwin_dropblock")
    ap.add_argument("--include-partial", action="store_true")
    a = ap.parse_args()
    O, D = index(load(a.orig)), index(load(a.drop, a.include_partial))
    if not D:
        sys.exit(f"no drop-block runs under {a.drop}_s*")
    dseeds = sorted({s for v in D.values() for s in v})
    print(f"# 34-class (orig) vs file-split labels only (drop-block), seeds orig {sorted({s for v in O.values() for s in v})}, "
          f"drop {dseeds}\n")
    keys = sorted({(k[0], k[1], k[3]) for k in D}, key=lambda k: (k[0], cw_key(k[2]), k[1]))
    print("## macro-F1 mean ± std: orig 34 labels → drop-block 17 labels")
    print("| W | weight | labels | " + " | ".join(MODELS) + " |")
    print("|---|---|---|" + "---|" * len(MODELS))
    for W, f, cw in keys:
        cells = [f"{ms([r['macro_f1'] for r in O[(W, f, mo, cw)].values()])} → {ms([r['macro_f1'] for r in D[(W, f, mo, cw)].values()])}"
                 for mo in MODELS]
        print(f"| {W} | {cw} | {f:.0%} | " + " | ".join(cells) + " |")
    print("\n## paired Δ macro-F1 [seeds > 0]: orig → drop-block")
    print("| W | weight | labels | " + " | ".join(f"{x} − {y}" for x, y in PAIRS) + " |")
    print("|---|---|---|" + "---|" * len(PAIRS))
    for W, f, cw in keys:
        g = lambda R, mo: {s: r["macro_f1"] for s, r in R[(W, f, mo, cw)].items()}
        print(f"| {W} | {cw} | {f:.0%} | " + " | ".join(f"{paired(g(O, x), g(O, y))} → {paired(g(D, x), g(D, y))}"
                                                     for x, y in PAIRS) + " |")
    # per-class F1 at the setting of the 6.20 claim
    for W, f in [(100, 1.0), (10, 1.0)]:
        for cw in sorted({k[2] for k in keys}, key=cw_key):
            rs = {mo: list(D[(W, f, mo, cw)].values()) for mo in MODELS}
            if not all(rs.values()) or "per_class_f1" not in rs["xgb"][0]:
                continue
            labs = sorted(rs["xgb"][0]["per_class_f1"])
            pc = {mo: {l: np.mean([r["per_class_f1"].get(l, np.nan) for r in rs[mo]]) for l in labs} for mo in MODELS}
            print(f"\n## per-class F1, drop-block, W={W}, {f:.0%} labels, {cw} (mean over seeds), sorted by scratch − xgb")
            print("| label | xgb | linear | ft | scratch | ft − xgb | scratch − xgb |")
            print("|---|---|---|---|---|---|---|")
            for l in sorted(labs, key=lambda l: pc["scratch"][l] - pc["xgb"][l]):
                print(f"| {l} | " + " | ".join(f"{pc[mo][l]:.3f}" for mo in MODELS)
                      + f" | {pc['ft'][l] - pc['xgb'][l]:+.3f} | {pc['scratch'][l] - pc['xgb'][l]:+.3f} |")
    print("\n## dropped labels / timings")
    for s, js in sorted(load(a.drop, a.include_partial).items()):
        sp = js.get("split_plan", {})
        secs = sum(r["seconds"] for r in js["results"]) + sum(v["seconds"] for v in js.get("pretrain", {}).values())
        print(f"seed {s}: {len(js['results'])} results, model+pretrain time {secs / 3600:.2f} h; dropped (W10): "
              f"{sp.get('W10', {}).get('_dropped_block_split_labels', '?')}")


if __name__ == "__main__":
    main()
