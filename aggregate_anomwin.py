"""REPORT 6.23: aggregate anomaly_window.py runs (benign-only scores vs voting).
Usage: python aggregate_anomwin.py [--pattern 'results/anomwin_s*'] [--include-partial] [--hard BenignTraffic.pcap.csv]

Part A (leave-one-benign-capture-out): per model, fold mean over the benign captures, then mean ± std over seeds;
the hard capture separately; paired Δ against voting; pre-registered criterion:
  benign R @ attack R 0.99 on the hard capture >= vote + 0.03 on >= 4/5 seeds (any scorer or rank hybrid).
Part B (leave-one-attack-category-out): held-out category recall per model; pre-registered criterion:
  held-out recall >= xgb + 0.2 with benign recall >= 0.9 on >= 3 categories (best scorer or `or` hybrid).
"""
import argparse, glob, json, re, sys
from collections import defaultdict
import numpy as np

SCORERS = ["iforest", "knn-agg", "flow-knn", "ssl-recon", "ssl-knn"]


def load(pattern, include_partial):
    runs = {}
    for f in sorted(glob.glob(f"{pattern}/anomaly_window.json")):
        mt = re.search(r"_s(\d+)[/\\]anomaly_window\.json$", f)
        if not mt:
            print(f"skip {f} (not a seed directory)", file=sys.stderr)
            continue
        js = json.load(open(f))
        parts = js["args"]["parts"].split(",")
        n_a = len({r["fold"] for r in js["results"] if r["part"] == "A"})
        n_b = len({r["fold"] for r in js["results"] if r["part"] == "B"})
        complete = ("A" not in parts or n_a == 4) and ("B" not in parts or n_b >= 7)
        if not complete:
            msg = f"seed {mt.group(1)}: A folds {n_a}/4, B folds {n_b}/7 (incomplete)"
            if not include_partial:
                print(f"skip {msg}", file=sys.stderr); continue
            print(f"partial {msg}", file=sys.stderr)
        runs[int(mt.group(1))] = js
    return runs


def ms(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "-"
    return f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def paired(a, b):
    s = sorted(set(a) & set(b))
    if not s:
        return "-"
    d = np.array([a[k] - b[k] for k in s])
    return f"{d.mean():+.3f} [{int((d > 0).sum())}/{len(d)}]"


def order(models):
    def key(m):
        if m.startswith(("xgb", "vote")):
            return (0, 0 if m.startswith("xgb") else 1, m)
        if m in SCORERS:
            return (1, SCORERS.index(m), m)
        kind, rest = m.split(":", 1)
        return (2 + ["rank", "and", "or"].index(kind), 0, rest)
    return sorted(models, key=key)


def part_a(runs, hard):
    R = defaultdict(lambda: defaultdict(dict))  # model -> seed -> fold -> result
    for s, js in runs.items():
        for r in js["results"]:
            if r["part"] == "A":
                R[r["model"]][s][r["fold"]] = r
    if not R:
        return
    models = order(R)
    folds = sorted({f for m in R.values() for v in m.values() for f in v})
    hard_f = next((f for f in folds if f == hard), None)
    print(f"# Part A: leave-one-benign-capture-out, W = 100, seeds {sorted(runs)}, folds {folds}\n")

    def per_seed(m, key, fold=None):
        out = {}
        for s, fr in R[m].items():
            v = [fr[f].get(key) for f in (folds if fold is None else [fold]) if f in fr]
            v = [x for x in v if x is not None]
            if v:
                out[s] = float(np.mean(v))
        return out

    print("## fold mean (4 benign captures) and the hard capture; mean ± std over seeds")
    print(f"| model | AUROC | benign R @ attack R 0.99 | benign R | attack R | {hard} benign R | {hard} benign R @ 0.99 | {hard} attack R |")
    print("|---|---|---|---|---|---|---|---|")
    for m in models:
        cells = [ms(per_seed(m, k).values()) for k in ("auroc", "benignR@attR0.99", "benign_recall", "attack_recall")]
        cells += [ms(per_seed(m, k, hard_f).values()) for k in ("benign_recall", "benignR@attR0.99", "attack_recall")] \
            if hard_f else ["-"] * 3
        print(f"| {m} | " + " | ".join(cells) + " |")
    print()
    if hard_f:
        votes = [m for m in models if m.startswith("vote")]
        print(f"## paired Δ on {hard}: benign R @ attack R 0.99 minus vote [seeds > 0]  (criterion: ≥ +0.03 on ≥ 4/5)")
        print("| model | " + " | ".join(f"− {v}" for v in votes) + " | passes |")
        print("|---|" + "---|" * (len(votes) + 1))
        passed = []
        for m in models:
            if m.startswith(("xgb", "vote", "and:", "or:")):
                continue
            a = per_seed(m, "benignR@attR0.99", hard_f)
            cells, ok = [], True
            for v in votes:
                b = per_seed(v, "benignR@attR0.99", hard_f)
                cells.append(paired(a, b))
                d = [a[k] - b[k] for k in set(a) & set(b)]
                ok &= bool(d) and np.mean(d) >= 0.03 and sum(x > 0 for x in d) >= max(1, int(np.ceil(0.8 * len(d))))
            print(f"| {m} | " + " | ".join(cells) + f" | {'YES' if ok else 'no'} |")
            if ok:
                passed.append(m)
        print(f"\nCriterion A (vs every vote weighting): {'MET by ' + ', '.join(passed) if passed else 'NOT met'}"
              f" ({sum(1 for m in models if not m.startswith(('xgb', 'vote', 'and:', 'or:')))} candidates)\n")
        print(f"## thresholded hybrids on {hard}: benign R / attack R, Δ benign R vs the vote they combine [seeds > 0]")
        print("| model | benign R | attack R (fold mean) | Δ benign R vs vote | Δ attack R vs vote (fold mean) |")
        print("|---|---|---|---|---|")
        for m in models:
            if not m.startswith(("and:", "or:")):
                continue
            v = m.split(":", 1)[1].split("+")[0]
            print(f"| {m} | {ms(per_seed(m, 'benign_recall', hard_f).values())} | {ms(per_seed(m, 'attack_recall').values())} | "
                  f"{paired(per_seed(m, 'benign_recall', hard_f), per_seed(v, 'benign_recall', hard_f))} | "
                  f"{paired(per_seed(m, 'attack_recall'), per_seed(v, 'attack_recall'))} |")
        print()
    # per-category attack recall at the threshold
    cats = sorted({c for m in R.values() for v in m.values() for r in v.values() for c in r.get("per_category_recall", {})})
    print("## attack recall per category at the model's threshold (fold mean, mean over seeds)")
    print("| model | " + " | ".join(cats) + " |")
    print("|---|" + "---|" * len(cats))
    for m in models:
        if m.startswith(("rank:", "and:", "or:")):
            continue
        row = []
        for c in cats:
            v = [np.mean([r["per_category_recall"][c] for r in fr.values() if c in r.get("per_category_recall", {})])
                 for fr in R[m].values()]
            row.append(f"{np.mean(v):.3f}" if v else "-")
        print(f"| {m} | " + " | ".join(row) + " |")
    print()


def part_b(runs):
    R = defaultdict(lambda: defaultdict(dict))  # model -> heldout -> seed -> result
    for s, js in runs.items():
        for r in js["results"]:
            if r["part"] == "B":
                R[r["model"]][r["heldout"]][s] = r
    if not R:
        return
    models = order(R)
    cats = sorted({c for m in R.values() for c in m})
    print(f"# Part B: leave-one-attack-category-out, seeds {sorted(runs)}\n")
    for key, title in [("heldout_recall", "held-out category recall at the model's threshold"),
                       ("heldoutR@benR0.99", "held-out recall at the test-benign 99th percentile (ranking, oracle threshold)"),
                       ("auroc_heldout", "AUROC held-out category vs benign"),
                       ("benign_recall", "benign recall at the model's threshold"),
                       ("seen_attack_recall", "recall of the other (seen) attack categories")]:
        print(f"## {title}; mean over seeds")
        print("| model | " + " | ".join(cats) + " |")
        print("|---|" + "---|" * len(cats))
        for m in models:
            if key in ("heldoutR@benR0.99", "auroc_heldout") and m.startswith(("and:", "or:")):
                continue
            if key in ("heldout_recall", "benign_recall", "seen_attack_recall") and m.startswith("rank:"):
                continue
            row = []
            for c in cats:
                v = [r.get(key) for r in R[m][c].values()]
                v = [x for x in v if x is not None]
                row.append(f"{np.mean(v):.3f}" if v else "-")
            print(f"| {m} | " + " | ".join(row) + " |")
        print()
    xg = next((m for m in models if m.startswith("xgb")), None)
    print(f"## criterion B: held-out recall ≥ {xg} + 0.2 with benign recall ≥ 0.9 (scorers and `or` hybrids, means over seeds)")
    print("| category | xgb held-out R | best candidate | its held-out R | Δ | benign R | paired [seeds > 0] | passes |")
    print("|---|---|---|---|---|---|---|---|")
    n_pass = 0
    for c in cats:
        base = {s: r["heldout_recall"] for s, r in R[xg][c].items()}
        cands = []
        for m in models:
            if not (m in SCORERS or m.startswith("or:")):
                continue
            h = {s: r["heldout_recall"] for s, r in R[m][c].items()}
            b = float(np.mean([r["benign_recall"] for r in R[m][c].values()]))
            d = float(np.mean([h[s] - base[s] for s in set(h) & set(base)]))
            cands.append(dict(m=m, h=float(np.mean(list(h.values()))), d=d, b=b, p=paired(h, base), ok=d >= 0.2 and b >= 0.9))
        # best = largest Δ among candidates keeping benign R >= 0.9; if none does, largest Δ overall
        keep = [x for x in cands if x["b"] >= 0.9]
        best = max(keep or cands, key=lambda x: x["d"])
        n_pass += best["ok"]
        print(f"| {c} | {np.mean(list(base.values())):.3f} | {best['m']}{'' if keep else ' (benign R < 0.9)'} | {best['h']:.3f} | "
              f"{best['d']:+.3f} | {best['b']:.3f} | {best['p']} | {'YES' if best['ok'] else 'no'} |")
    print(f"\nCriterion B: {n_pass} / {len(cats)} categories ({'MET' if n_pass >= 3 else 'NOT met'}; needs ≥ 3)\n")


def thresholds(runs):
    print("## inner thresholds (99th percentile of the held-out training benign capture): spread across inner captures")
    rows = defaultdict(list)
    for s, js in runs.items():
        for fold, t in js.get("thresholds", {}).items():
            for sc, v in t["inner"].items():
                if len(v) > 1 and np.mean(v) != 0:
                    rows[sc].append(np.std(v) / abs(np.mean(v)))
    for sc in SCORERS:
        if rows[sc]:
            print(f"- {sc}: relative std of the inner thresholds {np.mean(rows[sc]):.2f} (mean over folds and seeds)")
    print()


def timings(pattern, runs):
    for s in sorted(runs):
        for f in glob.glob(pattern.replace("*", str(s)) + "/anomaly_window.log") or glob.glob(f"results/anomwin_s{s}/anomaly_window.log"):
            m = re.search(r"\((\d+)s total\)", open(f).read())
            print(f"seed {s}: {int(m.group(1)) / 3600:.2f} h" if m else f"seed {s}: running")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="results/anomwin_s*")
    ap.add_argument("--include-partial", action="store_true")
    ap.add_argument("--hard", default="BenignTraffic.pcap.csv")
    a = ap.parse_args()
    runs = load(a.pattern, a.include_partial)
    if not runs:
        sys.exit(f"no runs under {a.pattern}")
    part_a(runs, a.hard)
    part_b(runs)
    thresholds(runs)
    timings(a.pattern, runs)


if __name__ == "__main__":
    main()
