#!/usr/bin/env python
"""Tables and pre-registered tests for REPORT 6.26 (prereg_diad.md) from results/diad{win,leak}_s<seed>/*.json.
Per seed the mean over the 4 benign folds; 95% Student-t CIs over seeds; paired differences: mean [CI] (seeds > 0 / n)."""
import glob, json, os
import numpy as np
from scipy import stats

os.chdir(os.path.expanduser("~/ciciot2023"))
SEEDS = [42, 1, 2, 3, 4]
MODELS = ["xgb-row", "rf-row", "xgb-vote", "rf-vote", "ctx-src10", "ctx-all10", "ctx-all60", "ens"]


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan, len(v)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), v.mean() - h, v.mean() + h, len(v)


def f(d, k=3):
    m, lo, hi, n = ci(list(d.values()))
    return "-" if n == 0 else (f"{m:.{k}f}" if n == 1 else f"{m:.{k}f} [{lo:.{k}f}, {hi:.{k}f}]")


def diff(a, b, k=3):
    ks = [s for s in SEEDS if s in a and s in b]
    dv = {s: a[s] - b[s] for s in ks}
    m, lo, hi, n = ci(list(dv.values()))
    return (f"{m:+.{k}f} [{lo:+.{k}f}, {hi:+.{k}f}] ({sum(x > 0 for x in dv.values())}/{n})" if n > 1 else "-"), dv


def verdict(ok_mean, per_seed_ok):
    n = len(per_seed_ok)
    k = sum(per_seed_ok)
    return f"{'HOLDS' if ok_mean and k >= 4 else 'FAILS'} (mean {'yes' if ok_mean else 'no'}, {k}/{n} seeds)"


# ------------------------------------------------------------------ A
W = {}
for p in glob.glob("results/diadwin_s*/diad_window.json"):
    if "smoke" in p:
        continue
    j = json.load(open(p))
    W[j["args"]["seed"]] = j
print(f"######## A: held-out captures, context, voting — seeds {sorted(W)}")
for s in sorted(W):
    j = W[s]
    print(f"  seed {s}: held out " + ", ".join(f"{k} ({v:,})" for k, v in sorted(j["held_out"].items())))


def wget(model, cw, key):
    out = {}
    for s, j in W.items():
        v = [r[key] for r in j["results"] if r["model"] == model and r["class_weight"] == cw and r.get(key) is not None]
        if len(v) == 4:
            out[s] = float(np.mean(v))
    return out


KEYS = [("attack_recall", "attack R"), ("benign_recall_bg", "benign R bg"), ("benign_recall_cap", "benign R cap"),
        ("auroc_bg", "AUROC bg"), ("auroc_cap", "AUROC cap"), ("benignR@attR0.99_bg", "benR@attR.99 bg"),
        ("benignR@attR0.99_cap", "benR@attR.99 cap"), ("benign_recall_mixedsrc", "benR mixed src"),
        ("benign_recall_puresrc", "benR pure src"), ("macro_f1", "macro-F1")]
for cw in ["sqrt", "none", "bal"]:
    print(f"\n--- weighting {cw} (mean over 4 folds per seed, then 95% CI over seeds)")
    print("| model | " + " | ".join(n for _, n in KEYS) + " |")
    print("|---" * (len(KEYS) + 1) + "|")
    for m in MODELS:
        print(f"| {m} | " + " | ".join(f(wget(m, cw, k)) for k, _ in KEYS) + " |")

print("\n--- per fold (sqrt, mean over seeds): benign R bg / cap, xgb-row | ctx-all10 | xgb-vote")
folds = sorted({r["fold"] for j in W.values() for r in j["results"]})
for fo in folds:
    row = []
    for m in ["xgb-row", "ctx-all10", "xgb-vote"]:
        bg = [r["benign_recall_bg"] for j in W.values() for r in j["results"]
              if r["fold"] == fo and r["model"] == m and r["class_weight"] == "sqrt"]
        cp = [r["benign_recall_cap"] for j in W.values() for r in j["results"]
              if r["fold"] == fo and r["model"] == m and r["class_weight"] == "sqrt"]
        row.append(f"{np.mean(bg):.3f}/{np.mean(cp):.3f}")
    print(f"  {fo:<16} " + " | ".join(row))

if W:
    print("\n--- pre-registered (sqrt)")
    ar, au = wget("xgb-row", "sqrt", "attack_recall"), wget("xgb-row", "sqrt", "auroc_cap")
    ok = [ar[s] >= 0.95 and au[s] >= 0.99 for s in ar]
    print(f"HA1 xgb-row attack R >= 0.95 and AUROC cap >= 0.99: attack R {f(ar)}, AUROC cap {f(au)} -> "
          + verdict(np.mean(list(ar.values())) >= 0.95 and np.mean(list(au.values())) >= 0.99, ok))
    bg, cp = wget("xgb-row", "sqrt", "benign_recall_bg"), wget("xgb-row", "sqrt", "benign_recall_cap")
    t, dv = diff(bg, cp)
    print(f"HA2 xgb-row benign R bg − cap < −0.05: {t} -> " + verdict(np.mean(list(dv.values())) < -0.05,
                                                                       [x < -0.05 for x in dv.values()]))
    a, b = wget("ctx-all10", "sqrt", "benignR@attR0.99_bg"), wget("xgb-row", "sqrt", "benignR@attR0.99_bg")
    t, dv = diff(a, b)
    print(f"HA3 ctx-all10 − xgb-row benR@attR.99 bg >= +0.02: {t} -> " + verdict(np.mean(list(dv.values())) >= 0.02,
                                                                                  [x >= 0.02 for x in dv.values()]))
    a, b = wget("xgb-vote", "sqrt", "benign_recall_bg"), wget("xgb-row", "sqrt", "benign_recall_bg")
    t, dv = diff(a, b)
    print(f"HA4 xgb-vote − xgb-row benign R bg < 0: {t} -> " + verdict(np.mean(list(dv.values())) < 0,
                                                                         [x < 0 for x in dv.values()]))
    print("\n--- secondary (sqrt): differences to xgb-row")
    for m in ["ctx-src10", "ctx-all10", "ctx-all60", "ens", "xgb-vote"]:
        for k in ["attack_recall", "benign_recall_bg", "auroc_bg", "benignR@attR0.99_bg", "benign_recall_mixedsrc"]:
            print(f"  {m:<10} {k:<24} {diff(wget(m, 'sqrt', k), wget('xgb-row', 'sqrt', k))[0]}")

# ------------------------------------------------------------------ B
L = {}
for p in glob.glob("results/diadleak_s*/diad_leak.json"):
    if "smoke" in p:
        continue
    j = json.load(open(p))
    L[j["args"]["seed"]] = j
print(f"\n######## B: capture-label leakage — seeds {sorted(L)}")


def lget(an, key, label=None):
    out = {}
    for s, j in L.items():
        v = [r[key] for r in j["results"] if r["analysis"] == an and (label is None or r.get("label") == label)
             and r.get(key) is not None]
        if len(v) == 4:
            out[s] = float(np.mean(v))
    return out


for an in ["B1", "B1-pib", "B1-other"]:
    print(f"{an:<9} AUROC {f(lget(an, 'auroc'))}  flagged benign capture {f(lget(an, 'flag_benign_capture'))}  "
          f"flagged attack-capture background {f(lget(an, 'flag_attack_capture'))}")
print("  per fold (B1 AUROC, mean over seeds): " + ", ".join(
    f"{fo} {np.mean([r['auroc'] for j in L.values() for r in j['results'] if r['analysis'] == 'B1' and r['fold'] == fo]):.3f}"
    for fo in sorted({r['fold'] for j in L.values() for r in j['results']})))
for lab in ["capture", "flow"]:
    print(f"B2 {lab:<7} label: flagged benign cap {f(lget('B2', 'flag_bencap', lab))}, background {f(lget('B2', 'flag_bg', lab))}, "
          f"background of attack hosts {f(lget('B2', 'flag_bg_attackhost', lab))}, attack recall {f(lget('B2', 'flag_attack', lab))}")
if L:
    a = lget("B1", "auroc")
    print("\n--- pre-registered")
    print(f"HB1 B1 AUROC >= 0.75: {f(a)} -> " + verdict(np.mean(list(a.values())) >= 0.75, [x >= 0.75 for x in a.values()]))
    c, fl = lget("B2", "flag_bg", "capture"), lget("B2", "flag_bg", "flow")
    print(f"HB2 background flagged: capture label {f(c)} (>= 0.50), flow label {f(fl)} (<= 0.20) -> "
          + verdict(np.mean(list(c.values())) >= 0.5 and np.mean(list(fl.values())) <= 0.2,
                    [c[s] >= 0.5 and fl[s] <= 0.2 for s in c if s in fl]))
