#!/usr/bin/env python
"""Confidence intervals and figures for the paper (review step 2).

Per-row predictions were not stored, so the resampling unit is the seed (and, for LOO, the held-out
capture inside a seed). With 5 seeds a percentile bootstrap understates the width (only 126 distinct
resamples), so every interval here is a Student-t 95% CI over seeds: mean +- t(0.975, n-1) * sd / sqrt(n).
Differences are paired by seed (same split, same test rows). [k/n] = seeds with a positive difference.

Usage (env iot, from ~/ciciot2023):  python stats_ci.py  ->  stats_ci.log, stats_ci.json, paper/fig_*.pdf
"""
import glob, json, os, sys
import numpy as np
from scipy import stats

os.chdir(os.path.expanduser("~/ciciot2023"))
SEEDS = [42, 1, 2, 3, 4]
HARD = "BenignTraffic.pcap.csv"
OUT = {}
LOG = open("stats_ci.log", "w")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n")


def ci(v):
    v = np.asarray([x for x in v if x is not None and not np.isnan(x)], dtype=float)
    n = len(v)
    if n == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, sd=np.nan, vals=[])
    m = v.mean()
    if n == 1:
        return dict(n=1, mean=m, lo=np.nan, hi=np.nan, sd=np.nan, vals=v.tolist())
    sd = v.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return dict(n=n, mean=m, lo=m - h, hi=m + h, sd=sd, vals=v.tolist())


def fmt(c, d=3):
    if c["n"] == 0:
        return "-"
    if c["n"] == 1:
        return f"{c['mean']:.{d}f}"
    return f"{c['mean']:.{d}f} [{c['lo']:.{d}f}, {c['hi']:.{d}f}]"


def fmtd(a, b, d=3):
    """paired difference a - b over seeds present in both (dicts seed -> value)"""
    ks = [s for s in SEEDS if s in a and s in b and a[s] is not None and b[s] is not None]
    dv = [a[s] - b[s] for s in ks]
    c = ci(dv)
    k = sum(x > 0 for x in dv)
    return f"{c['mean']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}] ({k}/{len(dv)})", c


def put(key, c):
    OUT[key] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in c.items()}


def jl(path):
    return json.load(open(path))


# ---------------------------------------------------------------- Table I
p("# 95% CIs over seeds (Student t, n = number of seeds); paired differences: mean [CI] (seeds > 0 / n)\n")
p("## Table I: single-flow XGBoost, CICIoT2023, file split, no weighting")
T1 = {}
for s in SEEDS:
    for r in jl(f"results/final_seed{s}/baselines.json")["results"]:
        if r["model"] == "XGBoost":
            T1.setdefault(r["task"], {})[s] = r["macro_f1"]
for t in ["binary", "category", "label"]:
    c = ci(list(T1[t].values())); put(f"T1/{t}", c)
    p(f"  {t:<9} macro-F1 {fmt(c)}")
loo = {}
for s in SEEDS:
    j = jl(f"results/loo_CICIoT2023_s{s}/baselines.json")
    fm = {str(k): v["file"] for k, v in j["loo_folds"].items()}
    for r in j["results"]:
        if r["model"] == "XGBoost":
            loo.setdefault(fm[str(r["fold"])], {})[s] = r["benign_recall"]
for f in sorted(loo):
    c = ci(list(loo[f].values())); put(f"T1/loo/{f}", c)
    p(f"  LOO benign recall {f:<26} {fmt(c)}")

# ---------------------------------------------------------------- Table II
p("\n## Table II: single flows, CICIoT2023, sqrt weighting (SCARF ft / scratch: fixed budget; XGBoost: sqrt)")
T2 = {}
for s in SEEDS:
    for d, ms in [("scarf2fix", ["scarf_ft[sqrt]", "mlp_scratch[sqrt]"]), ("scarf2", ["xgb[sqrt]"])]:
        for r in jl(f"results/{d}_cic_s{s}/scarf.json")["results"]:
            if r["method"] in ms:
                T2.setdefault((r["task"], r["fraction"], r["method"]), {})[s] = r["macro_f1"]
for t in ["binary", "category", "label"]:
    for fr in [0.01, 0.1, 1.0]:
        cells = {m: T2[(t, fr, m)] for m in ["scarf_ft[sqrt]", "mlp_scratch[sqrt]", "xgb[sqrt]"]}
        for m, v in cells.items():
            put(f"T2/{t}/{fr}/{m}", ci(list(v.values())))
        d1, c1 = fmtd(cells["scarf_ft[sqrt]"], cells["xgb[sqrt]"]); put(f"T2/{t}/{fr}/ft-xgb", c1)
        d2, c2 = fmtd(cells["scarf_ft[sqrt]"], cells["mlp_scratch[sqrt]"]); put(f"T2/{t}/{fr}/ft-scratch", c2)
        p(f"  {t:<8} {fr:>5.0%}  ft {fmt(ci(list(cells['scarf_ft[sqrt]'].values())))}  "
          f"scratch {fmt(ci(list(cells['mlp_scratch[sqrt]'].values())))}  xgb {fmt(ci(list(cells['xgb[sqrt]'].values())))}")
        p(f"                 ft-xgb {d1}   ft-scratch {d2}")

# ---------------------------------------------------------------- Table III
p("\n## Table III: BoT-IoT per-flow XGBoost with context, sqrt weighting")
T3 = {}
for pref, mode in [("trail_bot", "trail"), ("mixed_bot", "ahead")]:
    for s in SEEDS:
        for r in jl(f"results/{pref}_s{s}/mixed.json")["results"]:
            if r["class_weight"] != "sqrt":
                continue
            k = (mode, r["features"])
            T3.setdefault(k + (r["task"], "f1"), {})[s] = r["macro_f1"]
            if r["task"] == "category":
                T3.setdefault(k + ("category", "dd"), {})[s] = r.get("DoS->DDoS")
                T3.setdefault(k + ("category", "dd2"), {})[s] = r.get("DDoS->DoS")
ROWS3 = [("trail", "row", "flow only"), ("trail", "slice1", "+ slice, 1 s"), ("trail", "host1", "+ per host, 1 s"),
         ("trail", "all1", "+ slice + host, 1 s"), ("trail", "all10", "+ slice + host, 10 s"),
         ("ahead", "host10", "per host, 10 s, look-ahead")]
for mode, fs, name in ROWS3:
    cf = ci(list(T3[(mode, fs, "category", "f1")].values())); lf = ci(list(T3[(mode, fs, "label", "f1")].values()))
    dd = ci(list(T3[(mode, fs, "category", "dd")].values()))
    put(f"T3/{mode}/{fs}/cat", cf); put(f"T3/{mode}/{fs}/label", lf); put(f"T3/{mode}/{fs}/dd", dd)
    p(f"  {name:<28} cat {fmt(cf)}  label {fmt(lf)}  DoS->DDoS {fmt(dd)}")
p("  paired vs flow only (trailing):")
for mode, fs, name in ROWS3[1:]:
    a = fmtd(T3[(mode, fs, "category", "dd")], T3[("trail", "row", "category", "dd")])
    b = fmtd(T3[(mode, fs, "category", "f1")], T3[("trail", "row", "category", "f1")])
    c = fmtd(T3[(mode, fs, "label", "f1")], T3[("trail", "row", "label", "f1")])
    put(f"T3/{mode}/{fs}/dd-row", a[1])
    p(f"    {name:<28} ΔDoS->DDoS {a[0]}  Δcat {b[0]}  Δlabel {c[0]}")
a = fmtd(T3[("trail", "host1", "category", "dd")], T3[("trail", "all1", "category", "dd")])
p(f"    host1 - all1 DoS->DDoS {a[0]}")
# unweighted single-row vs window, CICIoT2023 (paper sec. VI): from window_cic
W6 = {}
for s in SEEDS:
    j = jl(f"results/window_cic_s{s}/window.json")
    for r in j["results"]:
        key = (r.get("model") or r.get("method"), r.get("W"), r.get("class_weight"), r.get("task"))
        if r.get("DoS->DDoS") is not None:
            W6.setdefault(key, {})[s] = r["DoS->DDoS"]
p("  CICIoT2023 label-pure windows, DoS->DDoS (category):")
for k in sorted(W6, key=str):
    c = ci(list(W6[k].values())); put(f"W6/{k}", c)
    p(f"    {str(k):<44} {fmt(c)}")

# ---------------------------------------------------------------- Table IV
p("\n## Table IV: windows, CICIoT2023, no weighting")
T4 = {}
for s in SEEDS:
    for r in jl(f"results/sslwin_main_s{s}/ssl_window.json")["results"]:
        if r["class_weight"] == "none":
            T4.setdefault(("main", r["task"], r["W"], r["fraction"], r["model"]), {})[s] = r["macro_f1"]
    for r in jl(f"results/sslwin_dropblock_s{s}/ssl_window.json")["results"]:
        if r["class_weight"] == "none":
            T4.setdefault(("drop", r["task"], r["W"], r["fraction"], r["model"]), {})[s] = r["macro_f1"]
cells4 = [("main", "category", 10, fr) for fr in [0.01, 0.1, 1.0]] + [("main", "category", 100, fr) for fr in [0.01, 0.1, 1.0]] + \
         [("main", "label", 100, 1.0), ("drop", "label", 100, 1.0), ("drop", "label", 100, 0.01)]
for c4 in cells4:
    v = {m: T4.get(c4 + (m,), {}) for m in ["xgb", "ft", "scratch", "linear"]}
    p(f"  {c4[0]:<4} {c4[1]:<8} W={c4[2]:<3} {c4[3]:>4.0%}  " + "  ".join(f"{m} {fmt(ci(list(x.values())))}" for m, x in v.items()))
    a = fmtd(v["ft"], v["xgb"]); b = fmtd(v["ft"], v["scratch"]); c = fmtd(v["scratch"], v["xgb"])
    put(f"T4/{c4}/ft-xgb", a[1]); put(f"T4/{c4}/ft-scratch", b[1])
    for m, x in v.items():
        put(f"T4/{c4}/{m}", ci(list(x.values())))
    p(f"        ft-xgb {a[0]}  ft-scratch {b[0]}  scratch-xgb {c[0]}")

# ---------------------------------------------------------------- Table V
p("\n## Table V: benign LOO, CICIoT2023, W=100, binary. Benign R and benR@attR0.99 on the unseen BenignTraffic fold; attack R = fold mean")
BW = [dict(r, seed=s) for s in SEEDS for r in jl(f"results/benign_win_s{s}/benign_window.json")["results"]]
SL = [dict(r, seed=s) for s in SEEDS for r in jl(f"results/sslwin_loo_s{s}/ssl_window.json")["results"]]
AN = [dict(r, seed=s) for s in SEEDS for r in jl(f"results/anomwin_s{s}/anomaly_window.json")["results"] if r["part"] == "A"]


def tab5(rows, **sel):
    rs = [r for r in rows if all(r.get(k) == v for k, v in sel.items())]
    ben, att, b99 = {}, {}, {}
    for s in SEEDS:
        rr = [r for r in rs if r["seed"] == s]
        h = [r for r in rr if r["fold"] == HARD]
        if not h:
            continue
        ben[s] = h[0]["benign_recall"]; b99[s] = h[0].get("benignR@attR0.99")
        att[s] = float(np.mean([r["attack_recall"] for r in rr]))
    return dict(ben=ben, att=att, b99=b99)


M5 = [("single flow (W=1), sqrt", tab5(BW, W=1, model="row", class_weight="sqrt")),
      ("window XGBoost, sqrt", tab5(BW, W=100, model="window", class_weight="sqrt")),
      ("window XGBoost, bal", tab5(BW, W=100, model="window", class_weight="bal")),
      ("SSL ft, sqrt", tab5(SL, model="ft-fold", fraction=1.0, class_weight="sqrt")),
      ("SSL ft, bal", tab5(SL, model="ft-fold", fraction=1.0, class_weight="bal")),
      ("SSL linear, sqrt", tab5(SL, model="linear-fold", fraction=1.0, class_weight="sqrt")),
      ("SSL linear, bal", tab5(SL, model="linear-fold", fraction=1.0, class_weight="bal")),
      ("kNN on aggregates", tab5(AN, model="knn-agg")),
      ("benign-only SSL recon", tab5(AN, model="ssl-recon")),
      ("benign-only SSL kNN", tab5(AN, model="ssl-knn")),
      ("vote, sqrt", tab5(BW, W=100, model="vote", class_weight="sqrt")),
      ("vote, bal", tab5(BW, W=100, model="vote", class_weight="bal")),
      ("vote AND kNN", tab5(AN, model="and:vote[sqrt]+knn-agg"))]
for name, d in M5:
    cb, ca, c9 = ci(list(d["ben"].values())), ci(list(d["att"].values())), ci([x for x in d["b99"].values() if x is not None])
    put(f"T5/{name}/ben", cb); put(f"T5/{name}/att", ca); put(f"T5/{name}/b99", c9)
    p(f"  {name:<24} benR {fmt(cb)}  attR {fmt(ca)}  benR@.99 {fmt(c9)}")
D5 = dict(M5)
p("  paired:")
for a_, b_ in [("vote, sqrt", "window XGBoost, sqrt"), ("vote, sqrt", "SSL ft, sqrt"), ("vote, sqrt", "SSL linear, sqrt"),
               ("vote, bal", "SSL linear, bal"), ("vote, sqrt", "single flow (W=1), sqrt"), ("kNN on aggregates", "vote, sqrt"),
               ("vote AND kNN", "kNN on aggregates"), ("vote, sqrt", "benign-only SSL recon"), ("vote, sqrt", "benign-only SSL kNN")]:
    x, y = D5[a_], D5[b_]
    r1, c1 = fmtd(x["ben"], y["ben"]); r2, c2 = fmtd(x["att"], y["att"])
    b9 = {k: v for k, v in x["b99"].items() if v is not None}; b9y = {k: v for k, v in y["b99"].items() if v is not None}
    r3, c3 = fmtd(b9, b9y) if b9 and b9y else ("-", None)
    put(f"T5d/{a_} - {b_}/ben", c1); put(f"T5d/{a_} - {b_}/att", c2)
    if c3: put(f"T5d/{a_} - {b_}/b99", c3)
    p(f"    {a_} - {b_}: benR {r1}  attR {r2}  benR@.99 {r3}")

# ---------------------------------------------------------------- Table VI
p("\n## Table VI: learned vs hand-made per-destination context, BoT-IoT, sqrt")
T6 = {}
for s in SEEDS:
    for r in jl(f"results/dstctx_s{s}/dstctx.json")["results"]:
        T6.setdefault((r["task"], r["fraction"], r["method"]), {})[s] = r
for t in ["category", "label"]:
    for fr in [0.01, 0.1, 1.0]:
        g = lambda m, k="macro_f1": {s: r[k] for s, r in T6[(t, fr, m)].items()}
        line = "  ".join(f"{m.replace('xgb:', '')} {fmt(ci(list(g(m).values())))}" for m in
                         ["xgb:row", "xgb:row+dst", "xgb:row+all1", "xgb:row+all1+emb", "scratch", "ft"])
        p(f"  {t:<8} {fr:>4.0%}  {line}")
        a = fmtd(g("scratch"), g("xgb:row+dst")); b = fmtd(g("xgb:row+all1+emb"), g("xgb:row+all1")); c = fmtd(g("ft"), g("scratch"))
        put(f"T6/{t}/{fr}/scratch-dst", a[1]); put(f"T6/{t}/{fr}/emb-all", b[1]); put(f"T6/{t}/{fr}/ft-scratch", c[1])
        p(f"        scratch-dst {a[0]}  emb-all {b[0]}  ft-scratch {c[0]}")
    if t == "category":
        for m in ["xgb:row", "xgb:row+dst", "scratch", "ft"]:
            dd = ci([r["DoS->DDoS"] for r in T6[(t, 1.0, m)].values()]); d2 = ci([r["DDoS->DoS"] for r in T6[(t, 1.0, m)].values()])
            put(f"T6/dd/{m}", dd)
            p(f"    100% {m:<12} DoS->DDoS {fmt(dd)}  DDoS->DoS {fmt(d2)}")

json.dump(OUT, open("stats_ci.json", "w"), indent=1, default=float)
LOG.close()

# ================================================================ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.labelcolor": "#191919", "text.color": "#191919", "pdf.fonttype": 42, "font.family": "serif",
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.5})
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
MK = ["o", "s", "^", "D"]
W1 = 3.45  # IEEE column width, inches
os.makedirs("paper", exist_ok=True)


def err(cs):
    m = np.array([c["mean"] for c in cs]); lo = np.array([c["lo"] for c in cs]); hi = np.array([c["hi"] for c in cs])
    return m, np.vstack([m - lo, hi - m])


# Fig 1: label efficiency, category task, flows (Table II) and windows W=100 (Table IV)
# Plotted as the paired difference to XGBoost (same seed, same test rows): the between-seed spread of the
# absolute scores (different held-out captures) would hide differences that are consistent within every seed.
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.85), sharey=True)
fr = [0.01, 0.1, 1.0]
panels = [(axs[0], lambda f, m: T2[("category", f, m)], "xgb[sqrt]",
           [("scarf_ft[sqrt]", "SSL fine-tuned", 1), ("mlp_scratch[sqrt]", "same net, scratch", 2)]),
          (axs[1], lambda f, m: T4[("main", "category", 100, f, m)], "xgb",
           [("ft", "SSL fine-tuned", 1), ("scratch", "same net, scratch", 2), ("linear", "SSL linear probe", 3)])]
for ax, get, ref, series in panels:
    ax.axhline(0, color=C[0], lw=1.2, label="XGBoost (reference)", zorder=1)
    for j, (m, lab, ci_) in enumerate(series):
        cs = []
        for f in fr:
            a, b = get(f, m), get(f, ref)
            cs.append(ci([a[s] - b[s] for s in SEEDS if s in a and s in b]))
        mm, ee = err(cs)
        ax.errorbar(np.array(fr) * (1 + 0.07 * (j - (len(series) - 1) / 2)), mm, yerr=ee, color=C[ci_], marker=MK[ci_], ms=3.3,
                    lw=1.1, capsize=1.5, elinewidth=0.8, label=lab, zorder=3)
for ax, t in zip(axs, ["(a) single flows", "(b) windows, $W{=}100$"]):
    ax.set_xscale("log"); ax.set_xticks(fr); ax.set_xticklabels(["1%", "10%", "100%"]); ax.set_title(t)
    ax.minorticks_off(); ax.set_xlabel("labelled training data"); ax.grid(axis="y")
axs[0].set_ylabel("$\\Delta$ macro-F1 vs XGBoost")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.8)
fig.savefig("paper/fig_label_efficiency.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 2: DoS->DDoS confusion, BoT-IoT (Table III), dots per seed + mean and CI
fig, ax = plt.subplots(figsize=(W1, 1.7))
names = [n for _, _, n in ROWS3][::-1]
for y, (mode, fs, n) in enumerate(ROWS3[::-1]):
    v = T3[(mode, fs, "category", "dd")]; c = ci(list(v.values()))
    col = C[1] if mode == "ahead" else C[0]
    ax.scatter(list(v.values()), [y] * len(v), s=7, color=col, alpha=0.45, lw=0, zorder=2)
    ax.errorbar(c["mean"], y, xerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], fmt="o" if mode == "trail" else "s",
                color=col, ms=4, capsize=2, elinewidth=1, zorder=3)
    ax.text(c["hi"] + 0.006, y, f"{c['mean']:.3f}", va="center", fontsize=6, color="#666666")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.set_xlabel("share of DoS test flows predicted as DDoS"); ax.set_xlim(0, None); ax.grid(axis="x")
ax.axhline(0.5, color="#bbbbbb", lw=0.6, ls=":")
fig.tight_layout(); fig.savefig("paper/fig_dos_ddos.pdf", bbox_inches="tight"); plt.close(fig)

# Fig 3: unseen benign capture, operating points (threshold) and benign R at attack R 0.99
pick = [("single flow (W=1), sqrt", "single flow"), ("window XGBoost, sqrt", "window XGBoost"), ("SSL ft, sqrt", "SSL fine-tuned"),
        ("SSL linear, sqrt", "SSL linear probe"), ("benign-only SSL recon", "benign-only SSL"), ("kNN on aggregates", "benign-only kNN"),
        ("vote, sqrt", "vote over 100 flows")]
groups = {"single flow": 3, "window XGBoost": 0, "SSL fine-tuned": 1, "SSL linear probe": 1, "benign-only SSL": 2,
          "benign-only kNN": 2, "vote over 100 flows": 0}
# full text width (figure*): 7.16 in
GL = {0: "supervised XGBoost", 1: "supervised SSL encoder", 2: "benign-only score", 3: "supervised, one flow"}
OFF = {"benign-only kNN": (5, -1, "left"), "benign-only SSL": (-5, 3, "right"), "vote over 100 flows": (-5, -7, "right"),
       "single flow": (-5, 0, "right"), "SSL linear probe": (-5, 4, "right"), "window XGBoost": (-5, 3, "right"),
       "SSL fine-tuned": (-5, -6, "right")}
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3), gridspec_kw=dict(width_ratios=[1.2, 1]))
ax = axs[0]
for i, (k, lab) in enumerate(pick):
    d = D5[k]; cb, ca = ci(list(d["ben"].values())), ci(list(d["att"].values()))
    col = C[groups[lab]]
    ax.errorbar(ca["mean"], cb["mean"], xerr=[[ca["mean"] - ca["lo"]], [ca["hi"] - ca["mean"]]],
                yerr=[[cb["mean"] - cb["lo"]], [cb["hi"] - cb["mean"]]], fmt=MK[groups[lab]], color=col, ms=4,
                capsize=1.2, elinewidth=0.7, zorder=3)
    dx, dy, ha = OFF[lab]
    ax.annotate(lab, (ca["mean"], cb["mean"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=6.3, color="#191919")
ax.set_xlim(0.92, 1.003)
ax.set_xlabel("attack recall (mean over the four folds)"); ax.set_ylabel("benign recall,\nunseen BenignTraffic")
ax.set_ylim(0, 1.05); ax.grid(True); ax.set_title("(a) at each model's own threshold")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=C[g], marker=MK[g], ls="", ms=4) for g in GL], list(GL.values()), loc="lower center",
           ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
ax = axs[1]
pick2 = [("single flow (W=1), sqrt", "single flow"), ("benign-only SSL recon", "benign-only SSL"), ("SSL ft, sqrt", "SSL fine-tuned"),
         ("SSL linear, sqrt", "SSL linear probe"), ("window XGBoost, sqrt", "window XGBoost"), ("kNN on aggregates", "benign-only kNN"),
         ("vote, sqrt", "vote over 100 flows")]
for y, (k, lab) in enumerate(pick2):
    v = {s: x for s, x in D5[k]["b99"].items() if x is not None}; c = ci(list(v.values())); col = C[groups[lab]]
    ax.scatter(list(v.values()), [y] * len(v), s=6, color=col, alpha=0.45, lw=0, zorder=2)
    ax.errorbar(c["mean"], y, xerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], fmt=MK[groups[lab]], color=col, ms=3.5,
                capsize=1.5, elinewidth=0.8, zorder=3)
    ax.text(c["hi"] + 0.015, y, f"{c['mean']:.2f}", va="center", fontsize=6, color="#666666")
ax.set_yticks(range(len(pick2))); ax.set_yticklabels([l for _, l in pick2])
ax.set_xlim(0, 1); ax.grid(axis="x"); ax.set_xlabel("benign recall, unseen BenignTraffic"); ax.set_title("(b) at attack recall 0.99")
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5); fig.savefig("paper/fig_unseen_benign.pdf", bbox_inches="tight"); plt.close(fig)
print("figures written: paper/fig_label_efficiency.pdf, paper/fig_dos_ddos.pdf, paper/fig_unseen_benign.pdf")
