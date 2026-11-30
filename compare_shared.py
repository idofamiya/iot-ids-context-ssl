"""Compare shared-v1 feature set vs full meta features (5 seeds, file split): macro-F1 mean ± std and paired delta."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEEDS = [42, 1, 2, 3, 4]
DS = ["UNSW-NB15", "BoT-IoT", "IoT-23", "MQTT-IoT-IDS2020_biflow"]


def scores(run, metric="macro_f1"):
    out = {}
    for r in json.load(open(f"{R}/{run}/baselines.json"))["results"]:
        out[(r["task"], r["model"])] = r.get(metric)
    return out


print("| Dataset | Task | Model | Full features | shared-v1 | Δ mean | Δ per seed (42,1,2,3,4) |")
print("|---|---|---|---|---|---|---|")
for d in DS:
    full = [scores(f"meta_{d}_file_s{s}") for s in SEEDS]
    shr = [scores(f"shared_{d}_s{s}") for s in SEEDS]
    for key in shr[0]:
        a = np.array([f.get(key, np.nan) for f in full], dtype=float)
        b = np.array([x[key] for x in shr], dtype=float)
        dlt = b - a
        print(f"| {d} | {key[0]} | {'RF' if key[1].startswith('Random') else 'XGB'} | {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f} | "
              f"{np.mean(b):.3f} ± {np.std(b, ddof=1):.3f} | {np.mean(dlt):+.3f} | " + " ".join(f"{x:+.3f}" for x in dlt) + " |")
print()
print("benign recall, binary task (full | shared-v1), mean over seeds:")
for d in DS:
    for m in ["RandomForest", "XGBoost"]:
        a = [scores(f"meta_{d}_file_s{s}", "benign_recall").get(("binary", m)) for s in SEEDS]
        b = [scores(f"shared_{d}_s{s}", "benign_recall").get(("binary", m)) for s in SEEDS]
        fa = f"{np.mean(a):.3f}" if all(x is not None for x in a) else "n/a"
        print(f"  {d:26s} {m:12s} {fa} | {np.mean(b):.3f}")
