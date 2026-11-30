"""Compact tables from the capped / benign-loo runs (run on the server in ~/ciciot2023)."""
import json
from pathlib import Path

import numpy as np

SEEDS = [42, 1, 2, 3, 4]
R = Path("results")


def load(prefix, d):
    return [json.loads((R / f"{prefix}_{d}_s{s}" / "baselines.json").read_text()) for s in SEEDS]


def ms(a):
    a = np.array(a, dtype=float)
    return f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"


print("=== benign-loo (binary): per seed mean / min over folds; then 5-seed mean ± std")
for d in ["CICIoT2023", "UNSW-NB15", "IoT-23", "MQTT-IoT-IDS2020_biflow", "MQTT-IoT-IDS2020_uniflow"]:
    blobs = load("loo", d)
    print(f"\n# {d}: folds per seed {[len(b['loo_folds']) for b in blobs]}")
    for model in ("RandomForest", "XGBoost"):
        mf_mean, mf_min, br_mean, br_min, ar_mean = [], [], [], [], []
        per_file = {}
        for b in blobs:
            rs = [r for r in b["results"] if r["model"] == model]
            mf = [r["macro_f1"] for r in rs]; br = [r["benign_recall"] for r in rs]
            mf_mean.append(np.mean(mf)); mf_min.append(np.min(mf))
            br_mean.append(np.mean(br)); br_min.append(np.min(br))
            ar_mean.append(np.mean([r["attack_recall"] for r in rs]))
            for r in rs:
                per_file.setdefault(b["loo_folds"][str(r["fold"])]["file"], []).append(r["benign_recall"])
        print(f"  {model:<12} macroF1 mean {ms(mf_mean)}  min {ms(mf_min)} | benign recall mean {ms(br_mean)}"
              f"  min {ms(br_min)} | attack recall {ms(ar_mean)}")
        print("     benign recall per held-out capture (mean over seeds): " + ", ".join(
            f"{f} {np.mean(v):.3f}" for f, v in sorted(per_file.items(), key=lambda kv: np.mean(kv[1]))))

print("\n=== capped file split (cap 0.3): macro-F1 5-seed mean ± std; test share range; benign recall")
for d in ["CICIoT2023", "UNSW-NB15", "BoT-IoT", "IoT-23", "MQTT-IoT-IDS2020_biflow", "MQTT-IoT-IDS2020_uniflow"]:
    blobs = load("cap", d)
    shares = []
    for b in blobs:
        r0 = b["results"][0]
        shares.append(r0["test_rows"] / (r0["test_rows"] + r0["train_rows"]))
    print(f"\n# {d}: test share {min(shares):.1%}-{max(shares):.1%}")
    for task in ("binary", "category", "label"):
        line = []
        for model in ("RandomForest", "XGBoost"):
            v = [next(r for r in b["results"] if r["task"] == task and r["model"] == model) for b in blobs]
            line.append(f"{model[:3]} {ms([r['macro_f1'] for r in v])} (benignR {ms([r['benign_recall'] for r in v])})")
        print(f"  {task:<9} " + "   ".join(line))
    # how many labels exceeded the cap
    ex = sum("exceeds the cap" in how for b in blobs for how in b["split_plan"].values())
    if ex:
        print(f"  labels where every file exceeded the cap (summed over seeds): {ex}")
