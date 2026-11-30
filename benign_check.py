"""Which Benign capture files each seed held out, and binary benign-class F1 per seed."""
import csv, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import read_manifest

data = os.path.expanduser("~/datasets/CICIoT2023.parquet")
man = read_manifest(data)
benign = sorted(f for f, m in man.items() if m["folder"] == "Benign_Final")
names = {}
with open(data.replace(".parquet", ".files.csv")) as fh:
    for r in csv.DictReader(fh):
        names[int(r["file_id"])] = r["file"]
print("Benign files:", [(f, names[f], man[f]["rows"]) for f in benign])
for seed in [42, 1, 2, 3, 4]:
    # replicate the file-holdout choice in baselines.file_split for the Benign label
    rng = np.random.default_rng(seed)
    # file_split iterates labels in sorted order; each label consumes rng draws, so replay them
    labels = sorted({m["folder"] for m in man.values()})
    lab_name = lambda folder: "Benign" if folder == "Benign_Final" else folder
    order_labels = sorted(labels, key=lab_name)
    chosen = None
    for folder in order_labels:
        files = sorted(f for f, m in man.items() if m["folder"] == folder)
        if len(files) >= 4:
            order = rng.permutation(files)
            if folder == "Benign_Final":
                target, acc, chosen = 0.2 * sum(man[f]["rows"] for f in files), 0, []
                for f in order[:-1]:
                    if acc >= target:
                        break
                    chosen.append(int(f)); acc += man[f]["rows"]
                break
    rep = open(f"results/final_seed{seed}/report_binary_XGBoost.txt").read()
    f1 = re.search(r"^\s+0\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", rep, re.M)
    print(f"seed {seed:>2}: benign test files {[names[c] for c in chosen]}  benign recall={f1.group(1)} F1={f1.group(2)}")
