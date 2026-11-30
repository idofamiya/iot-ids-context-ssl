#!/usr/bin/env python
"""Mean / std / min / max of baselines.py runs over seeds:
    python aggregate.py [--out seed_summary.json] results/run_seed*"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

args = sys.argv[1:]
out_path = "seed_summary.json"
if args[:1] == ["--out"]:
    out_path, args = args[1], args[2:]

METRICS = ("macro_f1", "accuracy", "weighted_f1", "benign_recall", "attack_recall")
vals = defaultdict(lambda: defaultdict(list))
seeds = []
for d in args:
    blob = json.loads((Path(d) / "baselines.json").read_text())
    seeds.append(blob["args"]["seed"])
    folds = blob.get("loo_folds", {})
    for r in blob["results"]:
        fold = r.get("fold")
        model = r["model"] if fold is None else f"{r['model']}@{folds.get(str(fold), {}).get('file', fold)}"
        for m in METRICS:
            if r.get(m) is not None:
                vals[(r["task"], model)][m].append(r[m])

print(f"{len(seeds)} runs, seeds {sorted(seeds)}")
summary = {}
for m in METRICS:
    rows = [(k, np.array(d[m])) for k, d in vals.items() if d.get(m)]
    if not rows:
        continue
    print(f"\n{m}")
    print(f"{'task':<9} {'model':<12} {'mean':>7} {'± std':>7} {'min':>7} {'max':>7}   per-seed")
    for (task, model), a in rows:
        std = a.std(ddof=1) if len(a) > 1 else 0.0
        summary.setdefault(f"{task}/{model}", {})[m] = dict(mean=a.mean(), std=std, min=a.min(), max=a.max(),
                                                            values=a.tolist())
        print(f"{task:<9} {model:<12} {a.mean():>7.4f} {std:>7.4f} {a.min():>7.4f} {a.max():>7.4f}   "
              + " ".join(f"{v:.4f}" for v in a))
Path(out_path).write_text(json.dumps(dict(seeds=seeds, summary=summary), indent=2))
