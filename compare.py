#!/usr/bin/env python
"""Side-by-side table of several baselines.py runs: python compare.py results/a results/b ..."""
import json
import sys
from pathlib import Path

runs = {}
for d in sys.argv[1:]:
    runs[Path(d).name] = {(r["task"], r["model"]): r for r in json.loads((Path(d) / "baselines.json").read_text())["results"]}
names = list(runs)
keys = list(next(iter(runs.values())))
for metric in ["macro_f1", "accuracy"]:
    print(f"\n{metric}")
    print(f"{'task':<9} {'model':<12} " + " ".join(f"{n:>14}" for n in names))
    for k in keys:
        print(f"{k[0]:<9} {k[1]:<12} " + " ".join(
            f"{runs[n][k][metric]:>14.4f}" if k in runs[n] else f"{'-':>14}" for n in names))
