# §6.24 pre-registration (written 2026-11-29 before the full run)

Learned per-destination context on BoT-IoT: `dstctx_ssl.py --set-size 128 --delta 10`, seeds 42, 1, 2, 3, 4,
tasks category (5) and label (11), label fractions 1% / 10% / 100%, √ weighting.

Comparisons are paired per seed (same samples, split and label subsets).

- **C1 – learned context replaces the aggregates:** ft or scratch macro-F1 ≥ xgb:row+dst (hand per-destination aggregates)
  on the category task at 100% labels on ≥ 4/5 seeds.
- **C2 – learned context adds to the aggregates:** xgb:row+all1+emb − xgb:row+all1 ≥ +0.01 macro-F1 on category or label,
  at any label fraction, on ≥ 4/5 seeds.
- **C3 – pretraining helps at few labels:** ft − scratch > 0 at 1% labels on both tasks, ≥ 4/5 seeds.

Secondary: DoS→DDoS / DDoS→DoS, benign recall, and macro-F1 over the file-split labels only (Normal, DoS/DDoS TCP/UDP),
because the 6 other labels sit in < 4 files and get the in-file block split.

Expected: C1 fails or ties (the aggregates are a near-sufficient statistic), C2 fails, C3 holds.
