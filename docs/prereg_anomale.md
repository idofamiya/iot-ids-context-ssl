# Pre-registration: review step 3, Anomal-E under the published protocol and under ours (written 2026-12-03, before the real runs)

Method: Anomal-E (Caville, Lo, Layeghy, Portmann, Knowledge-Based Systems 258:110030, 2022), authors' notebook
github.com/waimorris/Anomal-E @60510826 (Anomal_E_cicids2017.ipynb). Ported to plain PyTorch (`anomale.py`), because DGL
does not install on the server (CentOS 7, glibc 2.17). The port follows the notebook: IP-only nodes, directed multigraph,
ones as node features, one E-GraphSAGE layer (mean of incoming edge features, 128-d), edge embedding W_edge[h_u, h_v]
(256-d), DGI with edge-feature permutation, Adam 1e-3, 4000 full-batch epochs, best-loss weights; detectors IF / HBOS /
PCA / CBLOF with the notebook's grids. The edge layer is computed as W1 h_u + W2 h_v + b (algebraically identical;
max abs difference to the concatenated form checked on random data).

Only smoke runs (100k rows, 300 epochs; 1M rows, 101 epochs, one detector) were looked at before this file was written.

## Datasets and runs
- UNSW-NB15 (closest to the NF-UNSW-NB15-v2 data of the paper; 4 capture files, ~46 hosts) and IoT-23 (IoT; 23
  captures). Same seeded row samples as `baselines.py`; 5 seeds (42, 1, 2, 3, 4). Sample sizes and epochs as in
  `run_anomale.sh` (fixed before the run).
- Two protocols, both on the same rows:
  - **pub**: stratified random 70/30 row split; target encoding of categoricals with the binary label; detector
    hyperparameters and contamination chosen by best macro-F1 on the test set; both directions of each test flow scored.
  - **ours**: file split of `baselines.py` (test cap 0.3); label-free ordinal encoding from training rows; fixed
    detector settings (IF 100 trees, HBOS 10 bins, PCA 10 components, CBLOF 8 clusters, fallback 10/5/3/2 only if it
    raises); each flow scored once.
- Inputs to the same detectors: raw, anomale, untrained (same encoder, initial weights), ctx (mean edge features at u and
  at v, no learning), raw+ctx. Detectors fitted on benign training edges ("benign", the paper's headline) or on all
  training edges ("all"), at most 200k rows. Supervised reference: XGBoost (sqrt weighting) on raw and raw+ctx, ours only.

## Primary metric
AUROC (attack = positive) of the benign-fitted detector, per detector; summary = mean over the four detectors, paired by
seed. Secondary: benign recall at 99% attack recall, attack recall at 99% benign recall, macro-F1 at the 99th percentile
of the benign training scores (ours); best-on-test macro-F1 (pub, for comparison with the paper only).

## Hypotheses (decision rule: mean paired difference and >= 4/5 seeds, per dataset)
- **H1, replication.** Under *pub*, anomale beats raw in best-on-test macro-F1 (the paper's claim). Expected: holds on
  UNSW-NB15.
- **H2, protocol.** The anomale - raw AUROC gain is smaller under *ours* than under *pub*. Expected: holds.
- **H3, context, not representation.** Under *ours*, ctx (no learning) reaches at least the AUROC of anomale minus 0.01.
  Expected: holds.
- **H4, pretraining.** Under *ours*, |anomale - untrained| < 0.01 AUROC. Expected: holds (DGI adds little).
- **H5, supervision.** Supervised XGBoost on raw beats every self-supervised input by > 0.05 AUROC. Expected: holds.

Known risks, stated in advance: on IoT-23 attacks are ~88% of the flows and most attack flows go to unique scanned
IPs, so a benign-fitted anomaly detector may rank attacks as *less* anomalous (AUROC < 0.5) for every input, and the DGI
loss may stay at chance (2 ln 2); this would be reported, not fixed. UNSW-NB15's sttl/dttl shortcut (Section 6.9 of
REPORT.md) is present in every input.
