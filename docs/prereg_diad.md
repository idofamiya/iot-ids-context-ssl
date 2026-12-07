# Pre-registration: CIC IoT-DIAD 2024 (REPORT §6.26, review step 4)

Written 2026-12-04, before any model was trained on this dataset. Seen before writing this: the per-capture host
profiles (`diad_purity.py` → `logs/diad_purity*.log`), the top host pairs of the flood captures (`diad_pairs.py`) and
the share of flows the relabelling rule marks per capture (`diad_pairrule.py`). No model outputs.

## Dataset and why it is used

CIC IoT-DIAD 2024 (Rabbani et al., IEEE IoT Journal 2024), "Anomaly Detection – Flow Based features": 132 CICFlowMeter
CSVs, one per capture, with real timestamps and host addresses (192.168.137.0/24 testbed). Asked for by the reviewer
pass (step 4): a realistic, timestamped DDoS/DoS dataset in which context can be computed the deployable way.

## What the data check found (descriptive, before modelling)

1. The CSV `Label` column is always `NeedManualLabel`; the only label is the capture's file name.
2. Captures are not label-pure. In the high-volume flood captures (DoS SYN/UDP/HTTP, DDoS ACK fragmentation, DDoS
   HTTP) one attacker, or a set of bots, sends 40–98% of the flows. In DDoS ICMP flood / fragmentation, Mirai, web, brute
   force and spoofing captures, the busiest sources are the gateway or the benign captures' main devices: 3–93% of the
   flows (58–93% in most ICMP fragmentation captures) belong to directed host pairs that also occur in the benign
   captures.
3. The 4 benign captures are from 7–8 Oct 2022; attack captures span Jul 2022 – Feb 2023, so capture date is
   confounded with the label.
4. IP addresses do not identify devices across days (.66 is a normal host in the benign captures and the main
   flooder in DoS-HTTP/SYN captures).
5. `DoS-TCP_Flood*` files hold one flow each and no header: dropped.

## Relabelling rule (fixed now; `build_diad.py`)

Clean families: DoS-SYN_Flood (8 captures), DoS-UDP_Flood (15), DoS-HTTP_Flood (2), DDoS-ACK_Fragmentation (13),
DDoS-HTTP_Flood (1). In a clean capture, an *attack pair* is an unordered pair of internal hosts (not the gateway .1,
not broadcast) that carries ≥ 1% of the capture's flows and < 0.5% of the flows of every benign capture. Flows of
attack pairs are attacks; all other flows of the capture are benign ("background"). Benign captures: all flows benign.
On the benign captures the 1% rule alone would flag 0.0–1.1% (one heavy normal pair, .172–.58), which the second
condition removes. It marks 82–99.5% of the flows of the high-volume captures and 39–66% of the low-rate
DoS-UDP_Flood8–16 captures as attacks.

Known limits: a flood between hosts that also talk normally makes their normal flows "attack"; a bot or victim
with < 1% of a capture's flows is "background"; DoS-UDP_Flood16 contains a second heavy random-port pair (.84–.198)
that the rule labels attack.

## Analysis A – held-out captures, past-only context, voting (`diad_window.py`, 5 seeds 42, 1, 2, 3, 4)

As §6.21, with these changes: clean captures only; up to 200,000 sampled flows per attack label and 20,000 benign flows
per capture; held-out attack captures from `baselines.file_split` (`--test-cap 0.3`; whole captures for DoS-SYN,
DoS-UDP, DDoS-ACK; last 20% in time for the two DoS-HTTP captures and the DDoS-HTTP capture), and **all** sampled
flows of the held-out captures are test flows (their background is "bg" benign). Benign folds: leave one of the 4
BenignTraffic captures out ("cap" benign). Nothing of a held-out capture is trained on. Row features: the 77
CICFlowMeter features; context: §6.21 statistics over slice / src / dst groups for D = 1, 10, 60 s with SYN/RST/FIN
shares in place of Zeek conn states. Models as §6.21 (xgb-row, rf-row, xgb-vote, rf-vote, ctx-src10, ctx-all10,
ctx-all60, ens; weighting none / √ / bal).

Hypotheses (primary weighting √; per seed the mean over the 4 folds; a hypothesis holds if the stated comparison holds
for the 5-seed mean and in ≥ 4/5 seeds):

- **HA1** per-flow detection of floods transfers to unseen captures: `xgb-row` attack recall ≥ 0.95 and AUROC (attack vs
  held-out benign capture) ≥ 0.99.
- **HA2** the background of an attack capture is harder than a benign capture: `xgb-row` benign recall on bg <
  benign recall on cap − 0.05.
- **HA3** context helps in mixed traffic: `ctx-all10` benign recall at attack recall 0.99 on bg ≥ `xgb-row` + 0.02.
- **HA4** voting hurts in mixed traffic (as §6.21): `xgb-vote` benign recall on bg < `xgb-row` benign recall on bg.

## Analysis B – does the per-capture label leak through non-attack traffic? (`diad_leak.py`, same 5 seeds)

- **B1**: class 0 = flows of the benign captures; class 1 = background flows of the clean attack captures that touch no
  host of an attack pair. XGBoost (100 rounds, balanced weights) on the 77 features; per seed a random 30% of each
  clean family's captures held out (families with one capture stay in training), and one benign capture per fold.
  Secondary: B1-pib (class 1 restricted to directed pairs seen in benign captures), B1-other (non-clean attack
  captures, pairs seen in benign captures; may contain attack flows).
- **B2**: XGBoost trained on the per-capture label vs on the per-flow label, same captures; share of held-out
  background flows flagged as attack.

Hypotheses:

- **HB1** the capture label is learnable from non-attack traffic: B1 AUROC ≥ 0.75 (5-seed mean, and ≥ 0.75 in ≥ 4/5 seeds).
  0.5 would mean the background of attack captures is indistinguishable from benign captures.
- **HB2** per-capture labels teach a model to flag ordinary traffic: with the per-capture label, ≥ 50% of the held-out
  background flows (no attack host) are flagged as attack (5-seed mean); with the per-flow label ≤ 20%.

Everything else (per-family results, feature importances, B1-pib, B1-other, other weightings) is secondary and
reported as such.
