# CICIoT2023 Baselines on Param Shavak — Setup, Evaluation Protocol and Results

_Prepared 2026-11-20 on one 28-core Xeon / Quadro GP100 node. Lab notebook of the study; paths refer to the original working directory `~/ciciot2023` (= the repository root; top-level `*.log` and `seed_summary*.json` are in `summaries/`)._

## Contents
1. [Summary](#1-summary)
2. [Compute environment](#2-compute-environment)
3. [Datasets on the server](#3-datasets-on-the-server)
4. [CICIoT2023 preparation](#4-ciciot2023-preparation)
5. [Evaluation protocol](#5-evaluation-protocol)
6. [Results](#6-results)
7. [Interpretation](#7-interpretation)
8. [Directions for self-supervised learning](#8-directions-for-self-supervised-learning)
9. [How to reproduce](#9-how-to-reproduce)
10. [File index](#10-file-index)
11. [Open issues and next steps](#11-open-issues-and-next-steps)

---

## 1. Summary

- CICIoT2023 (per-attack CSV release, 39 features) was combined into one labelled Parquet file:
  **46,776,697 flows**, 34 labels (33 attacks + Benign) mapped to the paper's 7 attack categories + Benign.
- Random Forest and XGBoost baselines were trained on a 2M-row sample for three tasks: binary,
  8-class category and 34-class label.
- **Leakage checks:** a split by source capture file and the removal of the `IAT` and `Number` features
  each change macro-F1 by ≤ 0.01 → **no single-feature shortcut and little leakage between train and test** in this release.
- **Final protocol** (file split, `IAT` + `Number` dropped, 5 seeds), XGBoost macro-F1:

  | Task | Macro-F1 (mean ± std) |
  |---|---|
  | Binary (2) | 0.914 ± 0.039 |
  | Category (8) | 0.665 ± 0.020 |
  | Label (34) | **0.589 ± 0.010** |

- **Main weaknesses** (the targets for self-supervised learning):
  1. **DoS vs DDoS confusion.** Flows of the same flood type are almost indistinguishable per flow (DoS recall ≈ 0.33).
  2. **Rare classes** (Web, BruteForce, Recon-PingSweep): recall 0.13–0.20.
  3. **Benign traffic from an unseen capture.** When `BenignTraffic.pcap.csv` is held out, benign recall drops to
     **0.63–0.67** (vs ≈ 0.86 otherwise). This causes the large spread in the binary results.
- **Self-supervised learning so far (§6.11–§6.16, 2026-11-25/26):**
  - On single flows, SCARF and VIME pretraining beat a from-scratch network by +0.01–0.03, but **XGBoost wins every cell**
    (34-class: 0.584 vs 0.573). SCARF embeddings added to XGBoost do not help.
  - **√ class weighting** is the best fix for the unseen-benign weakness: XGBoost benign recall 0.76 → 0.92 (binary reference 0.929).
  - **Context fixes DoS vs DDoS:** statistics over 100 neighbouring flows of a capture cut DoS→DDoS errors from 20–39% to ≈ 5%
    (8-class macro-F1 0.74 → 0.91 at equal class balance; upper bound, label-pure windows).
  - Cross-dataset transfer on shared-v1 gives nothing: zero-shot fails, and the targets are either solved with 1% labels or not learnable.
  - **The context gain survives mixed traffic (§6.17, BoT-IoT):** per-flow labels with label-free context from real time slices
    (66% of test flows share a 10 s slice with another label) raise 5-class macro-F1 from 0.88 to **0.97** and cut DoS→DDoS from 17% to 2%,
    with benign recall unchanged (≈ 0.99). The number of distinct sources/ports hitting the same destination host carries the signal.
  - **It is also causal (§6.18):** with past-only trailing windows (t − D, t] the 5-class score is still **0.95** (11-class 0.89–0.91)
    and DoS→DDoS 5%; the fixed bins' look-ahead was worth only ≈ 0.015.
  - **Voting generalises to unseen benign traffic (§6.19):** leaving each benign capture out in turn, mean-probability voting over
    100 per-flow decisions recognises the hard capture `BenignTraffic` at 0.83–0.90 benign recall (single flow: 0.53; window model: 0.36),
    with attack recall 0.97–0.98. Window statistics overfit the three similar benign captures. Recommended: vote for benign vs attack,
    context/window model for the attack type.
  - **SSL on windows does not change this (§6.20, GPU set encoder, 5 seeds):** pretraining (masking + contrastive) beats the same network
    from scratch by +0.02–0.06 at few labels, but ties the window XGBoost at W = 10 and loses at 1% labels at W = 100 (8-class 0.75 vs 0.81).
    The only gain over XGBoost (34-class W = 100, +0.04) is also reached without pretraining. **§6.22:** with the 17 labels that are
    split inside their capture removed, it shrinks to +0.007 (ft, 5/5) / +0.003 (scratch, 3/5). It sits only in the SYN/TCP floods,
    and XGBoost stays ahead at 1% labels (−0.03 to −0.06).
    On the unseen `BenignTraffic` capture no network comes close to voting (best 0.51–0.61 vs 0.81–0.90), and pretraining on the
    target's unlabelled traffic does not help.
  - **Voting needs a qualifier in mixed traffic (§6.21, IoT-23, 20 benign captures left out in turn):** neither per-host voting nor
    past-only host context recognises the hard unseen benign captures (benign recall ≤ 0.02, within-fold AUROC < 0.5). There, 99–100% of
    the "benign" flows are the infected device's own one-packet S0 attempts, the same behaviour as its labelled scan flows. Voting lowers
    benign recall when benign flows share a host with attacks (0.76 → 0.45) and helps only on hosts that are not attacking (0.92 → 0.94).
    Recommendation: vote per host only for hosts that are not themselves compromised.
  - **Benign-only anomaly scores don't replace voting (§6.23, 5 seeds):** Isolation Forest, kNN on window aggregates or flows and a
    benign-only SSL encoder all fall short of voting on the unseen `BenignTraffic` capture (benign recall at 99% attack recall: best
    knn-agg 0.82 vs vote 0.84; SSL 0.42–0.46). With one attack category left out of training they don't beat the window XGBoost either
    (0 / 7 categories; best +0.14 on BruteForce). Useful by-product: flagging a window only when vote and knn-agg agree raises
    `BenignTraffic` benign recall from 0.83 to 0.985 for −0.03 attack recall.
  - **The per-destination counts can't be learned away (§6.24, BoT-IoT, 5 seeds):** a set transformer over the 128 most recent flows to
    the same destination (past 10 s; addresses and ports as equality-only codes) recovers part of the context gain (5-class 0.880 →
    0.915, DoS→DDoS 0.17 → 0.05) but stays behind XGBoost on the hand-made counts on every seed (−0.04 on 5 classes, −0.10 on 11).
    Its embedding adds nothing to the aggregates (|Δ| ≤ 0.007), and SSL pretraining makes it worse on the 5-class task (−0.03 to −0.06,
    0/5). All three pre-registered criteria fail.
  - **A published SSL detector under our protocol (§6.25, Anomal-E, UNSW-NB15 + IoT-23, 5 seeds):** its published gain reproduces under
    its own protocol (best-on-test macro-F1 +0.22 / +0.05 over raw features), but on UNSW-NB15 an untrained encoder and parameter-free
    neighbourhood means match the DGI embedding (AUROC 0.900 / 0.900 vs 0.894), and supervised XGBoost catches 0.976 of attacks at 99%
    benign recall vs ≤ 0.08. On IoT-23 the gain shrinks under the file split (−0.12 AUROC) and every benign-fitted scorer is inverted.
  - **A timestamped DoS/DDoS dataset (§6.26, CIC IoT-DIAD 2024, 5 seeds):** its labels are per capture, and they leak. A per-flow
    model tells ordinary background traffic of attack captures from benign captures at AUROC 0.90, and a model trained on the
    capture label flags 87% of that background (22% of an unseen benign capture); per-flow relabelling (attacker host pairs) brings
    both to ≈ 0. With per-flow labels and whole captures held out, past-only context raises background AUROC (+0.013 to +0.021,
    5/5) and attack recall (0.90 → 0.98 with 60 s), and keeps benign recall at 99% attack recall at 0.82–0.93 on every seed (per-flow
    0.62–0.88); the pre-registered +0.02 margin holds on only 2/5 seeds. Voting costs 0.12 benign recall on hosts that also attack.
  - **Tuned and modern tabular baselines (§6.27, CICIoT2023 single flows, 5 seeds):** the reference XGBoost is not a strawman.
    Optuna-tuned XGBoost / LightGBM / CatBoost (25 trials, whole-file validation) are 0.014–0.031 *below* it in every cell, because the
    search fits the few validation captures (+0.06–0.14 validation macro-F1); even test-selected trials gain ≤ 0.012. FT-Transformer
    lands at the SSL network's level (0.468–0.643), and TabPFN-2 at 1% labels (0.570) beats SCARF but not XGBoost (0.608).
    Against the reference XGBoost, SCARF loses on every seed in every cell (+0.018 to +0.063).

---

## 2. Compute environment

| Item | Value |
|---|---|
| CPU | 2 × Intel Xeon Gold 6132 (28 cores, no hyper-threading) |
| RAM | 92 GB |
| GPU | NVIDIA Quadro GP100 16 GB (+ NVS 315 display card, not usable for ML) |
| NVIDIA driver | **470.256.02 → CUDA ≤ 11.4** (installed 2026-11-27 with the `.run` installer, built with `/usr/bin/gcc` 4.8.5; was 390.157). The NVS 315 (Fermi) is only supported by 390 and is now ignored by the driver; nouveau is blacklisted |
| OS | CentOS 7.3, glibc 2.17, gcc 9.3 |
| Disk | `/` 1.8 TB free, `/home` 6.6 TB free |
| Privileges | `<user>` has **no sudo** |

**Python environments** (miniconda at `~/miniconda3`):

| Env | Python | Contents | GPU |
|---|---|---|---|
| `iot` (**use this**) | 3.10 | torch 2.6.0+cpu, numpy 2.2.6, pandas 2.3.2, scikit-learn 1.7.2, xgboost 3.0.5, lightgbm 3.3.5, imbalanced-learn 0.14.2, pyarrow 20.0.0, matplotlib, seaborn, jupyterlab | CPU only |
| `gpu` (legacy) | 3.6 | torch 1.1.0 (CUDA 9.0), tensorflow 2.6.2, keras 2.6, scikit-learn 0.24 | torch works on the GP100; TF does not |
| `torch` (**GPU**, 2026-11-27) | 3.10 | torch 2.5.1+cu118 (verified on the GP100), numpy, pandas, pyarrow, scikit-learn, xgboost | **GP100 (sm_60)** |
| `tab` (2026-12-04, §6.27) | 3.10 | offline clone of `torch` + catboost 1.2.10, optuna 5.1.0, rtdl_revisiting_models 0.0.2, tabpfn 7.1.1 (TabPFN-2 weights; tabpfn ≥ 8 needs lightgbm ≥ 4.4, which has no glibc-2.17 wheel); `setup_tab_env.sh`, `env/constraints_tab.txt`, `env/pip_freeze_tab.txt` | GP100 |
| `base` | 3.10 | no ML packages | – |

**Access and constraints**
- System `curl` fails on HTTPS (old NSS); **pip/conda HTTPS works**.
- Install packages with `pip install --only-binary=:all: …`: glibc 2.17 is too old for some newer wheels.
- Copying folders from Windows needs `scp -O -r` (legacy protocol) because the server's OpenSSH is old.
- **CPU socket 0 is slow for multithreaded work (found 2026-11-27).** NUMA node 0 = cores 0–13, node 1 = cores 14–27. A 4-thread XGBoost fit
  takes 264 s on cores 0–3 vs 13 s on cores 14–17 (`bench_node.py`); single-thread speed is normal. Until the admin checks it (power cap,
  throttling or a memory fault), pin parallel jobs to node 1 (`taskset -c 14-27`) and run seeds one after another (`run_benign.sh`).
- **GPU:** driver 470 is installed (2026-11-27). Use the `torch` env (CUDA 11.8 wheels run on the 470 driver via CUDA minor-version
  compatibility; torch 2.6+ needs glibc ≥ 2.28 and will not install on CentOS 7). XGBoost GPU builds also need glibc ≥ 2.28, so XGBoost stays on CPU.

---

## 3. Datasets on the server

All copied from `E:\EDUCATION\IoT Datasets` and checked against the source (file count + total bytes).

| Dataset | Path | Contents | Size | Status |
|---|---|---|---|---|
| CICIoT2023 | `~/datasets/CICIoT2023/` | 34 attack folders, 309 CSVs | 8.94 GB | ✓ verified |
| CICIoT2023 (combined) | `~/datasets/CICIoT2023.parquet` + `.files.csv` | 46,776,697 rows, zstd | 0.59 GB | ✓ built |
| UNSW-NB15 | `~/datasets/UNSW-NB15/` | 4 full CSVs, official train/test sets, features, ground truth, description PDF | 0.72 GB | ✓ verified |
| MQTT-IoT-IDS2020 | `~/datasets/MQTT-IoT-IDS2020/` | biflow + uniflow features (normal, MQTT brute-force, scan_A, scan_sU, sparta), unzipped | 0.03 GB zipped | ✓ verified |
| BoT-IoT | `~/datasets/BoT-IoT/` | 74 CSVs + `Entire Dataset.zip` (75 files) | 18.37 GB | ✓ verified |
| IoT-23 | `~/datasets/IoT-23/` | 20 malware + 3 honeypot captures, Zeek `conn.log.labeled` + READMEs (47 files, **no pcaps**) | 47.34 GB | ✓ verified |
| CIC IoT-DIAD 2024 | `~/datasets/CIC-IoT-DIAD-2024/` | "Anomaly Detection – Flow Based features": 132 CICFlowMeter CSVs (one per capture) + checksum file; downloaded 2026-12-04 from the CIC site (registration by the user) | 14.66 GB | ✓ SHA-256 (all 133 files, desktop = server) |

Excluded on purpose: IoT-23 pcaps (62 GB, still on E:), saved web pages, a duplicate
`conn.log - Copy.labeled`, and the UNSW zip that duplicates its CSVs.
`IoT-23/.../CTU-IoT-Malware-Capture-1-1/bro/processedData.csv` is not part of the original release.

### 3.1 Prepared Parquet files (`~/datasets/`)

Built by `build_datasets.py` (`build_parquet.py` for CICIoT2023) and checked by `check_parquet.py`: each file's row count
matches its metadata and its list of source files.
Every file has the label columns **`label`, `category`, `is_attack`, `file_id`** and a `<name>.files.csv` list of source files.
The four new datasets also have a **`<name>.meta.json`** listing `feature_columns`, `categorical_columns`, `id_columns`,
class counts and data-quality notes.
**Drop the `id_columns` (IPs, ports, timestamps, MACs, sequence numbers) before training.** They let models memorise the testbed.

| File | Rows | Size | Numeric features | Labels | Benign share |
|---|---:|---:|---:|---|---:|
| `CICIoT2023.parquet` | 46,776,697 | 0.59 GB | 39 | 34 labels / 8 categories | 2.35% |
| `UNSW-NB15.parquet` | 2,540,047 | 0.13 GB | 38 | 10 (Normal + 9 attacks) | 87.4% |
| `UNSW-NB15_trainset.parquet` | 82,332 | 4 MB | 39 | 10 | 44.9% |
| `UNSW-NB15_testset.parquet` | 175,341 | 9 MB | 39 | 10 | 31.9% |
| `BoT-IoT.parquet` | 71,370,443 | 1.17 GB | 15 | 11 labels / 5 categories | **0.013%** |
| `IoT-23.parquet` | 325,309,946 | 3.03 GB | 8 | 16 labels / 7 categories | 9.5% |
| `MQTT-IoT-IDS2020_biflow.parquet` | 259,379 | 7 MB | 26 | 5 labels / 3 categories | 72.6% |
| `MQTT-IoT-IDS2020_uniflow.parquet` | 495,525 | 9 MB | 13 | 5 labels / 3 categories | 75.9% |
| `CIC-IoT-DIAD-2024.parquet` (`build_diad.py`, §6.26) | 27,809,999 | 1.89 GB | 77 | per-capture label (127 captures) + per-flow `is_attack` for 39 clean captures | 4.5% (`is_attack` 0; non-clean captures keep their capture label) |

**Label definitions and class counts**

- **UNSW-NB15:** `label` = `category` = cleaned `attack_cat`: whitespace stripped, blank → Normal, `Backdoors` → `Backdoor`.
  The raw files contain spelling variants such as `" Fuzzers "` and `"Fuzzers"`.

  | Class | Rows |
  |---|---:|
  | Normal | 2,218,764 |
  | Generic | 215,481 |
  | Exploits | 44,525 |
  | Fuzzers | 24,246 |
  | DoS | 16,353 |
  | Reconnaissance | 13,987 |
  | Analysis | 2,677 |
  | Backdoor | 2,329 |
  | Shellcode | 1,511 |
  | Worms | 174 |

  The 321,283 attack rows match the official count, and `Label` agrees with `attack_cat` on every row.
  Hex ports (`0x000b`) are converted to integers, and a BOM at the start of `UNSW-NB15_1.csv` is stripped.
  The official train/test sets are kept as separate files. Note: `sttl`/`ct_state_ttl` are reported in the literature as
  near-perfect separators in UNSW-NB15. Run an ablation on them, as was done for IAT in CICIoT2023.
- **BoT-IoT:** `label` = `category_subcategory`, `category` = original category, `is_attack` = original `attack`.

  | Category | Labels (rows) |
  |---|---|
  | DDoS | TCP 19,547,603 · UDP 18,965,106 · HTTP 19,771 |
  | DoS | UDP 18,659,562 · TCP 12,315,997 · HTTP 29,706 |
  | Reconnaissance | Service_Scan 1,463,364 · OS_Fingerprint 358,275 |
  | Theft | Keylogging 1,469 · Data_Exfiltration 118 |
  | Normal | 9,472 |

  Files `_24` and `_30` are missing (not on E: either), so there are 71.37M rows instead of the published 73.37M.
  `UNSW_test1.csv` (1M rows, reduced columns, unknown provenance) and `Entire Dataset.zip` (duplicates files 61–65, 71–74)
  are excluded. With only 0.013% benign rows, the binary task is nearly meaningless; use the multi-class labels.
  `stime`, `ltime`, `seq` and `pkSeqID` are id columns (known to leak).
- **IoT-23:** `label` = Zeek `detailed-label` (`-` → Benign/Malicious). `category` groups the labels as shown below.
  `is_attack` = (`label` field == Malicious; the source uses inconsistent case, e.g. benign/Benign).

  | Category | Labels (rows) |
  |---|---|
  | PortScan | PartOfAHorizontalPortScan 213,852,924 · PartOfAHorizontalPortScan-Attack 5 |
  | Okiru | Okiru 60,990,708 · Okiru-Attack 3 |
  | Benign | 30,860,691 |
  | DDoS | 19,538,713 |
  | C&C | C&C-HeartBeat 33,673 · C&C 21,995 · C&C-PartOfAHorizontalPortScan 888 · C&C-HeartBeat-Attack 834 · C&C-FileDownload 53 · C&C-Torii 30 · C&C-HeartBeat-FileDownload 11 · C&C-Mirai 2 |
  | Attack | 9,398 |
  | FileDownload | 18 |

  The 8 numeric features are duration, orig/resp bytes, missed_bytes, orig/resp pkts and orig/resp IP bytes. Categorical:
  proto, service, conn_state, history, local_orig, local_resp, tunnel_parents. The Zeek `uid` column is dropped
  (`--keep-uid` keeps it). With so few numeric features, `history` and `conn_state` carry much of the signal.
  The 3 largest captures (39-1, 43-1, 33-1) make up ~60% of all rows. Use `file_id` (= capture) for splits.
- **MQTT-IoT-IDS2020:** labels come from the file name for flows with `is_attack=1`; flows with `is_attack=0` are Normal.
  The attack captures contain much normal traffic (e.g. 77,202 of 91,318 flows in `biflow_sparta.csv`).

  | Category | Labels |
  |---|---|
  | Benign | Normal |
  | Scan | Scan_A, Scan_sU |
  | BruteForce | MQTT_BruteForce, Sparta_SSH_BruteForce |

**Feature spaces differ.** CICIoT2023 uses CICFlowMeter-style window features, UNSW-NB15 and BoT-IoT use Argus,
IoT-23 uses Zeek conn logs, and MQTT uses its own flow statistics. Cross-dataset work needs either a shared subset
(packets, bytes, duration, protocol, rates) or per-dataset encoders with a shared embedding space.

---

## 4. CICIoT2023 preparation

**Script:** `build_parquet.py`, which writes `~/datasets/CICIoT2023.parquet`.

| Column | Meaning |
|---|---|
| 39 features | float32 (`--float64` available) |
| `label` | 34 classes: folder name (`Benign_Final` → `Benign`) |
| `category` | 8 classes: Benign + DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai |
| `is_attack` | 0 benign / 1 attack |
| `file_id` | source CSV → `CICIoT2023.files.csv` manifest |

**Category mapping** (matches the paper's counts): DDoS 12 · DoS 4 · Recon 5 (incl. VulnerabilityScan) ·
Web 6 (SqlInjection, CommandInjection, XSS, Backdoor_Malware, Uploading_Attack, BrowserHijacking) ·
BruteForce 1 · Spoofing 2 (MITM-ArpSpoofing, DNS_Spoofing) · Mirai 3.

**Features (39):** Header_Length, Protocol Type, Time_To_Live, Rate, fin/syn/rst/psh/ack/ece/cwr_flag_number,
ack/syn/fin/rst_count, HTTP, HTTPS, DNS, Telnet, SMTP, SSH, IRC, TCP, UDP, DHCP, ARP, ICMP, IGMP, IPv, LLC,
Tot sum, Min, Max, AVG, Std, Tot size, IAT, Number, Variance.
> This differs from the paper's 46-feature version: it lacks e.g. `flow_duration`, `Srate`, `Magnitue`, `Radius`, `Covariance`, `Weight`.
> Results are therefore **not directly comparable** to the paper's ~99% figures.

**Data quality**
- 3 truncated last rows (no trailing newline) in `DoS-UDP_Flood7/8/9.pcap.csv`. They are present in the source on E: too, and are skipped and logged.
- Non-finite values: `Rate` 1,037 · `Std` 702 · `Variance` 702. Kept in Parquet and converted to NaN for training.

**Class distribution**

| Category | Rows | Share |
|---|---:|---:|
| DDoS | 33,984,450 | 72.65% |
| DoS | 7,845,117 | 16.77% |
| Mirai | 2,634,054 | 5.63% |
| Benign | 1,098,191 | 2.35% |
| Recon | 690,534 | 1.48% |
| Spoofing | 486,458 | 1.04% |
| Web | 24,829 | 0.05% |
| BruteForce | 13,064 | 0.03% |

Smallest labels: Uploading_Attack 1,252 · Recon-PingSweep 2,262 · Backdoor_Malware 3,218 · XSS 3,846.

**Source files per label:** 15 labels have only **1** CSV (all Web, BruteForce, Recon-*, VulnerabilityScan,
DNS_Spoofing, DDoS-HTTP_Flood, DDoS-SlowLoris), 2 labels have 2 (DoS-HTTP_Flood, MITM-ArpSpoofing),
Benign has 4, and the rest have 8–29.

---

## 5. Evaluation protocol

**Script:** `baselines.py`

- **Sample:** uniform random 2,000,000 rows (keeps the natural imbalance), selected by `--seed`.
- **Models:**

  | Model | Settings |
  |---|---|
  | Random Forest | 100 trees, NaN-aware |
  | XGBoost | 100 rounds, depth 8, lr 0.1, `hist` |

  Both use all 28 cores.
- **Tasks:** binary (`is_attack`), category (8), label (34).
- **Splits:**
  - `random`: stratified 80/20 row split (optimistic).
  - `file` (**recommended**): decided per label and shared by all tasks.

    | Label group | How test rows are chosen |
    |---|---|
    | ≥ 4 source files (19 labels) | Whole files held out until ≈ 20% of that label's rows are in test |
    | < 4 files (15 labels, mostly the rare classes) | Contiguous block split: the last 20% of each file (capture order) goes to test |

  Rare-class scores are therefore still somewhat optimistic: their train and test rows come from the same capture.
  - `--test-cap C` (added 2026-11-21): a held-out file may not push a label's test share above C. It stops big captures
    from inflating the test share, but it also keeps them out of test (§6.8).
  - `benign-loo` (added 2026-11-21): leave one benign capture out, for false-alarm rates on unseen normal traffic (§6.7).
- **Feature ablation:** `--drop IAT,Number`.
- **Metrics:** macro-F1 (primary), accuracy, weighted-F1, per-class reports.

---

## 6. Results

### 6.1 Initial baselines (random split, all features, seed 42)

| Task | Model | Accuracy | Macro-F1 | Weighted-F1 | Fit (s) |
|---|---|---:|---:|---:|---:|
| Binary | RF | 0.9925 | 0.9195 | 0.9926 | 12 |
| Binary | XGB | 0.9926 | 0.9208 | 0.9926 | 3 |
| Category | RF | 0.8453 | 0.6661 | 0.8395 | 22 |
| Category | XGB | 0.8574 | 0.6765 | 0.8358 | 16 |
| Label | RF | 0.7858 | 0.6016 | 0.7829 | 25 |
| Label | XGB | 0.7881 | 0.6018 | 0.7740 | 70 |

Per-class (XGB, category): DoS recall 0.33 (mostly predicted as DDoS), Web recall 0.13, BruteForce recall 0.20,
Mirai F1 0.998. Per-class (XGB, label): DoS-SYN/TCP and DDoS-SYN floods have F1 0.36–0.47.

### 6.2 Leakage and feature ablation (seed 42, macro-F1)

| Task | Model | random, all | random, −IAT | file, all | file, −IAT | file, −Number | **file, −IAT −Number** |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | RF | 0.9195 | 0.9166 | 0.9428 | 0.9387 | 0.9423 | **0.9390** |
| Binary | XGB | 0.9208 | 0.9208 | 0.9444 | 0.9436 | 0.9425 | **0.9418** |
| Category | RF | 0.6661 | 0.6587 | 0.6704 | 0.6652 | 0.6662 | **0.6617** |
| Category | XGB | 0.6765 | 0.6729 | 0.6870 | 0.6860 | 0.6815 | **0.6843** |
| Label | RF | 0.6016 | 0.5959 | 0.5974 | 0.5895 | 0.5957 | **0.5884** |
| Label | XGB | 0.6018 | 0.6011 | 0.5917 | 0.5927 | 0.5894 | **0.5914** |

Accuracy for the 34-class task: 0.786–0.788 (random split) → 0.748–0.760 (file split); all other accuracy changes are ≤ 0.017.

`Number` accounted for ≈ 0.9 of XGBoost's binary gain, but removing it costs ≤ 0.006 macro-F1. The model switches to
`syn_count` and `Header_Length`, so `Number` was redundant with them rather than a shortcut.

### 6.3 Final protocol over 5 seeds (file split, −IAT −Number; seeds 42, 1, 2, 3, 4)

| Task | Model | Macro-F1 mean ± std [min–max] | Accuracy mean ± std | Weighted-F1 mean ± std |
|---|---|---|---|---|
| Binary | RF | 0.910 ± 0.041 [0.856–0.940] | 0.988 ± 0.004 | 0.987 ± 0.005 |
| Binary | XGB | **0.914 ± 0.039** [0.860–0.943] | **0.989 ± 0.004** | 0.988 ± 0.005 |
| Category | RF | 0.648 ± 0.025 [0.616–0.670] | 0.819 ± 0.008 | 0.808 ± 0.011 |
| Category | XGB | **0.665 ± 0.020** [0.645–0.686] | **0.836 ± 0.013** | 0.807 ± 0.021 |
| Label | RF | 0.583 ± 0.007 [0.573–0.591] | 0.747 ± 0.008 | 0.741 ± 0.009 |
| Label | XGB | **0.589 ± 0.010** [0.576–0.601] | **0.762 ± 0.010** | 0.742 ± 0.007 |

Per-seed macro-F1 (order: 42, 1, 2, 3, 4):

| Task | RF | XGB |
|---|---|---|
| Binary | 0.9390 0.8557 0.9387 0.9398 0.8751 | 0.9418 0.8603 0.9393 0.9432 0.8830 |
| Category | 0.6617 0.6267 0.6661 0.6704 0.6157 | 0.6843 0.6472 0.6634 0.6864 0.6446 |
| Label | 0.5884 0.5799 0.5804 0.5912 0.5726 | 0.5914 0.5841 0.5917 0.6009 0.5755 |

### 6.4 Why the binary spread is so large: the held-out Benign capture

| Seeds | Benign files in test | Benign recall (XGB) | Benign F1 |
|---|---|---:|---:|
| 42, 2, 3 | BenignTraffic2 + BenignTraffic3 | 0.86–0.87 | 0.88–0.89 |
| 1 | **BenignTraffic** | **0.63** | 0.73 |
| 4 | BenignTraffic3 + **BenignTraffic** | **0.67** | 0.77 |

The largest benign capture (`BenignTraffic.pcap.csv`, 362k rows) is poorly recognised when it is not seen in training.
In that case about a third of its normal flows are flagged as attacks, which would mean many false alarms in deployment.

### 6.5 Other datasets: first file-split baselines (added 2026-11-21, seed 42, all meta features, no ablation)

`baselines.py --data ~/datasets/<name>.parquet --split file` (meta file picked up automatically, 2M-row sample).
Macro-F1:

| Dataset | Test share | Binary RF / XGB | Category RF / XGB | Label RF / XGB |
|---|---:|---|---|---|
| UNSW-NB15 (full, 4 files) | 34.2% | 0.984 / 0.981 | 0.469 / 0.479 (10) | = category |
| BoT-IoT | 22.1% | 0.974 / 0.946 | 0.776 / 0.746 (5) | 0.577 / 0.597 (11) |
| IoT-23 | 27.1% | 0.522 / 0.497 | 0.299 / 0.292 (6) | 0.273 / 0.189 (10) |
| MQTT-IoT-IDS2020 biflow | 35.2% | 0.990 / 0.989 | 0.986 / 0.985 (3) | 0.983 / 0.982 (5) |
| MQTT-IoT-IDS2020 uniflow | 35.9% | 0.992 / 0.991 | 0.990 / 0.987 (3) | 0.988 / 0.986 (5) |

Notes:
- **Regression check:** CICIoT2023 seed 42 with the new script reproduces `file_noIAT_noNumber` exactly
  (481,065 test rows, same scores to 4 decimals). Old script kept as `baselines_v1.py`.
- **IoT-23 does not generalise across captures:** benign recall 0.09, DDoS and Okiru recall 0 on held-out captures.
  A random split is only partly better (RF binary 0.70, category 0.47), so with ids removed the 8 Zeek numeric features
  + categoricals are weak. Published ~0.99 scores on IoT-23 usually keep IPs, ports or timestamps.
- **Test share > 20%** on UNSW-NB15 and MQTT: the dominant Normal class lives in only 4–5 files, so holding out one whole
  file overshoots. For UNSW `Generic`, 3 of 4 files went to test.
- **BoT-IoT binary** rests on ≈ 265 sampled Normal rows. Use the multi-class tasks.
- `sttl`/`ct_state_ttl` ablation on UNSW-NB15: see §6.9.

### 6.6 Other datasets over 5 seeds (file split, all meta features; seeds 42, 1, 2, 3, 4)

Runs: `results/meta_<dataset>_file_s<seed>`; statistics: `seed_summary_<dataset>.json`, `seeds_meta_summary.log`.
Macro-F1 mean ± std:

| Dataset | Binary RF | Binary XGB | Category RF | Category XGB | Label RF | Label XGB | Test share (5 seeds) |
|---|---|---|---|---|---|---|---|
| UNSW-NB15 | 0.977 ± 0.012 | 0.975 ± 0.012 | 0.456 ± 0.025 | 0.474 ± 0.035 | = category | = category | 27–46% |
| BoT-IoT | 0.965 ± 0.014 | 0.945 ± 0.033 | **0.770 ± 0.047** | 0.717 ± 0.026 | 0.623 ± 0.032 | **0.633 ± 0.032** | 22% |
| IoT-23 | 0.476 ± 0.033 | 0.468 ± 0.022 | 0.354 ± 0.061 | 0.349 ± 0.065 | **0.292 ± 0.044** | 0.240 ± 0.051 | 26–49% |
| MQTT biflow | 0.990 ± 0.000 | 0.989 ± 0.000 | 0.985 ± 0.000 | 0.985 ± 0.000 | 0.983 ± 0.000 | 0.982 ± 0.000 | 35–38% |
| MQTT uniflow | 0.992 ± 0.000 | 0.991 ± 0.000 | 0.990 ± 0.000 | 0.987 ± 0.000 | 0.988 ± 0.000 | 0.986 ± 0.000 | 36–38% |

Notes:
- **RF ≈ XGB** everywhere except BoT-IoT category (RF +0.05) and IoT-23 label (RF +0.05). Both gaps are about one std.
- **MQTT's std of ≈ 0 does not mean the result is robust.** The whole dataset is used (no sampling), and with 5 files the
  Normal holdout can only take 2 distinct values. In effect there are 2 splits, not 5. The near-perfect scores come from
  attacks being block-split within their single capture, so train and test rows come from the same session.
- **The test share varies a lot on IoT-23 (up to 49%) and UNSW-NB15 (up to 46%).** Whole-file holdout of big captures
  overshoots 20%. A cap, or choosing files by size, would make seeds more comparable.
- **IoT-23 stays the hardest dataset** (binary ≈ 0.47) for every seed. It is the clearest test of cross-capture generalisation.

### 6.7 Leave-one-benign-capture-out (added 2026-11-21; `--split benign-loo --tasks binary --test-cap 0.3`, 5 seeds)

Attack rows use the capped file split. In each fold, **all** benign rows of one capture are in test and all other
benign rows are in train. A capture becomes a fold if it has ≥ 1,000 sampled benign rows (`--loo-min-rows`).
Runs: `results/loo_<d>_s<seed>`, summary `seeds_loo_summary.log`, table script `show_capped.py`.
XGBoost, except the IoT-23 row, which shows RF (better there). RF is otherwise within 0.03 of XGBoost, except for MQTT
uniflow worst-fold benign recall (RF 0.923):

| Dataset | Folds | Macro-F1 mean / worst fold | Benign recall mean / worst fold | Worst held-out capture | Attack recall |
|---|---:|---|---|---|---:|
| CICIoT2023 (−IAT −Number) | 4 | 0.911 / 0.861 | 0.836 / **0.627** | `BenignTraffic.pcap.csv` | 0.996 |
| UNSW-NB15 | 4 | 0.976 / 0.968 | 0.993 / 0.989 | `UNSW-NB15_3.csv` | 0.965 |
| IoT-23 (RF) | 4 | 0.507 / 0.430 | 0.250 / **0.000** | `CTU-IoT-Malware-Capture-43-1` | 0.965 |
| MQTT biflow | 5 | 0.975 / 0.941 | 0.987 / 0.936 | `biflow_mqtt_bruteforce.csv` | 0.967 |
| MQTT uniflow | 5 | 0.982 / 0.965 | 0.999 / 0.996 | `uniflow_mqtt_bruteforce.csv` | 0.971 |

Std over seeds is ≤ 0.006 for all of these, except IoT-23 XGBoost benign recall (± 0.095).

- **BoT-IoT is not included:** its 9,472 Normal rows are spread over 53 files, about 5 per file in a 2M sample, so no capture qualifies as a fold.
- **CICIoT2023:** confirms §6.4 under a clean protocol. Unseen `BenignTraffic` gets 0.60–0.63 benign recall,
  so about 37–40% of its normal flows raise false alarms. The other three captures get 0.87–0.93.
- **IoT-23:** normal traffic from an unseen capture is almost always called an attack. Benign recall is 0.000 for 43-1,
  0.01 for 33-1, 0.02 for 35-1 and 0.80–0.97 for 1-1. Each capture's normal traffic is its own device's traffic. IoT-23 is
  therefore the clearest test of whether self-supervised learning can model "normal" beyond the devices seen in training.
- **UNSW-NB15 and MQTT are easy here.** All their files come from one testbed with the same normal traffic.

### 6.8 File split with test-share cap 0.3 (5 seeds, all tasks)

Runs: `results/cap_<d>_s<seed>`, summary `seeds_cap_summary.log`. Macro-F1 mean ± std (RF / XGB):

| Dataset | Test share | Binary | Category | Label |
|---|---|---|---|---|
| CICIoT2023 (−IAT −Number) | 23–24% | 0.912 ± 0.013 / 0.912 ± 0.014 | 0.664 ± 0.007 / 0.676 ± 0.013 | 0.585 ± 0.006 / 0.592 ± 0.006 |
| UNSW-NB15 | 16–29% (was 27–46%) | 0.976 ± 0.008 / 0.977 ± 0.008 | 0.478 ± 0.016 / 0.441 ± 0.087 | = category |
| BoT-IoT | 22% | 0.947 ± 0.017 / 0.909 ± 0.028 | 0.764 ± 0.042 / 0.722 ± 0.023 | 0.618 ± 0.029 / 0.635 ± 0.032 |
| IoT-23 | 23–28% (was 26–49%) | 0.536 ± 0.085 / 0.499 ± 0.034 | 0.342 ± 0.072 / 0.315 ± 0.045 | 0.281 ± 0.081 / 0.227 ± 0.036 |
| MQTT biflow | 9–15% (was 35–38%) | 0.981 ± 0.006 / 0.981 ± 0.006 | 0.980 ± 0.004 / 0.979 ± 0.004 | 0.979 ± 0.002 / 0.979 ± 0.002 |
| MQTT uniflow | 8–15% (was 36–38%) | 0.986 ± 0.005 / 0.987 ± 0.003 | 0.985 ± 0.003 / 0.984 ± 0.002 | 0.985 ± 0.002 / 0.986 ± 0.001 |

- **The cap keeps the test share near or below 30%.** On MQTT it now undershoots, because the two big Normal files (41% and 46%)
  can never be held out and only the small ones are.
- **Caveat: the cap keeps the biggest captures out of test.** On CICIoT2023, `BenignTraffic` (33% of benign)
  can no longer be held out. That is why capped binary std drops from 0.039 to 0.014 while the mean barely moves.
  **Read capped file-split results together with benign-loo (§6.7),** which tests every big benign capture.
- **CICIoT2023 with the cap stays within one std of §6.3** on all tasks. The uncapped 5-seed numbers remain the reference.
- UNSW-NB15 category XGB has a large std (± 0.087) because one seed is low. Check this before relying on it.

### 6.9 UNSW-NB15 TTL feature ablation (added 2026-11-25; uncapped file split as in §6.6, 5 seeds)

`sttl` (source TTL), `dttl` (destination TTL) and `ct_state_ttl` (a count derived from state and TTL) are often reported
as shortcut features in UNSW-NB15, because attack and normal traffic in the testbed carry different TTL values.
Each variant reruns `baselines.py --data ~/datasets/UNSW-NB15.parquet --split file --drop <cols>` on the same seeds,
and therefore on the same file splits, as the §6.6 baseline.
Runs: `results/unsw_<variant>_s<seed>`, summary `seeds_unsw_ttl_summary.log`, `seed_summary_unsw_<variant>.json`.
Macro-F1 mean ± std (5 seeds):

| Dropped | Binary RF | Binary XGB | Category RF | Category XGB | Δ category XGB vs base (per seed: 42, 1, 2, 3, 4) |
|---|---|---|---|---|---|
| — (base, §6.6) | 0.977 ± 0.012 | 0.975 ± 0.012 | 0.456 ± 0.025 | 0.474 ± 0.035 | — |
| `sttl` | 0.977 ± 0.012 | 0.976 ± 0.012 | 0.435 ± 0.028 | 0.457 ± 0.039 | −0.010 −0.009 −0.027 −0.014 −0.023 (mean −0.017) |
| `ct_state_ttl` | 0.978 ± 0.012 | 0.975 ± 0.012 | 0.459 ± 0.019 | 0.473 ± 0.038 | +0.003 −0.004 −0.006 −0.000 +0.004 (mean −0.001) |
| `sttl`, `ct_state_ttl` | 0.977 ± 0.011 | 0.976 ± 0.013 | 0.440 ± 0.025 | 0.463 ± 0.037 | −0.006 −0.008 −0.018 −0.009 −0.011 (mean −0.011) |
| `sttl`, `dttl`, `ct_state_ttl` | 0.977 ± 0.012 | 0.975 ± 0.013 | 0.440 ± 0.025 | 0.461 ± 0.038 | −0.008 −0.006 −0.023 −0.010 −0.015 (mean −0.013) |

Label = category for UNSW-NB15. Benign recall stays at 0.990–0.991 (binary XGB) in every variant.

- **No TTL shortcut under the file split.** Binary macro-F1 and benign recall do not move (|Δ| ≤ 0.001). The category score
  loses at most 0.02, so the category task's low macro-F1 (≈ 0.46) is caused by classes that are hard to separate, not hidden by a leak.
- **`sttl` carries a small but consistent signal.** Removing it lowers category macro-F1 on every seed, for both models
  (RF mean −0.021, XGB −0.017). The drop is smaller than the seed std, but it is systematic. The data cannot tell
  whether this is real attack behaviour or a testbed TTL artefact shared across the 4 files.
- **`ct_state_ttl` is redundant** given `sttl` (Δ ≈ 0). `dttl` adds nothing beyond the other two.
- **Recommendation:** keep the full feature set as the UNSW-NB15 reference (§6.6). For cross-dataset work, drop all TTL
  features, because TTL depends on each testbed's network topology and does not transfer. The cost is about 0.013 category macro-F1.
- Run history: the `noTTL` variant was interrupted on 2026-11-21 when the server went down, and it was rerun on 2026-11-25 with
  `run_unsw_nottl.sh`. BoT-IoT needs no matching ablation, because `stime`/`seq` are already id columns in its meta file.

### 6.10 Shared cross-dataset feature set "shared-v1" (added 2026-11-25; 5 seeds, file split as in §6.6)

**Choice.** Twelve numeric features plus one categorical, defined the same way for the four *flow* datasets.
Built by `build_shared.py` into `~/datasets/shared/<name>.parquet` + `.meta.json`. Row order, row groups,
labels and `file_id` are copied unchanged, so splits and seeds are identical to the full-feature runs.

| Shared feature | UNSW-NB15 (Argus) | BoT-IoT (Argus) | IoT-23 (Zeek) | MQTT biflow |
|---|---|---|---|---|
| `dur` (s) | `dur` | `dur` | `duration` (missing → 0) | **approx.** max(`fwd_mean_iat`·(fwd−1), `bwd_mean_iat`·(bwd−1)) |
| `src_pkts` / `dst_pkts` | `Spkts` / `Dpkts` | `spkts` / `dpkts` | `orig_pkts` / `resp_pkts` | `fwd_num_pkts` / `bwd_num_pkts` |
| `src_bytes` / `dst_bytes` (IP-level) | `sbytes` / `dbytes` | `sbytes` / `dbytes` | `orig_ip_bytes` / `resp_ip_bytes` | `fwd_num_bytes` / `bwd_num_bytes` |
| `proto` ∈ {tcp, udp, icmp, other} | `proto` | `proto` | `proto` | `proto` 6 / 17 |

Derived from these: `tot_pkts`, `tot_bytes`, `src_mean_pkt_len`, `dst_mean_pkt_len` (0 without reply packets),
`pkt_rate`, `byte_rate` (0 if `dur` = 0), `dst_pkt_share`.
Unit check (`units.py`, 2026-11-25): bytes are IP-level in all four datasets (TCP min bytes/packet 40–60).
For IoT-23 that means `orig_ip_bytes`, not the payload-only `orig_bytes`. Durations are in seconds.

**Left out, and why:**
- **CICIoT2023.** Its 39 features are statistics over windows of packets (`Tot sum`, `AVG`, flag counts, protocol indicators).
  It has no flow direction, duration or per-flow byte totals, so no feature maps one-to-one. Cross-dataset work that includes it
  needs per-dataset encoders (§8).
- **MQTT uniflow:** no reverse direction (biflow carries the same traffic).
- **Connection state:** Argus codes (`FIN`/`CON`/`INT`…) and Zeek codes (`S0`/`SF`/`REJ`…) don't map cleanly, and MQTT has none.
- **TTL:** depends on the testbed (§6.9). **Ports, IPs, timestamps:** ids.
- **IAT / packet-length statistics:** only MQTT (and CICIoT2023) have them. BoT-IoT's `mean`/`stddev`/`min`/`max` are
  durations of aggregated records, not packet lengths.

**Cost within each dataset** (`compare_shared.py`, `compare_shared.log`). Macro-F1 mean ± std over 5 seeds; Δ is paired per seed:

| Dataset | Task | Full RF / XGB | shared-v1 RF / XGB | Δ RF / XGB |
|---|---|---|---|---|
| UNSW-NB15 | binary | 0.977 / 0.975 | 0.980 / 0.979 | +0.002 / +0.004 |
| UNSW-NB15 | category | 0.456 ± 0.025 / 0.473 ± 0.035 | **0.495 ± 0.008** / 0.473 ± 0.010 | **+0.039** / −0.001 |
| BoT-IoT | binary | 0.965 / 0.945 | 0.954 / 0.961 | −0.011 / +0.016 |
| BoT-IoT | category | 0.770 / 0.717 | 0.781 / 0.744 | +0.011 / +0.028 |
| BoT-IoT | label | 0.623 / 0.633 | 0.602 / 0.617 | −0.021 / −0.016 |
| IoT-23 | binary | 0.476 / 0.468 | 0.475 / 0.472 | −0.001 / +0.004 |
| IoT-23 | category | 0.354 / 0.349 | 0.343 / 0.342 | −0.011 / −0.008 |
| IoT-23 | label | 0.292 / 0.240 | 0.285 / 0.256 | −0.007 / +0.016 |
| MQTT biflow | all | 0.982–0.990 | 0.981–0.990 | ≤ ±0.001 |

- **shared-v1 costs almost nothing.** Every change is within about one seed std. The largest loss is BoT-IoT label (−0.02, seeds disagree).
  Using 13 features instead of 41 (UNSW-NB15), 18 (BoT-IoT), 15 (IoT-23) or 27 (MQTT) keeps the per-flow signal,
  which sits mostly in packet and byte counts per direction and in duration.
- **UNSW-NB15 RF category improves** (+0.039, all 5 seeds positive) and its seed std drops from 0.025 to 0.008. The full
  feature set lets RF fit capture-specific features (TTL, `ct_*` counters) that don't carry over to held-out files.
- Benign recall (binary) with shared-v1: UNSW-NB15 0.993, BoT-IoT 0.84–0.87, IoT-23 0.01–0.02, MQTT 1.000.
  IoT-23 stays unsolved, as it was with full features.

**Cross-dataset shift** (`shared_dist.py`, `shared_dist.log`). Benign rows, median [q10–q90]:

| Feature | UNSW-NB15 | BoT-IoT | IoT-23 | MQTT biflow |
|---|---|---|---|---|
| `dur` (s) | 0.020 [0–1.06] | 5.04 [0.007–60.4] | 0 [0–3.1] | 0.002 [0.001–0.005] |
| `src_pkts` / `dst_pkts` | 14 / 18 | 2 / 0 | 1 / 0 | 7 / 5 (almost constant) |
| `src_bytes` / `dst_bytes` | 1,680 / 2,480 | 176 / 0 | 40 / 0 | 445 / 272 |
| `src_mean_pkt_len` | 73 | 88 | 40 | 66 |
| `pkt_rate` (/s) | 3,460 | 9.3 | 0 | 5,380 |
| tcp / udp / icmp / other % | 65 / 34 / 0 / 1 | 18 / 76 / 0 / 6 | 98 / 2 / 0 / 0 | 92 / 8 / 0 / 0 |

- **"Benign" is different traffic in each dataset.** UNSW-NB15 has two-way sessions. BoT-IoT has long Argus records, mostly UDP.
  IoT-23 has one-packet unanswered TCP attempts, which look like the scans and explain its ≈ 0 benign recall.
  MQTT is close to a single repeated session pattern.
- The shared names therefore line up the *features*, not the *distributions*. Per-dataset scaling (e.g. log1p, then
  per-dataset standardisation) is required, and zero-shot transfer of a supervised classifier should be expected to fail.
  That makes cross-dataset transfer a real test for self-supervised representations (§8).
- BoT-IoT's Argus records cover up to ~60 s windows and IoT-23 uses Zeek timeouts, so `dur` and `pkt_rate` also differ
  because of how each tool cuts traffic into flows. MQTT `dur` is a lower-bound approximation.

### 6.11 First self-supervised run: SCARF on single flows, CICIoT2023 (added 2026-11-25; final protocol, 5 seeds)

`scarf.py` reuses `load_sample` / `file_split` from `baselines.py`, so rows and splits are identical to §6.3.
XGBoost at 100% labels reproduces `final_seed*` exactly (seed 42: 0.9418 / 0.6843 / 0.5914).
- **Preprocessing** (fitted on training rows): signed log1p → standardise → clip ±10.
- **SCARF** (Bahri et al., 2022): 4×256 MLP encoder (BatchNorm, ReLU), projection 256→128, corruption rate 0.6
  (values drawn from the feature's empirical marginal), InfoNCE τ = 1, batch 1024, Adam 1e-3, 20 epochs over the
  **≈ 1.52M training rows only, labels unused** (≈ 15 min on 28 CPU cores). Final loss 6.361–6.362 on all seeds
  (ln 1024 = 6.93).
- **Evaluation:** labels subsampled per class (1% / 10% / 100%, ≥ 10 rows per class), same subset for every method.
  Linear probes: 3,000 Adam steps. Fine-tuning and from-scratch training: 4,000 steps, capped at 30 epochs of the
  subset. No early stopping. Runs: `results/scarf_cic_s<seed>`, summary `seeds_scarf_cic_summary.log`
  (`aggregate_scarf.py`), runner `run_scarf.sh`.

Macro-F1 mean ± std (5 seeds):

| Task | Labels | SCARF linear | raw linear | SCARF fine-tuned | MLP from scratch | XGBoost |
|---|---:|---|---|---|---|---|
| Binary | 1% | 0.841 ± 0.044 | 0.855 ± 0.047 | 0.866 ± 0.036 | 0.847 ± 0.044 | **0.892 ± 0.033** |
| Binary | 10% | 0.828 ± 0.043 | 0.845 ± 0.042 | 0.893 ± 0.040 | 0.892 ± 0.043 | **0.907 ± 0.041** |
| Binary | 100% | 0.830 ± 0.069 | 0.852 ± 0.042 | 0.904 ± 0.030 | 0.898 ± 0.034 | **0.914 ± 0.039** |
| Category | 1% | 0.494 ± 0.022 | 0.505 ± 0.012 | 0.539 ± 0.014 | 0.526 ± 0.012 | **0.581 ± 0.018** |
| Category | 10% | 0.528 ± 0.015 | 0.507 ± 0.015 | 0.599 ± 0.041 | 0.596 ± 0.033 | **0.634 ± 0.025** |
| Category | 100% | 0.535 ± 0.027 | 0.498 ± 0.015 | 0.608 ± 0.025 | 0.592 ± 0.033 | **0.665 ± 0.020** |
| Label | 1% | 0.476 ± 0.008 | 0.459 ± 0.004 | 0.479 ± 0.006 | 0.460 ± 0.009 | **0.520 ± 0.012** |
| Label | 10% | 0.491 ± 0.013 | 0.458 ± 0.009 | 0.543 ± 0.015 | 0.500 ± 0.016 | **0.562 ± 0.016** |
| Label | 100% | 0.502 ± 0.012 | 0.462 ± 0.007 | 0.525 ± 0.009 | 0.520 ± 0.013 | **0.589 ± 0.010** |

Paired Δ macro-F1, mean over seeds [seeds won / 5]:

| Task | Labels | SCARF linear − raw linear | SCARF fine-tuned − from scratch | SCARF fine-tuned − XGBoost |
|---|---:|---|---|---|
| Binary | 1% / 10% / 100% | −0.013 [3] / −0.017 [2] / −0.022 [2] | **+0.019 [5]** / +0.001 [3] / +0.006 [4] | −0.027 [0] / −0.014 [0] / −0.009 [1] |
| Category | 1% / 10% / 100% | −0.011 [2] / **+0.021 [5]** / **+0.038 [5]** | **+0.013 [5]** / +0.002 [3] / **+0.016 [5]** | −0.042 [0] / −0.035 [0] / −0.057 [0] |
| Label | 1% / 10% / 100% | **+0.017 [5]** / **+0.032 [5]** / **+0.040 [5]** | **+0.019 [5]** / **+0.044 [5]** / +0.005 [3] | −0.041 [0] / −0.019 [0] / −0.064 [0] |

Benign recall (binary, mean over seeds): SCARF linear 0.54–0.61, raw linear 0.60–0.65, SCARF fine-tuned 0.66–0.76,
from scratch 0.61–0.74, XGBoost **0.72–0.78**. Spread over seeds is ± 0.09–0.19, driven by whether `BenignTraffic` is held out (§6.4).

- **XGBoost wins every cell.** SCARF fine-tuned beats it in 1 of 45 seed × cell comparisons. With 1% of labels
  (≈ 15k rows), XGBoost still scores 0.520 on the 34-class task, above every neural method trained on 100% of labels.
- **Pretraining does help the network.** Fine-tuned beats from-scratch in every cell on average, on 5/5 seeds in 5 of 9 cells.
  The gain is largest with few labels (+0.013 to +0.019 at 1%; +0.044 for the 34-class task at 10%).
  The frozen SCARF embedding is a better linear feature space than the raw features for the multi-class tasks (+0.02 to +0.04, 5/5 seeds),
  but not for binary.
- **The weakness is the supervised network, not the pretraining.** At 100% labels, the from-scratch MLP trails XGBoost by
  0.07 on the 34-class task. Part of this is the training budget: the 4,000-step cap means 100% labels gets only ≈ 2.7 epochs,
  which is why SCARF fine-tuned at 10% (0.543) beats 100% (0.525) on the 34-class task. There is also no class weighting.
- **No progress on the benign-capture weakness.** SCARF does not raise benign recall on an unseen benign capture.
  The embedding learned from the training captures inherits their notion of "normal".
- **Next, in order:**
  1. Train the neural models fairly: epochs instead of a step cap, a learning-rate schedule, class-balanced loss.
  2. Feed SCARF embeddings plus raw features to XGBoost.
  3. Move to window-based models, which are needed for DoS vs DDoS (§7).
  4. Run SCARF on shared-v1 for cross-dataset transfer (§6.10).

### 6.12 Step 1: fairer neural training, class weighting, validation-based selection (added 2026-11-25; 5 seeds)

`scarf.py` v2 (v1 kept as `scarf_v1.py`). Test rows are identical to §6.3 / §6.11.
- **Validation set:** a second file split (`--val-size 0.15`, seed + 1000) inside the training rows. Classifiers learn from the
  remaining ≈ 1.24M "fit" rows. At 1% / 10% labels the validation labels are subsampled to the same fraction.
- **Neural training:** AdamW (wd 1e-4), 5% linear warmup + cosine decay, budget 15 epochs (clipped to 4,000–25,000 steps).
- **Class weighting:** every method runs with `none` and `sqrt` (cross-entropy / sample weights ∝ 1/√class frequency, mean 1).
- **XGBoost:** up to 1,000 rounds, early stopping (30) on the same validation set.
- **Encoders reused:** the v1 SCARF encoders of each seed (`--encoder`), so pretraining is unchanged.

Two variants were run:
- **(a) Early stopping + selection** (`run_scarf2.sh` → `results/scarf2_cic_s<seed>`): best validation checkpoint, patience 8 of 40
  evaluations, class weighting chosen on validation. Summaries `seeds_scarf2_cic_summary.log`, `seeds_scarf2_cic_variants.log`.
- **(b) Fixed budget** (`run_scarf2_fixed.sh`, `--patience 0` → `results/scarf2fix_cic_s<seed>`): neural methods only, final weights,
  both weightings reported, no selection. Summary `seeds_scarf2fix_cic_summary.log`. Paired tables in `compare_scarf2.py` → `compare_scarf2.log`.

**(a) Validation-based selection does not work on CICIoT2023.**
- 18 of 34 labels, including `Benign`, occur in only 1–2 training files. Their validation rows therefore come from inside the same
  captures as their training rows (block split), so validation is much easier than test.
  Example: from-scratch MLP on the 34-class task at 1%: validation 0.61, test 0.39.
- As a result, early stopping fires at 0.4–3 epochs, and for multi-class tasks the validation set picks `none` in 131/150 cases (binary: `sqrt` in 73/75),
  although `sqrt` is equal or better on test in most of them.
- Neural multi-class scores fall far below v1 (e.g. SCARF fine-tuned, 34-class task at 10%: 0.358 vs 0.543).
- **Conclusion: on CICIoT2023, report fixed training budgets, not validation-selected checkpoints.** Validation is only reliable
  for labels present in ≥ 4 training files.

**(b) Fixed budget, macro-F1 mean ± std** (XGBoost = early stopping on the same fit/validation rows, from run (a)):

| Task | Labels | SCARF fine-tuned none / sqrt | MLP scratch none / sqrt | SCARF linear none | raw linear none | XGBoost none / sqrt |
|---|---:|---|---|---|---|---|
| Binary | 1% | 0.859 / 0.863 | 0.848 / 0.850 | 0.854 | 0.832 | 0.884 / **0.915** |
| Binary | 10% | 0.892 / 0.914 | 0.886 / 0.910 | 0.866 | 0.838 | 0.903 / **0.925** |
| Binary | 100% | 0.904 / 0.923 | 0.903 / 0.922 | 0.871 | 0.854 | 0.910 / **0.929** |
| Category | 1% | 0.525 / 0.544 | 0.517 / 0.528 | 0.505 | 0.503 | 0.585 / **0.608** |
| Category | 10% | 0.584 / 0.605 | 0.589 / 0.587 | 0.546 | 0.493 | 0.620 / **0.640** |
| Category | 100% | 0.632 / 0.641 | 0.633 / 0.638 | 0.570 | 0.520 | 0.661 / **0.680** |
| Label | 1% | 0.484 / 0.488 | 0.470 / 0.467 | 0.476 | 0.461 | **0.517** / 0.515 |
| Label | 10% | 0.545 / 0.542 | 0.524 / 0.521 | 0.515 | 0.461 | 0.560 / **0.561** |
| Label | 100% | 0.573 / 0.567 | 0.559 / 0.551 | 0.528 | 0.476 | **0.584** / **0.584** |

Paired Δ macro-F1, mean [seeds won / 5]:

| Comparison | Binary 1 / 10 / 100% | Category 1 / 10 / 100% | Label 1 / 10 / 100% |
|---|---|---|---|
| SCARF ft − scratch (sqrt) | +0.012 [5] / +0.004 [5] / +0.001 [4] | +0.016 [5] / +0.018 [5] / +0.004 [4] | +0.021 [5] / +0.021 [5] / +0.016 [5] |
| SCARF ft − scratch (none) | +0.011 [5] / +0.006 [5] / +0.001 [4] | +0.008 [4] / −0.005 [1] / −0.000 [3] | +0.014 [5] / +0.021 [5] / +0.014 [5] |
| SCARF linear − raw linear (none) | +0.023 [5] / +0.028 [5] / +0.016 [5] | +0.003 [2] / +0.053 [5] / +0.050 [5] | +0.015 [5] / +0.053 [5] / +0.052 [5] |
| SCARF ft (none) − XGBoost (none) | −0.025 [0] / −0.011 [0] / −0.006 [0] | −0.060 [0] / −0.036 [0] / −0.029 [0] | −0.033 [0] / −0.014 [0] / −0.012 [0] |
| fixed budget − v1, SCARF ft (none) | −0.007 / −0.001 / +0.000 | −0.014 / −0.015 / **+0.025 [5]** | +0.004 / +0.002 / **+0.048 [5]** |

- **Longer training closes most of the gap to XGBoost at 100% labels.** SCARF fine-tuned on the 34-class task rises from 0.525 (v1)
  to **0.573**, against XGBoost's 0.584 (gap 0.064 → 0.012). On the 8-class task it rises from 0.608 to 0.632–0.641 (gap 0.057 → 0.029).
  The v1 step cap was the main reason for the neural deficit. XGBoost still wins every cell on every seed.
- **The pretraining benefit is now clean and consistent.** SCARF fine-tuned beats the from-scratch network on 5/5 seeds in 7 of 9 cells
  (sqrt). The gain is +0.012 to +0.021 with 1–10% labels and shrinks with 100% labels (except on the 34-class task, +0.016).
  The frozen SCARF embedding beats raw features for a linear classifier by up to +0.053 (5/5 seeds in 8 of 9 cells).
- ~~The fixed budget overtrains at 1%~~ **Corrected in §6.13:** a pure 15-epoch budget at 1% labels is *worse* for the multi-class
  tasks (34-class SCARF ft 0.388 vs 0.484). The 4,000-step floor (≈ 330 epochs of ≈ 12k rows) is kept as the default.
- **Class weighting is the strongest lever for the benign-capture weakness** (binary, 100% labels):

  | | XGBoost none → sqrt | SCARF ft none → sqrt | raw linear sqrt | SCARF linear sqrt |
  |---|---|---|---|---|
  | Benign recall, mean of 5 seeds | 0.760 → **0.916** | 0.748 → 0.900 | 0.930 | 0.932 |
  | Seed 1 (`BenignTraffic` held out): benign / attack recall | 0.603 / 0.997 → **0.793 / 0.994** | 0.593 / 0.997 → 0.772 / 0.993 | 0.838 / 0.987 | 0.853 / 0.989 |
  | Macro-F1, mean | 0.910 → **0.929** | 0.904 → 0.923 | 0.897 | 0.908 |

  √-weighting moves the decision boundary towards benign. Benign is ≈ 2% of rows, so false alarms on the unseen capture fall by
  about half while attack recall drops by ≈ 0.3–0.5 points. Linear models trade further (benign 0.93, attack 0.98–0.99).
  **XGBoost + sqrt (binary macro-F1 0.929 ± 0.021) is the new binary reference.** This is a threshold trade-off, not a
  better representation, so report benign and attack recall together.

### 6.13 Step 2: training budget at few labels, and SCARF embeddings as XGBoost features (added 2026-11-25; 5 seeds)

`scarf.py` v3 (v2 kept as `scarf_v2.py`), `run_scarf3.sh`, tables from `compare_scarf3.py` → `compare_scarf3.log`.
Same test rows, fit rows and v1 encoders as §6.12.

**(a) Training budget at 1% / 10% labels** (fixed budget, no early stopping, final weights). Three budgets, all 15 epochs with a floor:
pure 15 epochs (`--min-steps 0`, `results/scarf3ep_cic_s*`), ≥ 1,000 steps (`scarf3m1k_cic_s*`), ≥ 4,000 steps (§6.12, `scarf2fix_cic_s*`).
At 1% labels these are 15 / 83 / 333 epochs; at 10% they are 15 / 15 / 33 epochs. Macro-F1, mean of 5 seeds:

| Model | Budget | Binary 1% | Binary 10% | Category 1% | Category 10% | Label 1% | Label 10% |
|---|---|---|---|---|---|---|---|
| SCARF ft none | 15 ep / ≥1k / ≥4k | 0.857 / **0.864** / 0.859 | 0.896 / 0.896 / 0.892 | 0.496 / **0.539** / 0.525 | 0.558 / 0.558 / **0.584** | 0.388 / 0.481 / **0.484** | 0.513 / 0.513 / **0.545** |
| SCARF ft sqrt | 15 ep / ≥1k / ≥4k | **0.900** / 0.876 / 0.863 | **0.918** / **0.918** / 0.914 | **0.553** / 0.551 / 0.544 | **0.609** / **0.609** / 0.605 | 0.460 / 0.479 / **0.488** | 0.531 / 0.531 / **0.542** |
| MLP scratch none | 15 ep / ≥1k / ≥4k | 0.856 / 0.853 / 0.848 | 0.886 / 0.886 / 0.886 | 0.513 / 0.525 / 0.517 | 0.575 / 0.575 / 0.589 | 0.431 / 0.465 / 0.470 | 0.506 / 0.506 / 0.524 |
| MLP scratch sqrt | 15 ep / ≥1k / ≥4k | 0.894 / 0.866 / 0.850 | 0.912 / 0.912 / 0.910 | 0.541 / 0.537 / 0.528 | 0.600 / 0.600 / 0.587 | 0.461 / 0.464 / 0.467 | 0.505 / 0.505 / 0.521 |
| XGBoost (100 rounds) | none / sqrt | 0.884 / 0.912 | 0.904 / 0.925 | 0.583 / 0.608 | 0.621 / 0.640 | 0.516 / 0.515 | 0.558 / 0.560 |

- **The §6.12 "overtraining at 1%" hypothesis is wrong for multi-class tasks.** At 1% labels the 34-class task needs the long budget
  (SCARF ft none: 0.388 at 15 epochs vs 0.484 at ≥ 4k steps). Only **binary + sqrt** prefers the short budget (0.900 vs 0.863),
  probably because the up-weighted benign rows (≈ 120 at 1%) are memorised with long training.
- No budget wins everywhere, and the differences between ≥ 1k and ≥ 4k are mostly ≤ 0.015. Choosing a budget per cell would be
  selection on test, so **the ≥ 4,000-step floor (§6.12) stays the default.** The budget changes neural scores by up to 0.1 at 1% labels,
  so few-label neural numbers must always state their budget.
- **The SCARF pretraining gain holds at the default budget:** scarf_ft − scratch (sqrt, ≥ 4k) is +0.004 to +0.021, 5/5 seeds in all 6 cells.
  At 15 epochs it is mixed (none: −0.043 on the 34-class task at 1%), i.e. the pretrained encoder needs enough fine-tuning steps.
- XGBoost still wins every few-label multi-class cell. Only binary 1% with sqrt is close (SCARF ft 0.900 at 15 epochs vs XGB 0.912).

**(b) SCARF embeddings as XGBoost features** (`results/scarf3xgb_cic_s*`). XGBoost with a fixed 100 rounds (as `baselines.py`, no
validation), on raw features (37), raw + 256-d SCARF embedding (`xgb_scarf`, 293) or the embedding only (`xgb_emb`, 256):

| Input | Binary 1 / 10 / 100% | Category 1 / 10 / 100% | Label 1 / 10 / 100% |
|---|---|---|---|
| raw, none | 0.884 / 0.904 / 0.909 | 0.583 / 0.621 / 0.659 | **0.516** / 0.558 / **0.582** |
| raw, sqrt | **0.912** / **0.925** / **0.928** | **0.608** / **0.640** / **0.681** | 0.515 / **0.560** / 0.580 |
| raw + SCARF, none | 0.869 / 0.894 / 0.908 | 0.574 / 0.615 / 0.649 | 0.509 / 0.554 / 0.579 |
| raw + SCARF, sqrt | 0.899 / 0.923 / **0.928** | 0.590 / 0.636 / 0.676 | 0.511 / 0.558 / 0.581 |
| SCARF only, none | 0.841 / 0.868 / 0.883 | 0.512 / 0.545 / 0.583 | 0.479 / 0.521 / 0.548 |
| SCARF only, sqrt | 0.878 / 0.907 / 0.916 | 0.530 / 0.573 / 0.617 | 0.479 / 0.528 / 0.550 |

- **Adding SCARF embeddings never helps XGBoost:** paired Δ vs raw is −0.001 to −0.018 (wins on ≤ 2/5 seeds in every cell).
  Embeddings alone lose 0.01–0.08. The trees already exploit the raw features; the 256 dense embedding columns mostly dilute
  the column sampling and cost 10–15× the training time (34-class, 100%: 205 s → 2,620 s per fit).
- Benign recall is not improved either (binary 100%, sqrt: raw 0.916, raw + SCARF 0.910; seed 1: 0.789 vs 0.780).
- With fixed 100 rounds XGBoost reproduces the early-stopped scores of §6.12 within 0.004, so §6.12's XGBoost column stands.
- **Conclusion:** on single CICIoT2023 flows the SCARF representation adds nothing a tree model cannot already extract. SSL value
  here is limited to the neural models (+0.01–0.02 over scratch). Context beyond one flow (§6.15) is the more promising lever.

### 6.14 Step 3: masked-feature pretraining (VIME-style) vs SCARF (added 2026-11-25; 5 seeds)

`scarf.py --ssl vime` (`run_vime.sh` → `results/vime_cic_s<seed>`; tables `compare_vime.py` → `compare_vime.log`).
- **Pretext task (Yoon et al., 2020):** corrupt 30% of the feature groups with values drawn from the empirical marginal (as SCARF), then
  predict which groups were corrupted (BCE) and reconstruct the clean row (MSE, weight 2).
- Same encoder (4 × 256 MLP + BatchNorm), 20 epochs on all training rows, batch 1024. Downstream as in §6.12 (b):
  fixed budget 15 epochs, ≥ 4,000 steps, final weights, both class weightings.
- Pretraining takes 346 s per seed, against ≈ 900 s for SCARF (no pairwise similarity matrix).

Macro-F1, mean ± std (SCARF / scratch / raw linear from §6.12 (b), XGBoost fixed 100 rounds from §6.13):

| Model | Binary 1 / 10 / 100% | Category 1 / 10 / 100% | Label 1 / 10 / 100% |
|---|---|---|---|
| VIME ft, none | 0.858 / 0.893 / 0.904 | 0.532 / 0.594 / 0.635 | 0.491 / 0.549 / 0.572 |
| SCARF ft, none | 0.859 / 0.892 / 0.904 | 0.525 / 0.584 / 0.632 | 0.484 / 0.545 / 0.573 |
| MLP scratch, none | 0.848 / 0.886 / 0.903 | 0.517 / 0.589 / 0.633 | 0.470 / 0.524 / 0.559 |
| VIME ft, sqrt | 0.863 / 0.914 / 0.923 | 0.549 / 0.605 / 0.643 | 0.494 / 0.540 / 0.565 |
| SCARF ft, sqrt | 0.863 / 0.914 / 0.923 | 0.544 / 0.605 / 0.641 | 0.488 / 0.542 / 0.567 |
| VIME linear, none | 0.859 / 0.876 / 0.884 | 0.520 / 0.562 / 0.585 | 0.467 / 0.510 / 0.537 |
| SCARF linear, none | 0.854 / 0.866 / 0.871 | 0.505 / 0.546 / 0.570 | 0.476 / 0.515 / 0.528 |
| raw linear, none | 0.832 / 0.838 / 0.854 | 0.503 / 0.493 / 0.520 | 0.461 / 0.461 / 0.476 |
| XGBoost, none / sqrt (100%) | 0.909 / **0.928** | 0.659 / **0.681** | **0.582** / 0.580 |

Paired Δ, mean [seeds won / 5]:

| Comparison | Binary 1 / 10 / 100% | Category 1 / 10 / 100% | Label 1 / 10 / 100% |
|---|---|---|---|
| VIME ft − SCARF ft (none) | −0.001 [2] / +0.001 [4] / +0.000 [3] | +0.007 [5] / +0.010 [5] / +0.003 [4] | +0.008 [5] / +0.004 [4] / −0.000 [3] |
| VIME ft − SCARF ft (sqrt) | −0.000 [2] / −0.000 [2] / +0.000 [3] | +0.005 [4] / −0.000 [3] / +0.001 [4] | +0.005 [4] / −0.002 [3] / −0.002 [1] |
| VIME ft − scratch (sqrt) | +0.012 [5] / +0.004 [5] / +0.001 [5] | +0.021 [5] / +0.018 [5] / +0.005 [4] | +0.026 [5] / +0.019 [4] / +0.013 [5] |
| VIME linear − SCARF linear (none) | +0.005 [3] / +0.011 [5] / +0.013 [5] | +0.015 [4] / +0.015 [5] / +0.015 [5] | −0.009 [1] / −0.005 [1] / +0.009 [4] |
| VIME linear − raw linear (none) | +0.028 [5] / +0.039 [5] / +0.030 [5] | +0.018 [5] / +0.069 [5] / +0.065 [5] | +0.007 [4] / +0.049 [5] / +0.061 [5] |

- **Fine-tuned, VIME and SCARF are tied** (|Δ| ≤ 0.01 everywhere; VIME slightly ahead on the 8-class task without weighting).
  Both beat from-scratch by the same +0.01–0.03 at few labels. The choice of pretext task matters much less than the training budget.
- **Frozen, the VIME embedding is better on the 8-class task** (+0.015, 5/5 seeds at 10/100%) and about equal on the 34-class task.
- Benign recall is unchanged (binary 100%, sqrt: VIME 0.899, SCARF 0.900, scratch 0.902; seed 1 ≈ 0.77 for all three).
- XGBoost still wins every cell. VIME is the cheaper default for further single-flow work (2.5× faster pretraining, same accuracy).

### 6.15 Step 4: multi-flow window models for DoS vs DDoS (added 2026-11-26; CICIoT2023, 5 seeds)

`window.py`, `run_window.sh` → `results/window_cic_s<seed>`; tables `aggregate_window.py` → `compare_window.log`.
- **Window:** W consecutive rows of one capture file (W = 1, 10, 100). Windows never cross files and are label-pure.
  The Parquet holds one row group per capture, but rows are **not time-ordered** (IAT is not monotonic). A window is therefore a
  group of neighbouring flows of one capture, not a time slice.
- **Sampling:** up to 10,000 windows per label (all if fewer), so every W has a similar class balance. Seed 42: 67k / 57k / 39k test windows
  for W = 1 / 10 / 100. Because of this cap, absolute scores are **not comparable with §6.3** (different class balance); compare within the table.
- **Split:** `baselines.file_split` on the windows (window start = row position), i.e. whole files held out, block split for labels in < 4 files.
- **Models** (XGBoost, fixed 100 rounds, none / sqrt weighting):
  - `window`: features = per-feature mean / std / min / max over the W rows (4 × 37).
  - `vote`: a per-row XGBoost trained on 10 random rows of every training window, applied to every row of a test window.
    The window label is the argmax of the mean row probability, i.e. independent single-flow decisions, then aggregated.
  - `row`: the same per-row model scored on one row per window (= W = 1 behaviour at this class balance).

Macro-F1, mean ± std of 5 seeds [benign recall]; DoS→DDoS = share of DoS test windows predicted DDoS (8-class task):

| W | Model | Binary (sqrt) | Category none / sqrt | Label none / sqrt | DoS→DDoS none / sqrt | DDoS→DoS none / sqrt |
|---|---|---|---|---|---|---|
| 1 | row | 0.807 [0.67] | 0.724 / 0.742 | 0.617 / 0.625 | 0.393 / 0.203 | 0.099 / 0.178 |
| 10 | vote | 0.884 [0.83] | 0.739 / 0.821 | 0.676 / 0.697 | 0.378 / 0.167 | 0.036 / 0.139 |
| 10 | window | 0.879 [0.77] | **0.867** / 0.862 | 0.741 / **0.747** | 0.152 / 0.103 | 0.058 / 0.076 |
| 100 | vote | **0.942** [**0.94**] | 0.748 / 0.796 | 0.670 / 0.685 | 0.397 / 0.207 | 0.022 / 0.153 |
| 100 | window | 0.912 ± 0.099 [0.78] | **0.906** / **0.909** | **0.782** / **0.782** | **0.060** / **0.047** | **0.028** / **0.032** |

Paired window − vote, mean Δ macro-F1 [seeds won / 5]: W = 10: category +0.127 [5] / +0.041 [5], label +0.065 [5] / +0.050 [5];
W = 100: category +0.157 [5] / +0.113 [5], label +0.112 [5] / +0.097 [5] (none / sqrt). Binary: −0.005 to −0.046 (3/5 seeds).

- **Context fixes DoS vs DDoS.** With 100 flows per window, DoS windows labelled DDoS fall from 20–39% (single row) to 5–6%, and DDoS → DoS
  from 10–18% to ≈ 3%. 8-class macro-F1 rises from 0.72–0.74 to **0.91**, and 34-class from 0.62 to **0.78**.
- **The gain is not just averaging.** Voting over 100 independent per-row decisions barely helps the multi-class tasks (category 0.75–0.80)
  and leaves DoS→DDoS at 21–40%. The window model is +0.10 to +0.16 better on 5/5 seeds. The spread of features across flows
  (std / min / max, e.g. how many distinct rates or sizes occur) carries information that no single flow has, as expected
  from §7 (DoS and DDoS differ in the number of sources).
- **The DoS/DDoS result is measured on unseen captures.** All large DoS and DDoS labels are file-held-out (2–6 test files each); only
  DoS-HTTP_Flood, DDoS-HTTP_Flood and DDoS-SlowLoris use the in-file block split.
- **For benign vs attack, voting is better.** Binary window models have a large spread (±0.10) and lower benign recall (0.77 vs 0.94 for voting
  at W = 100). Benign has 4 captures, and window statistics of the held-out benign capture fall outside the training range, so voting
  (which aggregates robust per-flow decisions) generalises better there.
- **Caveats (this is an upper bound on context):**
  1. Windows are label-pure because every CICIoT2023 file holds one attack. Real traffic windows mix benign and attack flows, so a
     deployable model needs per-flow labels inside mixed windows (or per-host windows).
  2. 17 of 34 labels sit in < 4 files and use the in-file block split. For them, test windows come from the same capture as training
     windows, and window statistics can fingerprint the capture. The 34-class gain is therefore partly optimistic; the 8-class
     DoS/DDoS gain is not.
  3. Rows are not time-ordered, so this measures multi-flow statistics, not temporal dynamics. A sequence model (TS2Vec-style, §8)
     needs real timestamps, which CICIoT2023's CSVs do not provide.
### 6.16 Step 5: cross-dataset transfer on shared-v1 (added 2026-11-25; binary task, 5 seeds)

`transfer.py`, `run_transfer.sh` → `results/transfer_s<seed>`; tables `aggregate_transfer.py` → `compare_transfer.log`.
- **Data:** UNSW-NB15, BoT-IoT, IoT-23 and MQTT biflow in the shared-v1 features (§6.10). Up to 50,000 rows per label and dataset
  (stratified, so BoT-IoT keeps its 9,472 benign rows), then the usual file split per dataset.
  Seed-42 row counts: UNSW 206k (34.6k benign train), BoT-IoT 361k (8.8k), IoT-23 267k (16.6k), MQTT 121k (29.5k).
- **Preprocessing per dataset** (fitted on its own training rows: signed log1p, median, standardise, clip; `proto` one-hot with a fixed
  vocabulary), so a pooled model sees each dataset on a comparable scale.
- **Task:** binary (`is_attack`), the only label space all four share. √ class weighting, fixed neural budget (15 epochs, ≥ 4,000 steps).
- **Models per target T:**

  | Model | What it learns from |
  |---|---|
  | `xgb_src`, `mlp_src` | Zero-shot: trained on the 3 other datasets (100% labels), applied to T |
  | `xgb_T`, `mlp_scratch` | T's own labels only |
  | `ft_scarf_T` | SCARF pretrained on T's training rows, fine-tuned on T |
  | `ft_scarf_pool` | SCARF pretrained on the pooled training rows of all 4 datasets (657k rows), fine-tuned on T |
  | `ft_sup_src` | MLP trained supervised on the 3 sources, then fine-tuned on T |

Macro-F1, mean ± std over 5 seeds (benign / attack recall in brackets for zero-shot):

| Target | Zero-shot XGB / MLP | xgb_T 1 / 10 / 100% | mlp_scratch 1 / 10 / 100% | ft_scarf_T 1 / 10 / 100% | ft_scarf_pool 1 / 10 / 100% | ft_sup_src 1 / 10 / 100% |
|---|---|---|---|---|---|---|
| UNSW-NB15 | 0.558 [0.36/0.76] / 0.378 | 0.978 / 0.990 / **0.994** | 0.975 / 0.990 / 0.993 | 0.976 / 0.990 / 0.993 | 0.976 / 0.989 / 0.993 | 0.975 / 0.989 / 0.993 |
| BoT-IoT | 0.231 [0.69/0.30] / 0.413 | 0.945 / **0.980** / **0.987** | 0.960 / 0.977 / 0.983 | **0.968** / 0.972 / 0.954 | 0.958 / 0.974 / 0.962 | 0.956 / 0.969 / 0.977 |
| IoT-23 | 0.406 [0.01/0.88] / 0.356 | **0.416** / **0.417** / **0.414** | 0.407 / 0.412 / 0.413 | 0.408 / 0.412 / 0.413 | 0.408 / 0.412 / 0.413 | 0.408 / 0.412 / 0.413 |
| MQTT biflow | 0.304 [0.05/0.87] / 0.262 | **0.983** / **0.986** / **0.986** | 0.981 / 0.985 / 0.985 | 0.982 / 0.985 / 0.985 | 0.982 / 0.985 / 0.985 | 0.983 / 0.985 / 0.985 |

- **Zero-shot transfer fails on every target** (macro-F1 0.23–0.56; predicting "attack" for every row would score ≈ 0.4–0.5). What is "benign"
  in one dataset looks like an attack in another (§6.10), and per-dataset standardisation does not fix that.
- **No form of pretraining helps the target.** Paired Δ vs from-scratch is within ±0.008 everywhere, except BoT-IoT at 100%, where
  both SCARF variants are *worse* (−0.021 / −0.029). The reason is benign precision: BoT-IoT's test set has ≈ 700 benign rows against
  75k attacks, so a 0.1% attack false-negative rate halves the benign F1. Pooled pretraining is no better than target-only pretraining.
- **The setup cannot show a transfer benefit:** UNSW-NB15, BoT-IoT and MQTT are already solved with 1% of the labels (≥ 0.95), and
  IoT-23 does not generalise across captures even with all its labels (≈ 0.41, benign recall ≈ 0.03 – the §6.6 result). There is
  no gap left between "few labels" and "all labels" for a pretrained encoder to close.
- **Implication:** cross-dataset transfer on these four datasets only makes sense for harder targets, such as multi-class
  attack categories with a shared taxonomy, or a held-out-capture benchmark where in-domain training also fails. That benchmark
  should be IoT-23 with a model that sees more than a single connection.

### 6.17 Step 6: mixed windows – per-flow labels with time-slice and per-host context (added 2026-11-26; BoT-IoT, 5 seeds)

`mixed_window.py`, `run_mixed.sh` → `results/mixed_bot_s<seed>`; tables `aggregate_mixed.py` → `compare_mixed.log`.
- **Why BoT-IoT:** §6.15 windows were label-pure (an upper bound). CICIoT2023's CSVs have no timestamps or host IDs; BoT-IoT has
  `stime`, `saddr` and `daddr`, its 72 files are time-ordered chunks of one capture (DoS phase 03:02–04:41, DDoS phase 07:02–08:48 on
  2018-06-04), and DoS and DDoS use the **same 8 hosts**, so host identity cannot give the class away.
- **Task:** every *flow* is classified (per-flow labels, as a deployed detector needs). Its features are its own flow features
  (15 numeric + `flgs` / `proto` / `state`) plus **label-free context** of the flows around it, computed over *all* flows of its file
  before sampling:
  - `slice<D>`: all flows with `stime` in the same D-second bin (D = 1, 10);
  - `host<D>`: flows in the same bin with the same `daddr` (dst) and with the same `saddr` (src);
  - per group: log #flows, log #distinct `saddr` / `daddr` / `sport` / `dport`, mean / std of log1p(`pkts`, `bytes`, `rate`) and `dur`,
    share of tcp / udp (43 features for D = 1, 86 for both D). `all<D>` = slice + host.
- **Sampling / split:** up to 50,000 flows per label (all Normal and Theft), ≈ 410k flows; `baselines.file_split` on the flows
  (Normal, DoS/DDoS TCP/UDP: whole files held out; HTTP floods, Recon and Theft sit in < 4 files → in-file block split).
  XGBoost, 100 rounds, none / √ weighting.
- **The windows are mixed:** share of test flows whose group holds > 1 label (mean of 5 seeds):

  | Group | All test flows | Benign | Attack |
  |---|---|---|---|
  | slice 1 s / 10 s | 0.30 / 0.66 | 0.92 / 0.94 | 0.29 / 0.66 |
  | dst host 1 s / 10 s | 0.07 / 0.20 | 0.42 / 0.43 | 0.06 / 0.20 |
  | src host 1 s / 10 s | 0.10 / 0.19 | 0.12 / 0.30 | 0.10 / 0.19 |

Macro-F1, mean ± std of 5 seeds [benign recall]; DoS→DDoS = share of DoS test flows predicted DDoS (5-class category task), √ weighting:

| Features | Binary | Category (5) | Label (11) | DoS→DDoS | DDoS→DoS |
|---|---|---|---|---|---|
| row | 0.988 ± 0.002 [0.997] | 0.880 ± 0.020 [0.997] | 0.747 ± 0.009 | 0.173 | 0.179 |
| slice1 | 0.989 ± 0.003 [0.990] | 0.947 ± 0.002 [0.988] | 0.858 ± 0.007 | 0.100 | 0.091 |
| host1 | 0.988 ± 0.002 [0.995] | 0.946 ± 0.004 [0.997] | 0.848 ± 0.005 | 0.056 | 0.114 |
| all1 | 0.990 ± 0.002 [0.994] | 0.958 ± 0.003 [0.997] | 0.860 ± 0.003 | 0.050 | 0.081 |
| slice10 | 0.991 ± 0.001 [0.995] | 0.943 ± 0.007 [0.988] | 0.859 ± 0.021 | 0.147 | 0.055 |
| host10 | 0.991 ± 0.002 [0.996] | **0.968 ± 0.003** [0.995] | **0.915 ± 0.004** | **0.018** | 0.080 |
| all10 | **0.992 ± 0.002** [**1.000**] | 0.967 ± 0.003 [**1.000**] | 0.889 ± 0.010 | 0.073 | **0.011** |

Without weighting the picture is the same (category: row 0.860 → host10 0.973, all10 0.965; label: 0.764 → 0.908 / 0.901).
Paired Δ vs row, √ weighting [seeds won / 5]: category +0.063 to +0.088 [5], label +0.100 to +0.167 [5]; binary +0.001 to +0.004.
Per-class F1 (category, √): DoS 0.817 → 0.953 and DDoS 0.812 → 0.948 (host10); Theft 0.83 → 0.96–0.98; Normal 0.978 → 0.983.

- **The DoS vs DDoS gain of §6.15 survives mixed traffic.** Per-flow classification with context from real time slices lifts
  5-class macro-F1 by +0.06 to +0.11 and 11-class by +0.09 to +0.17 on 5/5 seeds; DoS→DDoS falls from 17% to 2% (host10).
- **Per-destination-host context carries the signal.** Top features (all1 / all10): distinct destination ports, source ports and
  source IPs hitting the same `daddr` in the bin, and its flow count – i.e. "how many sources attack this victim now", the physical
  difference between DoS and DDoS (§7). Whole-slice context is weaker (DoS→DDoS 0.10–0.15) because a slice mixes victims.
- **Context does not cost benign recall.** Although 92–94% of benign test flows share their slice with attack traffic, benign recall
  stays ≈ 0.99–1.00; whole-slice context alone loses ≈ 0.005–0.01, host context does not.
- **Binary is saturated** on BoT-IoT (0.988 per flow), so context adds ≤ 0.004 there; this dataset cannot test the benign-generalisation
  weakness of CICIoT2023.
- **Caveats:**
  1. Bins are fixed, so a flow's context includes flows up to D s *later*. A deployable detector needs trailing (past-only) windows
     (done in §6.18: most of the gain remains).
  2. HTTP floods, Recon and Theft use the in-file block split (< 4 files); for them test flows come from the same capture period, so their
     11-class gains are partly optimistic. DoS/DDoS TCP/UDP and Normal are file-held-out.
  3. DoS and DDoS ran in separate time phases of one testbed. File holdout keeps test chunks unseen, but phase-specific background
     traffic could still help; a second dataset with both attack types interleaved would be needed to rule this out.

### 6.18 Step 7: causal trailing context windows (added 2026-11-26; BoT-IoT, 5 seeds, same samples and split as §6.17)

`mixed_window.py --mode trailing`, `run_trail.sh` → `results/trail_bot_s<seed>`; tables `aggregate_mixed.py trail_bot mixed_bot` → `compare_trail.log`.
- **What changes vs §6.17:** each flow's context covers only the flows of its group (slice / same `daddr` / same `saddr`) with
  `stime` in **(t − D, t]**, up to and including the flow itself (ties broken by file order). Nothing after the flow is used, so the
  features are causal and could be computed by a live detector. Same 86 context features, seeds, sampled flows and file split as §6.17,
  so results are paired per seed.
- **Implementation:** counts, means and stds from prefix sums over the group-sorted flows; exact distinct counts with the
  "previous occurrence before the window start" rule (no approximation). Checked against a brute-force pandas count on one
  1M-flow file (300 queries, all features): 0 mismatches. Context for ≈ 360k sampled flows takes ≈ 260 s per seed (fixed bins: ≈ 70 s).
- **Mixing** is similar to the fixed bins (10 s trailing: 72% of test flows and 93% of benign flows share their window with another label).

Macro-F1, mean ± std of 5 seeds [benign recall]; DoS→DDoS on the 5-class task, √ weighting:

| Features | Binary | Category (5) | Label (11) | DoS→DDoS | DDoS→DoS |
|---|---|---|---|---|---|
| row | 0.988 ± 0.002 [0.997] | 0.880 ± 0.020 [0.997] | 0.747 ± 0.009 | 0.173 | 0.179 |
| slice1 | 0.991 ± 0.002 [0.995] | 0.945 ± 0.003 [0.990] | 0.859 ± 0.009 | 0.093 | 0.112 |
| host1 | 0.988 ± 0.002 [0.996] | **0.953 ± 0.002** [0.994] | 0.859 ± 0.005 | **0.054** | 0.090 |
| all1 | 0.990 ± 0.003 [0.996] | **0.953 ± 0.002** [0.996] | 0.887 ± 0.003 | 0.070 | 0.082 |
| slice10 | 0.991 ± 0.002 [0.995] | 0.933 ± 0.006 [0.986] | 0.864 ± 0.016 | 0.132 | 0.072 |
| host10 | 0.991 ± 0.002 [0.996] | **0.953 ± 0.003** [0.996] | 0.863 ± 0.010 | **0.054** | 0.122 |
| all10 | **0.994 ± 0.001** [**0.998**] | 0.936 ± 0.004 [**0.999**] | **0.906 ± 0.003** | 0.085 | **0.030** |

Without weighting: category row 0.860 → all10 0.965 (host1 / all1 0.956 / 0.958), label 0.764 → all10 0.912.
Paired Δ vs row, √ [seeds won / 5]: category +0.054 to +0.073 [5], label +0.111 to +0.158 [5], binary −0.000 to +0.006.

Trailing − fixed bins (§6.17), paired Δ macro-F1 [seeds won / 5], √ weighting:

| Features | Category | Label | DoS→DDoS trailing / fixed |
|---|---|---|---|
| slice1 | −0.003 [1] | +0.001 [2] | 0.093 / 0.100 |
| host1 | +0.007 [4] | +0.011 [5] | 0.054 / 0.056 |
| all1 | −0.005 [0] | +0.027 [5] | 0.070 / 0.050 |
| slice10 | −0.009 [1] | +0.004 [2] | 0.132 / 0.147 |
| host10 | −0.015 [0] | −0.052 [0] | 0.054 / 0.018 |
| all10 | −0.031 [0] | +0.017 [4] | 0.085 / 0.073 |

Per-class F1 (category, √, trailing): DoS 0.817 → 0.926 and DDoS 0.812 → 0.916 (host1); all10: DoS 0.934, DDoS 0.938, but Theft 0.829.

- **Most of the context gain is causal.** With past-only windows the 5-class macro-F1 still rises from 0.88 to 0.95 and 11-class from
  0.75 to 0.91 (5/5 seeds), DoS→DDoS falls from 17% to 5%, and benign recall stays at 0.99–1.00.
- **The fixed bins had a small look-ahead advantage, concentrated in 10 s per-host context:** host10 loses 0.015 (5-class) and
  0.052 (11-class) and DoS→DDoS rises from 1.8% to 5.4%; a bin centred on the flow sees more of the same burst than a window that ends at it.
  At 1 s the two are tied (host1 is even slightly better trailing), and the combined all1 / all10 sets gain on the 11-class task
  (+0.017 to +0.027).
- **Same signal:** top features are again distinct destination ports, source ports and source IPs hitting the same `daddr`.
- **Theft is unstable** (1,587 flows, in-file block split): all10 √ drops Theft F1 to 0.83 (0.96–0.98 elsewhere), which alone explains the
  lower all10 5-class score (0.936). Treat single-cell differences involving Theft as noise.
- **Recommended setting for later work:** trailing all1 (or host1 when only per-host state is affordable) – causal, best or tied on the
  5-class task, 0.887 on 11 classes, benign recall 0.996.
- Caveats 2 and 3 of §6.17 (block-split labels, separate DoS/DDoS phases of one testbed) still apply.

### 6.19 Step 8: benign generalisation – voting vs window models, leave-one-benign-capture-out (added 2026-11-27; CICIoT2023, binary, 5 seeds)

`benign_window.py`, `run_benign.sh` → `results/benign_win_s<seed>`; tables `aggregate_benign.py` → `compare_benign.log`.
- **Question:** §6.15 found that voting over per-flow decisions recognises held-out benign traffic better than window models
  (benign recall 0.94 vs 0.78 at W = 100). Does this hold when **every** benign capture is unseen in turn, which weighting is best,
  and does giving each flow its window context (§6.17 style) or averaging the two models help?
- **Windows and attack split** as in §6.15 (W = 1, 10, 100 consecutive rows of one capture, label-pure, ≤ 10,000 windows per label),
  attack labels with the capped file split (`--test-cap 0.3`, as §6.7). **Benign: leave one capture out** – in each of 4 folds all
  windows of one benign capture are test and the other three are train; the attack test set is the same in every fold.
  Per fold ≈ 230k / 190k / 125k training windows (≈ 7k benign) for W = 1 / 10 / 100.
- **Models** (XGBoost, 100 rounds, binary; weighting `none`, `sqrt` = 1/√n, `bal` = 1/n per class):
  `row` (per-flow model trained on 10 random flows of every training window, decision on one flow), `vote` (same model, mean
  probability over all W flows), `window` (mean/std/min/max over the W flows, as §6.15), `ctx` (per-flow model on the flow's own
  features + its window's aggregates, then voted), `ens` (mean of the `vote` and `window` probabilities).
- **Metrics:** macro-F1, benign and attack recall at threshold 0.5 (fold mean over the 4 captures, and `BenignTraffic` alone, which is
  the worst fold in every cell); AUROC; benign recall at a fixed attack recall of 0.99 (threshold read off the test attack scores – a
  ranking measure, not a deployable threshold). Benign test windows are few (≈ 2.5k of ≈ 65k), so macro-F1 rewards attack recall.

Default threshold, √ weighting, mean of 5 seeds:

| W | Model | Macro-F1 | Benign recall (4 captures) | Benign recall `BenignTraffic` | Other 3 captures | Attack recall |
|---|---|---|---|---|---|---|
| 1 | row | 0.771 | 0.714 | 0.531 | 0.76–0.80 | 0.971 |
| 10 | row | 0.792 | 0.828 | 0.619 | 0.89–0.91 | 0.963 |
| 10 | vote | 0.851 | **0.871** | **0.620** | 0.95–0.97 | 0.978 |
| 10 | window | 0.860 | 0.827 | 0.453 | 0.94–0.96 | 0.985 |
| 10 | ctx | 0.861 | 0.824 | 0.451 | 0.94–0.96 | 0.985 |
| 10 | ens | 0.860 | 0.839 | 0.478 | 0.95–0.97 | 0.984 |
| 100 | row | 0.894 | 0.924 | 0.753 | 0.98 | 0.977 |
| 100 | vote | 0.908 | **0.956** | **0.827** | 1.00 | 0.979 |
| 100 | window | 0.925 | 0.837 | 0.361 | 0.99–1.00 | **0.997** |
| 100 | ctx | 0.925 | 0.837 | 0.362 | 0.99–1.00 | **0.997** |
| 100 | ens | 0.926 | 0.848 | 0.401 | 0.99–1.00 | 0.996 |

Weighting, W = 100 (and W = 1 row) – macro-F1 · benign recall mean / `BenignTraffic` · attack recall:

| Model | none | sqrt | bal |
|---|---|---|---|
| row, W = 1 | 0.720 · 0.351 / 0.255 · 0.994 | 0.771 · 0.714 / 0.531 · 0.971 | 0.681 · 0.886 / 0.698 · 0.910 |
| vote | **0.952** · 0.904 / 0.700 · 0.996 | 0.908 · 0.956 / 0.827 · 0.979 | 0.893 · **0.975** / **0.898** · 0.972 |
| window | 0.925 · 0.830 / 0.342 · 0.998 | 0.925 · 0.837 / 0.361 · 0.997 | 0.925 · 0.843 / 0.384 · 0.996 |
| ens | 0.927 · 0.835 / 0.359 · 0.998 | 0.926 · 0.848 / 0.401 · 0.996 | 0.924 · 0.861 / 0.447 · 0.994 |

Ranking (√; nearly identical for all weightings) – AUROC · benign recall at attack recall 0.99, mean / `BenignTraffic`:
W = 1 row 0.970 · 0.487 / 0.354; W = 10 vote 0.988 · 0.694 / 0.473, window 0.990 · 0.797 / 0.470; W = 100 row 0.995 · 0.837 / 0.655,
vote 0.998 · 0.956 / 0.840, window 0.998 · 0.942 / 0.770, ctx 0.997 · 0.930 / 0.720, **ens 0.999 · 0.961 / 0.845**.
Paired vote − window at W = 100, √ [seeds > 0 / 5]: benign recall +0.119 [5], macro-F1 −0.016 [0]; ens − vote: AUROC +0.000 [5].

- **Unseen benign captures are the false-alarm problem, and it is one capture.** Three of the four benign captures are recognised
  almost perfectly once 100 flows are pooled (≥ 0.98 for every W = 100 model). `BenignTraffic` is the worst fold in every cell: a single
  flow (√) gets 0.53, i.e. **47% false alarms**.
- **Voting over 100 flows is the most robust detector of unseen benign traffic:** `BenignTraffic` benign recall 0.83 (√) / **0.90** (bal),
  vs 0.36–0.38 for the window model, on 5/5 seeds. The window statistics of that capture fall outside the range learned from the other three,
  while independent per-flow decisions degrade gracefully. This confirms §6.15 under the clean leave-one-out protocol.
- **Window context does not transfer to unseen normal traffic.** `ctx` behaves exactly like `window` (0.36): once the aggregates are
  available, XGBoost relies on them and ignores the flow's own features. The robustness comes from aggregating decisions, not features.
- **Much of the window model's failure is calibration, not ranking:** its AUROC equals voting's (0.998), and at 99% attack recall it keeps
  0.77 of `BenignTraffic` vs 0.84 for voting. Averaging both (`ens`) ranks best (0.999; 0.961 / 0.845), but at threshold 0.5 it inherits
  the window model's false alarms. Using it would need a threshold tuned on a held-out benign capture, and with 4 captures there is no
  spare one.
- **Weighting only moves the threshold** (AUROC and benign recall at 0.99 attack recall are unchanged): none → bal raises `BenignTraffic`
  benign recall for voting from 0.70 to 0.90 and costs attack recall 0.996 → 0.972. Best macro-F1 overall: **vote W = 100, no weighting
  (0.952)**; lowest false-alarm rate: vote W = 100, bal.
- **Recommended binary detector:** per-flow XGBoost + mean-probability voting over 100 flows, weighting chosen by the false-alarm budget.
  For attack type (DoS vs DDoS, §6.15–§6.18) keep the window/context model, i.e. a two-stage design: voting decides benign vs attack,
  the context model names the attack.
- **Caveats:** windows are label-pure capture blocks (§6.15 caveat 1), so "voting" here pools 100 flows of one benign capture;
  in mixed traffic the vote must run per host or per time window (§6.17). The class balance (≤ 10k windows per label) differs from §6.3 / §6.7,
  so compare only within this section. Effectively one hard capture drives the result; IoT-23 (§6.7) is the next test for this.

### 6.20 Step 9: self-supervised set encoder on windows, GPU (added 2026-11-28, finalised 2026-11-29; CICIoT2023, 5 seeds)

`[k/5]` = seeds (of 42, 1, 2, 3, 4) where the difference is > 0.

`ssl_window.py`, `run_sslwin.sh` (chain `run_sslwin_all.sh`, resumed by `run_sslwin_resume.sh` / `run_sslwin_resume2.sh` after the
2026-11-27 crash) → `results/sslwin_main_s<seed>`, `results/sslwin_loo_s<seed>`; tables `aggregate_sslwin.py` → `compare_sslwin.log`.
Conda env `torch` (torch 2.5.1 + CUDA 11.8), Quadro GP100; XGBoost on cores 14–27. Run time: main mode ≈ 1.6 h per seed
(1 h 35 m – 1 h 39 m), LOO mode ≈ 2.3 h per seed (2 h 17 m – 2 h 19 m); the whole study ≈ 20 h on one GPU.
- **Question:** does self-supervised pretraining on unlabelled windows give a window representation that (a) matches or beats the
  window XGBoost of §6.15 with few labels, and (b) recognises an unseen benign capture better than the window XGBoost or per-flow
  voting (§6.19)?
- **Windows and split** exactly as §6.15 (main mode: W = 10, 100; ≤ 10,000 windows per label; file split) and §6.19 (LOO mode: W = 100,
  benign leave-one-capture-out, attack test with `--test-cap 0.3`). The references reproduce the earlier sections exactly (5-seed means):
  W = 100, 100% labels, category 0.906 / 0.909 (none / √) and label 0.782 / 0.782 as in §6.15; in LOO mode `BenignTraffic` benign
  recall 0.361 / 0.384 (xgb, √ / bal) and 0.827 / 0.898 (vote) as the §6.19 window and vote models.
- **Encoder:** permutation-invariant set transformer over the W raw rows (rows are not time-ordered, §6.15 caveat 3): row MLP 37 → 128 → 128,
  2 pre-norm Transformer layers (4 heads, no positional encoding), pooled embedding [mean, max] (256-d). Rows: signed log1p →
  median fill → standardise → clip ±10, statistics from training rows.
- **Pretraining** (labels unused, training windows only, 20 epochs, batch 256, AdamW 1e-3, cosine): VIME-style masking
  (30% of cells replaced by values of random training rows; predict the mask + reconstruct) **plus** InfoNCE between two views of the
  window (random half of the rows + cell corruption, τ = 0.2). 5–7.5 min per W on the GP100.
- **Downstream** (same label subset for all methods; 1 / 10 / 100% of the training windows per class, ≥ 10 per class):
  `xgb` (mean/std/min/max features, §6.15), `linear` (frozen embedding → linear classifier), `ft` (pretrained encoder fine-tuned),
  `scratch` (same network, random init). Neural training: fixed budget (15 epochs clipped to 1,500–6,000 steps), final weights
  (no validation, §6.12). Weighting none / √.

**Main mode** – macro-F1, mean of 5 seeds, no weighting (√ gives the same pattern; std ≤ 0.03 at W = 10 and ≤ 0.07 at W = 100 for
category/label, 0.05–0.12 for binary):

| Task | Labels | W=10 xgb | linear | ft | scratch | W=100 xgb | linear | ft | scratch |
|---|---|---|---|---|---|---|---|---|---|
| binary | 1% | 0.812 | **0.831** | 0.820 | 0.801 | 0.914 | **0.919** | 0.885 | 0.892 |
| binary | 10% | 0.842 | 0.837 | **0.843** | 0.834 | **0.923** | 0.912 | 0.894 | 0.891 |
| binary | 100% | 0.861 | 0.841 | **0.867** | 0.863 | 0.908 | **0.910** | 0.897 | 0.895 |
| category | 1% | **0.749** | 0.747 | **0.749** | 0.693 | **0.806** | 0.745 | 0.752 | 0.716 |
| category | 10% | **0.839** | 0.811 | 0.827 | 0.799 | **0.859** | 0.836 | 0.850 | 0.822 |
| category | 100% | 0.867 | 0.827 | **0.871** | 0.861 | 0.906 | 0.859 | **0.907** | 0.906 |
| label | 1% | **0.648** | 0.634 | 0.632 | 0.588 | 0.662 | 0.658 | **0.666** | 0.628 |
| label | 10% | 0.700 | 0.681 | **0.704** | 0.658 | 0.740 | 0.732 | **0.755** | 0.747 |
| label | 100% | 0.741 | 0.694 | **0.752** | 0.737 | 0.782 | 0.764 | **0.821** | 0.818 |

Paired Δ macro-F1 (none; √ where noted):
- **ft − scratch** (value of pretraining), W = 10: category +0.010 to +0.056 and label +0.015 to +0.046 [5/5 in all six cells],
  binary +0.004 to +0.019; W = 100: category 1% +0.036 [5/5], 10% +0.028 [5/5], 100% +0.001 [3/5]; label 1% +0.038 [5/5],
  10% +0.008 [4/5], 100% +0.003 [2/5]; binary −0.007 to +0.003.
- **ft − xgb**, W = 10: within ±0.016 everywhere (category 1% +0.001 [4/5], 10% −0.013 [0/5]; label 1% −0.016 [0/5], 100% +0.011 [5/5]).
  W = 100: category 1% **−0.054 [0/5]**, 10% −0.010 [2/5], 100% +0.002 [3/5]; label 1% +0.004 [2/5], 10% +0.015 [4/5],
  100% **+0.040 [5/5]** (√ +0.044 [5/5]); binary −0.010 to −0.029.
- **scratch − xgb**, W = 100: label 10% +0.008 [4/5], 100% **+0.037 [5/5]** (√ +0.034 [5/5]); category 1% −0.090 [0/5].

8-class DoS→DDoS / DDoS→DoS (means, W = 100, 1% labels, none): xgb 0.110 / 0.055, linear 0.070 / 0.033, ft **0.064 / 0.031**,
scratch 0.194 / 0.064 (√: xgb 0.103 / 0.058, linear 0.058 / 0.035, ft 0.060 / 0.033). At 10–100% labels all models are 0.04–0.07 / 0.02–0.04.
At W = 10 pretraining gives no such advantage (1%: ft 0.254 vs xgb 0.207 DoS→DDoS). Binary benign recall at W = 100 (range over label
fractions, none / √): xgb 0.77–0.80 / 0.78–0.81, linear 0.77–0.82 / 0.82, ft and scratch 0.74–0.75 / 0.74–0.75.

Findings:
- **Pretraining helps the network, but does not beat XGBoost where it matters.** The fine-tuned pretrained encoder beats the same
  network trained from scratch on 5/5 seeds at 1–10% labels for category and label at W = 10 (+0.015 to +0.056) and at 1% labels at
  W = 100 (+0.036 / +0.038), as SCARF/VIME did on single flows (§6.11–§6.14). Against the window XGBoost it ties at W = 10 (all cells within
  ±0.016) and at 100% labels on the 8-class task (0.907 vs 0.906), and it **loses at 1% labels at W = 100** (8-class 0.752 vs 0.806,
  −0.054 on 0/5 seeds). The few-label regime, where SSL should help most, is where XGBoost on hand-made aggregates is strongest.
- **The one clear win, 34-class at W = 100 (+0.04 at 100% labels, 5/5), is not from pretraining.** The scratch network gets the same gain
  (+0.037 [5/5]; ft − scratch +0.003 [2/5]), so it comes from learning on the raw rows of the window instead of 4 × 37 summary statistics.
  This is also the task with the in-capture optimism of §6.15 caveat 2 (17 of 34 labels use the in-file block split), and a model that sees
  raw rows can fingerprint a capture more easily than one that sees aggregates. **Treat it as an upper bound** until it is re-checked with
  block-split labels capped or removed (§11). → Re-checked in §6.22: on the 17 whole-file labels the gain is +0.007 (ft, 5/5) /
  +0.003 (scratch, 3/5).
- **The frozen embedding is useful but not sufficient.** The linear probe is 0.02–0.05 behind XGBoost on category/label at 10–100% labels
  at W = 10 and 0.01–0.05 at W = 100 (none; up to 0.07 with √). With 1% labels at W = 100, the two pretrained models make the fewest
  DoS/DDoS confusions (DoS→DDoS 0.06–0.07 vs 0.10–0.11 for XGBoost and 0.19 for scratch), so the SSL objective does capture the
  "how many distinct sources / sizes" structure that §6.15 identified, but other classes suffer.
- **Binary (benign vs attack): no gain under the file split.** Fine-tuned and scratch networks have lower benign recall (0.74–0.75 vs
  0.77–0.81 for XGBoost) and a larger spread over seeds (macro-F1 std 0.11–0.12 vs 0.07–0.11).

**Leave-one-benign-capture-out (binary, W = 100, 5 seeds × 4 folds).** Models: `xgb` (window XGBoost), `vote` (§6.19), `scratch`, and
`linear` / `ft` with two pretraining variants: `fold` (encoder pretrained on that fold's training windows only, strict) and `trans`
(pretrained on all windows of the fold including the test windows, labels unused – i.e. adapting to unlabelled traffic of the target
network). Weighting √ / bal, labels 10% / 100%.

100% labels, √ (fold mean over the 4 benign captures), and benign recall on the hard capture `BenignTraffic` in all four settings:

| Model | Macro-F1 | Benign recall (4 captures) | Attack recall | AUROC | Benign R @ attack R 0.99 (mean / `BenignTraffic`) | `BenignTraffic` 100% √ / bal | 10% √ / bal |
|---|---|---|---|---|---|---|---|
| xgb | **0.925** | 0.837 | 0.997 | **0.998** | 0.942 / 0.770 | 0.361 / 0.384 | 0.456 / 0.474 |
| vote | 0.908 | **0.956** | 0.979 | **0.998** | **0.956 / 0.840** | **0.827 / 0.898** | **0.812 / 0.856** |
| scratch | 0.915 | 0.824 | 0.997 | 0.979 | 0.927 / 0.710 | 0.309 / 0.331 | 0.310 / 0.318 |
| linear-fold | **0.925** | 0.872 | 0.993 | 0.954 | 0.913 / 0.677 | 0.517 / 0.613 | 0.509 / 0.591 |
| ft-fold | 0.916 | 0.822 | 0.997 | 0.972 | 0.920 / 0.680 | 0.300 / 0.314 | 0.292 / 0.308 |
| linear-trans | 0.911 | 0.839 | 0.993 | 0.949 | 0.893 / 0.589 | 0.384 / 0.450 | 0.380 / 0.438 |
| ft-trans | 0.915 | 0.821 | 0.997 | 0.967 | 0.896 / 0.586 | 0.294 / 0.312 | 0.284 / 0.289 |

The other three benign captures are recognised by every model (0.98–1.00 in every setting). Paired benign recall (fold mean, 5 seeds):
`vote` beats every other model in all four settings [0/5 seeds where the other model is ahead]: linear-fold − vote −0.07 to −0.08,
ft-fold − vote −0.13 to −0.15, ft-trans − vote −0.14 to −0.15.

- **No SSL variant recognises the unseen benign capture as well as voting.** The best network, the frozen pretrained embedding with a
  linear head (`linear-fold`), reaches 0.51–0.61 on `BenignTraffic` against 0.81–0.90 for voting, and the fine-tuned networks (0.28–0.31)
  are below even the window XGBoost (0.36–0.47). The §6.19 recommendation stands: vote for benign vs attack.
- **Pretraining on the target network's unlabelled traffic (`trans`) does not help; it slightly hurts.** ft-trans equals scratch
  (benign recall −0.003 to −0.005, 0–2/5 seeds ahead), and linear-trans is below linear-fold on `BenignTraffic` (0.38–0.45 vs 0.51–0.61)
  and in ranking (`BenignTraffic` benign R @ 0.99: 0.58–0.59 vs 0.67–0.69). Making the unseen capture part of the pretraining distribution does not move its windows
  closer to the training benign windows in the embedding.
- **Once fine-tuned, pretraining makes no difference:** ft-fold − scratch benign recall −0.004 to +0.001 (0–2/5), AUROC 0.97–0.99 vs 0.98–0.99.
- **The frozen embedding's gain is in the threshold, not in the ranking.** linear-fold has higher benign recall than xgb at 0.5 (+0.013 to
  +0.057, 5/5) but lower AUROC (0.954–0.960 vs 0.998) and lower benign recall at 99% attack recall on `BenignTraffic` (0.67–0.69 vs
  0.76–0.77); it trades a little attack recall (0.986–0.993) for it. In ranking terms, `vote` (0.84) > `xgb` (0.76–0.77) > every network (0.56–0.74).
- **Caveats:** label-pure capture windows (§6.15 caveat 1) and the class balance of §6.15 apply, so compare only with §6.15 / §6.19.
  One architecture and one SSL recipe (mask + contrast, 20 epochs) were tested, without tuning; a different objective (e.g. one built
  for anomaly detection) or longer pretraining might behave differently. As in §6.19, one hard capture drives the LOO result.
- **Conclusion:** on windows, as on single flows (§6.11–§6.14), self-supervised pretraining improves a neural network over random
  initialisation but does not beat XGBoost on aggregates, and it does not help with unseen benign traffic. The only neural gain
  (34-class W = 100) comes from the architecture and is likely inflated by in-capture splitting (§6.22: +0.007 without the
  block-split labels).

### 6.21 Step 10: unseen benign capture on IoT-23 – past-only per-host context and voting in mixed traffic (added 2026-11-29; IoT-23, binary, 5 seeds)

`iot23_window.py`, `run_iot23win.sh` (started by `wait_then_iot23.sh` after §6.20) → `results/iot23win_s<seed>`;
tables `aggregate_iot23win.py` → `compare_iot23win.log`; pre-check `iot23_precheck.py` → `results/iot23_precheck.json`;
sender check `iot23_hosts_check.py` → `results/iot23_hosts_check.txt`. About 26 min per seed on cores 14–27 (context ≈ 9 min, then
20 folds × 3 weightings × 8 models).
- **Question:** §6.19 recommended voting over per-flow decisions to recognise unseen benign traffic, but that rests on one hard
  capture (CICIoT2023 `BenignTraffic`) and on label-pure capture windows. IoT-23 is the hardest case so far (§6.7: benign recall
  0.000 / 0.01 / 0.02 on held-out 43-1 / 33-1 / 35-1) and has real timestamps and host addresses, so the test can be run the
  deployable way: every flow is classified, and its context is the past traffic of the same hosts, whatever its label
  (as §6.17 / §6.18 did for BoT-IoT). Does voting or past-only host context recognise the normal traffic of an unseen capture?
- **Pre-check (all 325M flows, 23 captures):** the hard benign captures are almost entirely one-packet, unanswered connection
  attempts (Zeek `conn_state` S0), which per flow look exactly like `PartOfAHorizontalPortScan`. Malicious flows come from only 1–2
  source hosts per capture (the infected device). Benign flows come from many *distinct* hosts, which suggested (wrongly, see the sender
  check below) that the benign S0 traffic is other hosts contacting the device. Rows are in near time order (few backward steps;
  the script sorts by `ts`).

  | Capture | Flows | Benign flows | S0 share of benign | One-packet share of benign | Source hosts: benign / malicious | Benign flows sent by the infected device | Hours |
  |---|---:|---:|---:|---:|---|---:|---:|
  | 43-1 | 67.3M | 20,574,934 | 1.000 | 1.000 | 501 / 2 | **1.000** | 1.1 |
  | 35-1 | 10.4M | 8,262,389 | 0.999 | 0.503 | 1,556 / 1 | **1.000** | 24.0 |
  | 33-1 | 54.5M | 1,380,791 | 0.985 | 0.991 | 7,316 / 1 | **0.993** | 24.0 |
  | 1-1 | 1.0M | 469,275 | 0.947 | 0.951 | 15,004 / 1 | 0.962 | 111.9 |
  | 7-1 | 11.5M | 75,955 | 0.875 | 0.969 | 6,411 / 1 | 0.040 | 24.0 |
  | 17-1 | 54.7M | 31,438 | 0.194 | 0.000 | 12,077 / 1 | | 24.0 |
  | 9-1 | 6.4M | 22,548 | 0.615 | 0.274 | 2,489 / 1 | | 24.0 |
  | 13 others with ≥ 1,000 benign | 1,374–73.6M | 1,374–7,337 | 0.00–0.62 | 0.00–0.80 | | | |

  *Sender check (after the run):* the hundreds to thousands of distinct benign source hosts send only a handful of flows each. In the three
  hard captures, 99.3–100% of the benign flows are sent by the infected device itself (e.g. 43-1: 20,574,397 of 20,574,934 from
  192.168.1.198), interleaved in time with its own malicious flows.

  Honeypot 4-1 and 7-1 and malware 44-1 (< 1,000 benign flows) are always in training.
- **Sampling (per seed):** up to 20,000 benign flows per capture and up to 50,000 flows per attack label (all of the rare ones).
- **Split:** attack flows use the capped file split (`--test-cap 0.3`, as §6.7 / §6.19). Benign flows are left out one capture at a time,
  in **20 folds** (every capture with ≥ 1,000 sampled benign flows). In fold *f*, the test set is the fixed attack test set plus all
  sampled benign flows of capture *f*, and **no flow of capture *f*, benign or attack, is used for training** (stricter than §6.7, where the
  held-out capture's attack flows could stay in training).
- **Features:** `row` = the 8 Zeek numeric features plus 7 categoricals (ordinal codes; levels by frequency over the sampled flows,
  label-free), as §6.6. `ts`, addresses and ports are never features; they only define groups. **Context** (147 features) is
  computed over **all** flows of the capture before sampling, without labels, past-only: for each flow and D = 1, 10, 60 s, the flows
  of the same group with `ts` in (t − D, t] up to the flow itself, for the groups *slice* (all traffic), *src* (same `id.orig_h`) and *dst*
  (same `id.resp_h`). Statistics: log #flows; log #distinct source hosts / destination hosts / destination ports (over the most recent
  ≤ 1,000 flows of the window); mean / std of log packets, log IP bytes, log packet rate and duration; shares of tcp / udp and
  S0 / SF / REJ.
- **Models** (binary; weighting none / √ / bal as §6.19; XGBoost 100 rounds, RF 100 trees as the §6.7 reference):
  `xgb-row`, `rf-row` (one flow); `xgb-vote`, `rf-vote` (the row model's mean attack probability over the same source host's last
  ≤ 50 flows in the past 60 s, labelled or not, including the flow itself); `ctx-src10` (row + src context, D = 10 s); `ctx-all10`,
  `ctx-all60` (row + slice / src / dst context); `ens` (mean of `xgb-vote` and `ctx-all60`).
- **Metrics:** as §6.19 (macro-F1, benign / attack recall at threshold 0.5, AUROC, benign recall at attack recall 0.99), per fold and
  for the three hard captures, plus benign recall split by whether the flow's 60 s source-host window also contains attack flows
  ("mixed", e.g. the infected device's own normal traffic) or not ("pure").
- **Expectations and success criterion, written down before the first full run:**
  - Per-host **voting will not help** on the hard captures: a benign S0 flow's source host sends only a few flows, all S0, and every
    one of them looks like a scan to the row model.
  - Per-host **context should help**: the infected device's scan fans out to many destinations at a high rate, while background
    S0 sources send few flows. Separating them needs the *src* group's flow count and number of distinct destinations, not more
    per-flow detail.
  - Success = benign recall ≥ 0.5 with attack recall ≥ 0.95 on ≥ 2 of the 3 hard captures (43-1, 33-1, 35-1).
- **Smoke test** (6 smallest captures, seed 42, 93 s): all models and folds run; no hard capture is included, so the numbers are not
  informative.

**Results** – √ weighting, mean of 5 seeds (none / bal give the same picture: fold-mean benign recall 0.78–0.80 for the row and
context models in every weighting, 0.62–0.69 for voting; attack recall for `xgb-row` 0.59 / 0.79):

| Model | Macro-F1 | Benign recall (20 folds, ± std over seeds) | Worst fold | Hard 3 (43-1 / 33-1 / 35-1) | Attack recall | AUROC | Benign R @ attack R 0.99, hard 3 | Benign R mixed / pure src |
|---|---|---|---|---|---|---|---|---|
| xgb-row | **0.571** | 0.783 ± 0.028 | 0.000 | 0.000 / 0.015 / 0.001 | **0.757** | **0.858** | 0.004 | 0.758 / 0.923 |
| rf-row | 0.555 | 0.793 ± 0.027 | 0.000 | 0.000 / 0.016 / 0.014 | 0.734 | 0.835 | 0.002 | 0.768 / 0.928 |
| xgb-vote | 0.479 | 0.643 ± 0.046 | 0.000 | 0.000 / 0.007 / 0.002 | 0.662 | 0.734 | 0.002 | 0.448 / 0.943 |
| rf-vote | 0.480 | 0.645 ± 0.042 | 0.000 | 0.000 / 0.007 / 0.002 | 0.664 | 0.734 | 0.002 | 0.456 / 0.944 |
| ctx-src10 | 0.449 | 0.789 ± 0.028 | 0.000 | 0.001 / 0.015 / 0.001 | 0.559 | 0.834 | 0.004 | 0.762 / 0.923 |
| ctx-all10 | 0.448 | 0.790 ± 0.028 | 0.001 | 0.001 / 0.015 / 0.001 | 0.557 | 0.831 | 0.003 | 0.761 / 0.925 |
| ctx-all60 | 0.440 | 0.789 ± 0.027 | 0.000 | 0.003 / 0.016 / 0.001 | 0.544 | 0.827 | 0.003 | 0.762 / 0.931 |
| ens | 0.441 | **0.796** ± 0.027 | 0.000 | 0.000 / 0.015 / 0.001 | 0.546 | 0.770 | 0.002 | 0.767 / 0.936 |

Per held-out capture (√, benign recall `xgb-row` → `xgb-vote` / `ctx-src10`): 1-1 0.91 → 1.00 / 0.98, 3-1 0.76 → 0.97 / 0.95,
42-1 0.73 → 1.00 / 0.63, 9-1 0.99 → 0.51 / 0.99, 17-1 0.99 → 0.43 / 0.98, 36-1 1.00 → 0.14 / 1.00, 39-1 1.00 → 0.58 / 0.98,
49-1 0.77 → 0.45 / 0.66; 7 captures (7-1, 8-1, 20-1, 21-1, 36-1, 48-1, 52-1) are at 1.00 for every row/context model. AUROC *within* the hard folds (√, seed mean):
43-1 0.46 (row) / 0.41 (vote) / 0.19 (ctx-src10), 33-1 0.47 / 0.42 / 0.36, 35-1 0.32 / 0.23 / 0.26.

- **The success criterion is not met by any model (0/3 hard captures for every model and weighting).** On 43-1, 33-1 and 35-1 every
  model calls 98–100% of the benign flows attacks, and the AUROC inside these folds is **below 0.5** (0.19–0.47). The held-out
  "benign" flows score as *more* attack-like than the real test attacks, so no threshold or calibration can recover them.
- **Why: in the hard captures the benign flows are the infected device's own scan-like traffic.** 99.3–100% of them are sent by the
  device that also sends the malicious flows. In 43-1 and 33-1 they are interleaved in time with its malicious flows: 100% / 99% of the
  benign test flows share a 60 s source window with attack flows. In 35-1 they come from the same device in other periods (7% mixed).
  They are one-packet S0 attempts like the `PartOfAHorizontalPortScan` flows, so neither the flow nor its host's past traffic carries
  a difference. In these captures "benign" vs "malicious" is a labelling decision about the device's traffic, not a behaviour that
  flow-level features can learn. This confirms and sharpens caveat 2 below, and it explains the 0.00–0.02 of §6.7.
- **Voting hurts in mixed traffic**, the opposite of §6.19: fold-mean benign recall −0.10 / −0.14 / −0.16 (none / √ / bal) and AUROC
  −0.12, on 0/5 seeds. When benign flows share a host with attack flows, their neighbours are mostly attacks ("mixed" benign recall
  0.76 → 0.45); voting still helps where the host's window holds only benign traffic ("pure" 0.92 → 0.94; 1-1, 3-1, 42-1 above).
  §6.19's "vote" recommendation therefore holds only for benign traffic from hosts that are not also attacking, which the label-pure
  CICIoT2023 windows could not test.
- **Host context does not help either.** Fold-mean benign recall moves by −0.008 to +0.007 (2–5/5 seeds ahead), AUROC drops by 0.02–0.04 (0/5), and
  attack recall falls sharply with √ / bal (−0.20 to −0.24, 0/5; −0.04 to −0.06 without weighting). It helps on single captures
  (1-1 0.91 → 0.98 with AUROC 0.95 → 0.98; 3-1 0.76 → 0.95) and hurts on others (42-1 0.73 → 0.63; 60-1 with 60 s context 0.68 → 0.38).
  The feature importances were not analysed further, since there is no overall gain to explain.
- **Attack recall is low for every model (0.47–0.79 at threshold 0.5, depending on model and weighting).** The attack test set consists of whole held-out captures, and
  IoT-23 attacks do not transfer between captures (§6.5: DDoS and Okiru recall 0 on held-out captures). Context features describe the
  held-out capture's traffic and lower it further. This is independent of the benign question, but it alone would fail the criterion.
- **The references reproduce §6.7** where the folds overlap: `rf-row` benign recall 43-1 0.000, 33-1 0.016, 35-1 0.014 and 1-1 0.92
  (§6.7: 0.000 / 0.01 / 0.02 / 0.80–0.97), although here the held-out capture's attack flows are also removed from training.
- **Expectations versus outcome:** "voting will not help" was right, for a different reason than predicted (the benign S0 flows are not
  from background hosts). "Context should help" was wrong.

- **Caveats:**
  1. The test has power only where the benign traffic is learnable. For 3 of the 20 captures the labels separate flows that are, by every
     available feature, the same behaviour of the same host. Those captures show the limit of the IoT-23 labels, not of the models.
  2. The label of one-packet S0 flows in IoT-23 is a labelling convention. Here it is shown directly: the same infected device sends both
     classes of S0 attempts. Results on IoT-23 benign recall (here, §6.5–§6.8, §6.16) should be read with this in mind.
  3. The fold mean weights all 20 captures equally, and most are small with easy benign traffic. Read the hard captures and the worst
     fold, not only the mean.
  4. Sampling caps benign at 20k flows per capture (43-1 has 20.6M), so absolute scores are not comparable with §6.6–§6.8.
- **Conclusion:** on IoT-23, neither voting nor past-only host context recognises the benign traffic of an unseen capture. In the hard
  captures that traffic is the infected device's own scan-like S0 flows, which no flow-level or host-context feature separates from its
  malicious flows. The recommended detector from §6.19 needs a qualifier: vote per host only when the host is not itself compromised.

### 6.22 Step 11: §6.20's 34-class gain without the block-split labels (added 2026-11-29; CICIoT2023, label task, 5 seeds)

`ssl_window.py --mode main --tasks label --drop-block 1` (`run_sslwin.sh` with `TAG=sslwin_dropblock`) → `results/sslwin_dropblock_s<seed>`;
`aggregate_dropblock.py` → `compare_dropblock.log`. `ssl_window.py` before this change: `ssl_window.py.bak_before_6.22`.

**Question.** §6.20's only neural gain over XGBoost was on the 34-class task at W = 100 (+0.040 ft, +0.037 scratch, 100% labels, 5/5 seeds).
17 of the 34 labels sit in < 4 capture files and get the in-file block split (§6.15 caveat 2), so their test windows come from the same
capture as their training windows. Is the gain a capture-fingerprinting artefact?

**Method.**
- `--drop-block 1` removes every window of the 17 block-split labels from pretraining, training and test, after `file_split`. The other
  17 labels (Benign, the DDoS/DoS TCP/UDP/SYN/ICMP/fragmentation floods and three Mirai labels) keep exactly the same whole-file holdout
  and the same windows as §6.20.
- Dropped: Backdoor_Malware, BrowserHijacking, CommandInjection, DDoS-HTTP_Flood, DDoS-SlowLoris, DNS_Spoofing, DictionaryBruteForce,
  DoS-HTTP_Flood, MITM-ArpSpoofing, Recon-HostDiscovery, Recon-OSScan, Recon-PingSweep, Recon-PortScan, SqlInjection,
  Uploading_Attack, VulnerabilityScan, XSS.
- Everything else as §6.20 main mode: W = 10 / 100, 1 / 10 / 100% labels, weighting none / √, `xgb` / `linear` / `ft` / `scratch`,
  seeds 42, 1, 2, 3, 4. Per-class F1 is now stored with every result.

**Macro-F1, 34 labels (§6.20) → 17 file-split labels** (mean over 5 seeds, std ≤ 0.022 on 17 labels; no weighting. √ gives the same pattern and is
listed in `compare_dropblock.log`):

| W | Labels | xgb | linear | ft | scratch |
|---|---|---|---|---|---|
| 10 | 1% | 0.648 → 0.870 | 0.634 → 0.839 | 0.632 → 0.810 | 0.588 → 0.794 |
| 10 | 10% | 0.700 → 0.892 | 0.681 → 0.861 | 0.704 → 0.884 | 0.658 → 0.844 |
| 10 | 100% | 0.741 → 0.902 | 0.694 → 0.865 | 0.752 → 0.900 | 0.737 → 0.893 |
| 100 | 1% | 0.662 → **0.924** | 0.658 → 0.894 | 0.666 → 0.893 | 0.628 → 0.867 |
| 100 | 10% | 0.740 → 0.951 | 0.732 → 0.918 | 0.755 → **0.955** | 0.747 → 0.948 |
| 100 | 100% | 0.782 → 0.960 ± 0.009 | 0.764 → 0.920 | 0.821 → **0.967 ± 0.008** | 0.818 → 0.963 ± 0.009 |

**Paired Δ macro-F1, 34 → 17 labels** [seeds > 0], none (√):
- **W = 100, 100% labels:**
  - ft − xgb +0.040 [5/5] → **+0.007 [5/5]** (√ +0.044 → +0.007 [5/5]);
  - scratch − xgb +0.037 [5/5] → **+0.003 [3/5]** (√ +0.034 → +0.003 [3/5]);
  - ft − scratch +0.003 [2/5] → +0.004 [5/5].
- **W = 100, 10% labels:** ft − xgb +0.015 → +0.003 [4/5]; scratch − xgb +0.008 → −0.003 [3/5].
- **1% labels, both W:** XGBoost is ahead of every network.
  - ft − xgb −0.031 / −0.028 (W = 100) and −0.059 / −0.060 (W = 10), [0/5];
  - scratch − xgb −0.057 to −0.075 [0/5].
- **ft − scratch (value of pretraining)** stays positive at few labels: 1% +0.013 to +0.030, 10% +0.004 to +0.040.
  At W = 10 it is 5/5 in every cell.
- **W = 10, 100% labels:** ft − xgb −0.002 [1/5] (√ −0.001 [2/5]).
- **linear − xgb:** −0.029 to −0.040 everywhere [0/5].

**Per class (W = 100, 100% labels, none; √ the same within 0.006):**
- The remaining network advantage sits in the TCP/SYN floods, the DoS-vs-DDoS pairs that need source counting (§6.15). ft − xgb / scratch − xgb:
  - DoS-SYN_Flood +0.039 / +0.050 (xgb 0.847);
  - DDoS-SYN_Flood +0.029 / +0.014 (xgb 0.765);
  - DoS/DDoS-TCP_Flood +0.016 to +0.019;
  - UDP floods +0.006 to +0.007.
- The networks lose a little on the Mirai GRE floods (−0.006 to −0.010). scratch loses DDoS-ACK_Fragmentation (−0.052; ft −0.001).
- 9 of the 17 labels are at F1 ≥ 0.99 for xgb, ft and scratch, so the task is close to solved. The macro-F1 differences come from the
  SYN/TCP/UDP floods, DDoS-SynonymousIP_Flood (ft +0.013) and, for scratch, DDoS-ACK_Fragmentation.
- At W = 10 the SYN floods go the other way: DDoS-SYN_Flood xgb 0.489 vs ft 0.452 and scratch 0.443.

**Verdict on §6.20's +0.04.**
- **Most of the absolute gain was on the block-split labels.** Macro-F1 averages the labels equally. If the 17 file-split labels gain
  about as much inside the 34-class model as they do alone (+0.007), the block-split labels carried ≈ 2 × 0.040 − 0.007 ≈ **+0.07** each
  for ft, and ≈ +0.07 for scratch. That is an approximation: the two runs train different classifiers.
- **On file-split labels the gain is small but consistent for the pretrained network:** ft +0.007 [5/5], scratch +0.003 [3/5].
- **The shrink is partly a ceiling effect.** XGBoost's remaining error is 0.218 on 34 labels and 0.040 on 17. In relative terms ft
  still removes ≈ 18% of XGBoost's error (0.040 / 0.218 vs 0.007 / 0.040); scratch drops from 17% to 8%.
- **So capture fingerprinting is not proven,** but the +0.04 can't be quoted as a generalising gain. The part that is measured under
  a whole-file split is +0.007. It sits in the SYN/TCP floods and only at W = 100.
- **Pretraining matters slightly more here than in §6.20:** ft − scratch +0.004 [5/5] vs +0.003 [2/5]. Pretraining doesn't change the
  conclusion: XGBoost on window aggregates is as good or better everywhere except this +0.007, and better at 1% labels.

**Caveats.**
1. Dropping the labels changes the task. What's left is mostly floods with whole-file holdout, so the result says nothing about
   Recon/Web/BruteForce/Spoofing under a fair split. Those labels have too few captures to test that way on CICIoT2023.
2. Windows are label-pure (§6.15 caveat 1), as in §6.20.

**Timing:** 0.61–0.64 h of model and pretraining time per seed (wall clock ≈ 38 min; 16:55–20:05 for 5 seeds, GP100 + cores 14-27).

**Conclusion:** without the in-capture labels, the network's 34-class advantage over the window XGBoost shrinks from +0.04 to
+0.007 (ft, 5/5) / +0.003 (scratch, 3/5). It is confined to the SYN/TCP floods at W = 100. The §6.20 conclusion stands, and is now firmer: on
windows, self-supervised pretraining improves a network over scratch but does not give a meaningful gain over XGBoost on aggregates.

### 6.23 Step 12: benign-only anomaly scores on windows – unseen benign capture and unseen attack category (added 2026-11-29; CICIoT2023, binary, 5 seeds)

`anomaly_window.py` (env `torch`; chain `wait_then_anom.sh` → `logs/run_anomwin.out`) → `results/anomwin_s<seed>`;
`aggregate_anomwin.py` → `compare_anomwin.log`.

**Question.** §6.19–§6.20 left one problem the trees don't solve: an unseen benign capture. Voting over per-flow XGBoost decisions
gets 0.83–0.90 benign recall on `BenignTraffic`; every network gets 0.28–0.61. §6.20 tested only classification heads. Does a score
fitted on **benign windows only** do better (part A)? And does it catch an attack category that is absent from training, where a
closed-set classifier can't (part B, the "unseen attacks" direction of §8)?

**Method.**
- Windows, preprocessing and encoder as §6.20: W = 100, label-pure, cap 10,000 windows per label, `rng = seed + W`; 159,903 windows
  (10,000 benign) for seed 42. −IAT −Number.
- **Benign-only scorers** (fitted on the training benign windows only; higher = more attack-like):
  - `iforest`: Isolation Forest (300 trees) on window aggregates;
  - `knn-agg`: mean distance to the k = 10 nearest training benign windows (standardised aggregates);
  - `flow-knn`: per flow, mean distance to the 10 nearest training benign flows, averaged over 25 random flows of the window
    ("voting without labels");
  - `ssl-recon`: set encoder pretrained on benign windows only (§6.20 mask + contrastive, 50 epochs); score = masked reconstruction
    error + mask BCE, averaged over 4 corruptions;
  - `ssl-knn`: the same encoder, distance to the 10 nearest training benign embeddings.
- **Supervised references:** window XGBoost (`xgb`) and per-flow XGBoost with mean-probability voting (`vote`, §6.19), threshold 0.5,
  weighting √ and bal (part A) or √ (part B).
- **Hybrids with vote:** `and` (attack only if vote and score both say attack), `or` (either), `rank` (mean of percentile ranks;
  ranking metrics only).
- **Thresholds without test data:** inner leave-one-benign-capture-out over the training benign captures; the 99th percentile of the
  held-out capture's scores, averaged over the inner folds.
- **Part A:** 4 folds, each holding out one benign capture with the attack test files of `file_split`. `BenignTraffic` is the hard one
  (§6.19).
- **Part B:** 7 folds, one per attack category (BruteForce, DDoS, DoS, Mirai, Recon, Spoofing, Web). Test = all windows of the
  held-out category + the `file_split` test of everything else; the category is absent from training. The benign reference is the
  3 training benign captures; the benign test windows come from the fourth (`BenignTraffic3`, ≈ 1,190 windows, for 4 seeds;
  `BenignTraffic1`, 2,677, for seed 1), never from `BenignTraffic`. The benign-only scorers don't depend on the fold, so they are
  fitted once.
- **Pre-registered** (before any result):
  - A: benign recall at 99% attack recall on `BenignTraffic` ≥ vote + 0.03 on ≥ 4/5 seeds, against every vote weighting;
  - B: held-out-category recall ≥ xgb + 0.2 with benign recall ≥ 0.9 on ≥ 3 of 7 categories;
  - expected: neither is met.
- Seeds 42, 1, 2, 3, 4.

**Part A, unseen benign capture** (mean over 5 seeds, std ≤ 0.036; fold mean over the 4 benign captures, and `BenignTraffic` alone;
thresholds: 0.5 for the supervised models, the inner 99th percentile for the scorers):

| Model | AUROC (fold mean) | benign R @ attack R 0.99 (fold mean) | `BenignTraffic` benign R @ 0.99 | `BenignTraffic` benign R | attack R (fold mean) |
|---|---|---|---|---|---|
| vote √ | 0.998 | 0.956 | **0.840** | 0.827 | 0.979 |
| vote bal | 0.998 | 0.955 | **0.840** | 0.898 | 0.972 |
| xgb √ | 0.998 | 0.942 | 0.770 | 0.361 | 0.997 |
| xgb bal | 0.998 | 0.940 | 0.761 | 0.384 | 0.996 |
| iforest | 0.994 | 0.881 | 0.725 | 0.917 | 0.939 |
| knn-agg | 0.994 | 0.816 | 0.819 | **0.984** | 0.948 |
| flow-knn | 0.992 | 0.806 | 0.530 | 0.843 | 0.950 |
| ssl-recon | 0.988 | 0.638 | 0.457 | 0.876 | 0.938 |
| ssl-knn | 0.980 | 0.175 | 0.419 | 0.900 | 0.935 |
| rank: vote √ + knn-agg | 0.997 | 0.924 | **0.845** | – | – |
| rank: vote bal + knn-agg | 0.997 | 0.921 | 0.844 | – | – |
| rank: vote bal + iforest | 0.997 | 0.928 | 0.830 | – | – |

**Criterion A** (`BenignTraffic`, benign R @ attack R 0.99 minus vote bal / vote √, paired [seeds > 0]):
- scorers alone: knn-agg −0.021 [0/5], iforest −0.115, flow-knn −0.310, ssl-recon −0.383, ssl-knn −0.422 (all 0/5);
- best hybrid: rank vote + knn-agg **+0.004 / +0.005 [5/5]**, consistent but far below +0.03; every other rank hybrid is negative
  (−0.010 to −0.100).
- **Criterion A: NOT met** (0 of 15 candidates).

**Thresholded hybrids on `BenignTraffic`** (Δ vs the vote they combine, [seeds > 0]):
- `and` raises benign recall at a cost in attack recall. Best: **and: vote √ + knn-agg** benign R 0.827 → **0.985** (+0.158 [5/5]),
  fold-mean attack R 0.979 → 0.947 (−0.032 [0/5]); with vote bal 0.898 → 0.986 (+0.087), attack R −0.025. iforest and ssl-knn give
  +0.05 to +0.11 at −0.03 to −0.04.
- `or` adds ≤ 0.004 attack recall and loses up to 0.058 benign recall: no use.

**Per attack category, part A** (attack recall at each model's threshold, fold mean): every model catches DDoS, DoS and Mirai
(≥ 0.97). The benign-only scorers miss the low-volume categories: Web 0.006–0.119 (xgb √ 0.887, vote √ 0.378), Spoofing 0.084–0.256
(xgb 0.993), Recon 0.236–0.388 (xgb 0.941), BruteForce 0.074–0.800 (xgb 1.000). This is where the `and` hybrid's attack-recall cost
comes from: those windows look like benign traffic to a density score.

**Part B, unseen attack category** (mean over 5 seeds; held-out-category recall at each model's threshold, benign recall 0.99–1.00 for
every model):

| Held-out category | xgb √ held-out R | vote √ held-out R | best candidate (benign R ≥ 0.9) | its held-out R | Δ vs xgb [seeds > 0] | passes |
|---|---|---|---|---|---|---|
| BruteForce | 0.569 | 0.308 | or: vote √ + ssl-recon | 0.709 | **+0.140 [5/5]** | no |
| DDoS | 1.000 | 1.000 | knn-agg | 1.000 | 0.000 | no |
| DoS | 1.000 | 1.000 | knn-agg | 1.000 | 0.000 | no |
| Mirai | 1.000 | 1.000 | knn-agg | 1.000 | 0.000 | no |
| Recon | 0.372 | 0.154 | or: vote √ + flow-knn | 0.312 | −0.060 [0/5] | no |
| Spoofing | 0.782 | 0.187 | or: vote √ + knn-agg | 0.389 | −0.393 [0/5] | no |
| Web | 0.749 | 0.151 | or: vote √ + ssl-knn | 0.197 | −0.552 [0/5] | no |

- The supervised window XGBoost already treats most of an unseen category as "not benign" (Spoofing 0.78, Web 0.75), because it
  learns the benign side tightly. Voting does much worse on unseen categories (0.15–0.31 outside the floods).
- **With an oracle threshold** (held-out recall at the test-benign 99th percentile), the scorers are ahead of xgb √ on two categories:
  knn-agg BruteForce 0.906 vs 0.832 (+0.07) and flow-knn Recon 0.806 vs 0.691 (+0.12). Both are < +0.2, and the inner-LOO thresholds
  don't realise them (benign recall 0.99–1.00, i.e. the thresholds are conservative on `BenignTraffic3`).
  Spoofing and Web stay behind xgb even with the oracle threshold (best 0.92 vs 0.96, 0.72 vs 0.96).
- Recall of the seen categories: scorers 0.83–0.98, `or` hybrids ≈ vote (0.97), xgb 0.99–1.00.
- **Criterion B: 0 / 7 categories (NOT met; needs ≥ 3).**

**Inner thresholds.** Relative std of the 99th-percentile thresholds across the inner benign captures (mean over folds and seeds):
iforest 0.07, ssl-recon 0.13, ssl-knn 0.25, flow-knn 0.37, knn-agg 0.48. The three training captures disagree strongly about where
"benign" ends for the kNN scores, so a percentile learned on them transfers poorly. On `BenignTraffic` the realised benign recall
ranges from 0.84 (flow-knn) to 0.98 (knn-agg); in part B it is 0.99–1.00 with low attack recall.

**Verdict.**
- **Unseen benign capture:** no benign-only score beats voting at a matched attack recall. The best, knn-agg on window aggregates, is
  0.021 behind; ranked together with voting it adds +0.005 (5/5). Voting over per-flow decisions remains the reference. The only
  practical gain is the `and` rule (vote and knn-agg must agree): `BenignTraffic` benign recall 0.83 → 0.985 for 3 points of attack
  recall, almost all on Web / Spoofing / Recon / BruteForce windows.
- **Unseen attack category:** a closed-set XGBoost is already a fair outlier detector here; the benign-only scores gain only on
  BruteForce (+0.14 at the inner threshold, 5/5) and lose badly on Spoofing and Web. Low-volume attacks look benign to a density
  score on these features.
- **SSL adds nothing as an anomaly score.** The benign-only set encoder is the worst scorer in part A (0.42–0.46 vs 0.82 for knn-agg
  on `BenignTraffic`, fold-mean AUROC 0.980–0.988 vs 0.994). Its one good cell (ssl-recon in the BruteForce `or` hybrid) is beaten by
  plain knn-agg under the oracle threshold. Together with §6.20 and §6.22, self-supervised pretraining has now not beaten a tree or
  kNN baseline on any CICIoT2023 window task tested.

**Caveats.**
1. Windows are label-pure (§6.15 caveat 1); on mixed traffic a benign window would contain attack flows.
2. There are only 4 benign captures, so each inner threshold is estimated from 3 captures and the outer fold count is 4.
3. Part B's benign test is one easy capture (`BenignTraffic3` / `BenignTraffic1`), never `BenignTraffic`, so its benign recall of
   0.99–1.00 is optimistic for every model.
4. "Unseen" means unseen category, not unseen tool or network; DoS and DDoS share flood types, so leaving one out tests little.
5. The thresholds use the 99th percentile of benign scores; another operating point changes the thresholded numbers but not AUROC
   or the @-recall metrics.

**Timing:** 0.28–0.29 h per seed (20:05–21:32 for 5 seeds, GP100 + cores 14-27); the benign-only scorers including the inner LOO take
≈ 4 min per fit set.

**Conclusion:** both pre-registered criteria fail, as expected. Benign-only scores (Isolation Forest, kNN on aggregates or flows,
benign-only SSL) don't beat per-flow voting on the unseen benign capture (best −0.02; rank hybrid +0.005), and don't catch unseen
attack categories better than the window XGBoost (0 / 7; best +0.14 on BruteForce). The usable result is the `and` rule with knn-agg,
a cheap way to trade 3 points of attack recall for +0.09 to +0.16 benign recall on the hard capture. SSL is the weakest scorer.

### 6.24 Step 13: learned per-destination context on mixed traffic (added 2026-11-30; BoT-IoT, 5 seeds)

`dstctx_ssl.py --set-size 128` (env `torch`; chain `run_dstctx.sh` → `logs/run_dstctx.out`) → `results/dstctx_s<seed>`;
`aggregate_dstctx.py` → `compare_dstctx.log`. Pre-registration: `prereg_6.24.md` (written before the run).

**Question.** §6.17–§6.18 found that the DoS vs DDoS signal on mixed traffic is a hand-made aggregate: how many distinct sources
and ports reach the same destination in the recent past. Can a set encoder learn this from the raw past-only flows to the
destination, (C1) replacing the aggregates, or (C2) adding to them? (C3) Does self-supervised pretraining on unlabelled context
sets help at few labels? This was the last §8 lead where SSL could plausibly beat the trees, because context is where the signal is.

**Method.**
- **Samples and split exactly as §6.18** (≤ 50,000 flows per label, `rng = seed`, `baselines.file_split`): 360,536 flows, 284,901 train /
  75,635 test for seed 42. The XGBoost references reproduce §6.18 to 4 decimals (seed 42, category √: row 0.8425, all1 0.9519).
- **Context set of a flow (causal):** the flows with the same `daddr` and `stime` in (t − 10 s, t], the flow itself included, the 128
  most recent of them, computed over all flows of the file before sampling. Token 0 is the flow itself. Median set size 128; 0.89 of
  the sets hit the cap (every seed).
- **Token features (45):** signed log1p of the 15 numeric flow features; log1p of the age (t − t_j, ms); same `saddr` / `sport` / `dport`
  as the query flow (0/1); one-hot of the 8 most frequent `proto` / `state` / `flgs` values + other.
- **Identities without values:** inside each set, `saddr`, `sport` and `dport` are replaced by per-set group codes, embedded after a
  fresh random relabelling at every forward pass. The network can test equality between tokens (i.e. count distinct values) but never
  sees an address or port value.
- **Encoder:** token MLP + 3 identity embeddings, 2 pre-norm Transformer layers (h = 128, 4 heads) with padding mask, LayerNorm;
  pooled = [token 0, masked mean, masked max] (384-d).
- **Pretraining** (labels unused, training flows only, 10 epochs, batch 256, AdamW 1e-3, cosine): masked-cell corruption (30%;
  predict the mask + reconstruct) on one view, InfoNCE (τ = 0.2) between two views that each keep token 0 and a random half of the
  other tokens. 15 min per seed on the GP100 (897–906 s), no NaN.
- **Methods** (category 5 and label 11; 1 / 10 / 100% of the training flows per class, ≥ 10 per class; √ weighting; same label subset
  for all):
  - `xgb:row` (flow features only), `xgb:row+dst` (+ trailing dst1 + dst10 aggregates, the hand-made per-destination counterpart),
    `xgb:row+all1` (+ slice1 + dst1 + src1, the §6.18 recommended setting), `xgb:row+all1+emb` (+ PCA-32 of the frozen pretrained
    embedding);
  - `scratch` (the set encoder from random initialisation), `ft` (pretrained, fine-tuned). Fixed budget: 15 epochs clipped to
    1,500–6,000 steps, final weights.
- **Metrics:** macro-F1; macro-F1 over the file-split labels only (Normal, DoS/DDoS TCP/UDP; the other 6 labels sit in < 4 files and
  get the in-file block split); per-class F1; DoS→DDoS / DDoS→DoS; benign recall.
- **Pre-registered:**
  - C1: ft or scratch ≥ xgb:row+dst, category, 100% labels, ≥ 4/5 seeds;
  - C2: xgb:row+all1+emb − xgb:row+all1 ≥ +0.01 on category or label, any label fraction, ≥ 4/5 seeds;
  - C3: ft − scratch > 0 at 1% labels on both tasks, ≥ 4/5 seeds;
  - expected: C1 fails or ties, C2 fails, C3 holds.

**Macro-F1** (mean ± std over 5 seeds; √ weighting):

| Task | Labels | xgb:row | xgb:row+dst | xgb:row+all1 | xgb:row+all1+emb | scratch | ft |
|---|---|---|---|---|---|---|---|
| category | 1% | 0.777 ± 0.035 | **0.929 ± 0.012** | 0.915 ± 0.010 | 0.918 ± 0.015 | 0.909 ± 0.009 | 0.847 ± 0.008 |
| category | 10% | 0.843 ± 0.035 | **0.949 ± 0.006** | 0.948 ± 0.002 | 0.947 ± 0.003 | 0.918 ± 0.007 | 0.855 ± 0.023 |
| category | 100% | 0.880 ± 0.020 | **0.957 ± 0.002** | 0.953 ± 0.002 | 0.954 ± 0.001 | 0.915 ± 0.009 | 0.889 ± 0.027 |
| label | 1% | 0.705 ± 0.011 | 0.812 ± 0.019 | **0.829 ± 0.011** | 0.822 ± 0.007 | 0.761 ± 0.016 | 0.750 ± 0.017 |
| label | 10% | 0.737 ± 0.014 | **0.878 ± 0.017** | 0.866 ± 0.021 | 0.873 ± 0.016 | 0.776 ± 0.019 | 0.770 ± 0.013 |
| label | 100% | 0.747 ± 0.009 | **0.895 ± 0.009** | 0.887 ± 0.003 | 0.888 ± 0.008 | 0.792 ± 0.035 | 0.775 ± 0.028 |

**Macro-F1 over the file-split labels only** (Normal, DoS/DDoS TCP/UDP):

| Task | Labels | xgb:row | xgb:row+dst | xgb:row+all1 | xgb:row+all1+emb | scratch | ft |
|---|---|---|---|---|---|---|---|
| category | 1% | 0.828 | 0.914 | **0.921** | 0.917 | 0.867 | 0.792 |
| category | 10% | 0.862 | **0.940** | 0.932 | 0.931 | 0.881 | 0.796 |
| category | 100% | 0.869 | **0.947** | 0.936 | 0.937 | 0.888 | 0.844 |
| label | 1% | 0.876 | 0.975 | 0.976 | **0.978** | 0.896 | 0.897 |
| label | 10% | 0.891 | 0.989 | **0.990** | **0.990** | 0.906 | 0.925 |
| label | 100% | 0.896 | 0.992 | 0.992 | **0.993** | 0.915 | 0.931 |

The ordering does not change once the block-split HTTP / Recon / Theft labels are removed; the networks' gap to the aggregates
grows on the category task (scratch −0.047 to −0.060) and stays large on the label task (−0.077 to −0.082).

**Paired Δ macro-F1** [seeds > 0 / 5]:
- learned vs hand per-destination aggregates: ft − xgb:row+dst −0.062 to −0.120 [0/5 in every cell]; scratch − xgb:row+dst −0.020 to
  −0.104 [0/5 in 5 cells, 1/5 in label 1%];
- learned vs the §6.18 setting: ft − xgb:row+all1 −0.064 to −0.111 [0/5 in every cell];
- embedding on top of the aggregates: xgb:row+all1+emb − xgb:row+all1 −0.007 to +0.007 [1/5 to 4/5];
- pretraining: ft − scratch −0.026 to −0.063 on category [0/5 in every cell]; −0.006 to −0.016 on label [1/5 to 3/5]. On the file-split
  labels of the label task it is positive: +0.019 (10%) and +0.016 (100%) [5/5], +0.001 at 1% [3/5];
- context itself (reference): xgb:row+dst − xgb:row +0.078 to +0.152, xgb:row+all1 − xgb:row +0.073 to +0.139 [5/5 in every cell].

**Criteria:**
- C1: **not met** (ft 0/5, scratch 0/5 seeds ≥ xgb:row+dst on category at 100%; 0.889 / 0.915 vs 0.957).
- C2: **not met** (no cell with emb − all1 ≥ +0.01 on ≥ 4/5 seeds; best label 10% 3/5, category 1% 1/5).
- C3: **not met** (ft − scratch at 1%: category −0.061 [0/5], label −0.011 [1/5]). This was expected to hold.

**DoS vs DDoS** (category task, DoS→DDoS / DDoS→DoS, mean over seeds):

| Labels | xgb:row | xgb:row+dst | xgb:row+all1 | xgb:row+all1+emb | scratch | ft |
|---|---|---|---|---|---|---|
| 1% | 0.165 / 0.205 | 0.042 / 0.116 | 0.064 / 0.085 | 0.055 / 0.099 | 0.053 / 0.281 | 0.109 / 0.182 |
| 10% | 0.161 / 0.197 | 0.033 / 0.109 | 0.073 / 0.078 | 0.069 / 0.086 | 0.046 / 0.275 | 0.094 / 0.185 |
| 100% | 0.173 / 0.179 | 0.037 / 0.105 | 0.070 / 0.082 | 0.069 / 0.083 | 0.048 / 0.259 | 0.093 / 0.177 |

The network from scratch learns the "many sources → DDoS" direction almost as well as the hand-made per-destination counts
(DoS→DDoS 0.048 vs 0.037), but labels real DDoS as DoS more often than the flow-only model (0.26–0.28 vs 0.18–0.21). A plausible
reason is the cap: 89% of the sets are full, so during a flood the set covers only the last 128 flows and the flood's rate, which the
aggregates see as a count over the whole 1 s / 10 s window, is visible to the network only through the token ages. Pretraining
halves the DDoS→DoS error (0.177) but doubles DoS→DDoS (0.093). Benign recall is 0.93–0.996 for every method (≥ 0.99 at 10–100%).

**Per class (category, 100% labels; F1):** DDoS 0.825 (scratch) / 0.850 (ft) vs 0.924 (row+dst); DoS 0.871 / 0.876 vs 0.935; Theft
0.918 / 0.917 vs 0.948–0.982; Reconnaissance 0.994 / 0.997, on par with row+dst (0.997). `ft` loses on Normal (F1 0.806 vs 0.967 scratch and 0.984
row+dst) at the same benign recall (0.996), i.e. it labels attack flows as Normal. On the label task the networks lose most on
DDoS_HTTP (0.25 / 0.35 vs 0.47–0.50) and Theft_Data_Exfiltration (0.41 / 0.13 vs 0.72–0.74), and on the UDP / TCP floods
(0.87–0.95 vs 0.99–1.00).

**Verdict.**
- **C1: the counts cannot be replaced by a learned set encoder at this budget.** Over the raw past-only flows to the destination, with
  equality-only identities, the encoder recovers most of the context gain over the flow alone (category 100%: 0.880 → 0.915, i.e.
  ≈ 45% of the +0.077 the aggregates give; DoS→DDoS 0.173 → 0.048), but stays 0.04 behind XGBoost on the hand-made counts on 5/5 seeds,
  and 0.10 behind on the 11-class task.
- **C2: the learned embedding adds nothing to the aggregates** (|Δ| ≤ 0.007, never ≥ +0.01 on 4/5 seeds). Whatever the encoder learns,
  the hand-made aggregates already contain it.
- **C3: pretraining hurts here on the category task** (−0.03 to −0.06, 0/5) and is mixed on the label task (slightly negative overall,
  +0.016 to +0.019 [5/5] on the file-split labels at 10–100%). The likely reason is the pretext task: the contrastive views keep a random
  half of the context tokens, which changes exactly the distinct-source and rate counts that separate DoS from DDoS, so invariance to
  the views teaches the encoder to ignore them. Masked reconstruction of cell values does not target counts either.
- **Overall:** with §6.11–§6.23, SSL has now been tested on single flows, label-pure windows, benign-only anomaly scores and learned
  per-destination context on mixed traffic. It has not beaten XGBoost on hand-made aggregates in any setting, and here, where context is
  the whole signal, pretraining is worse than random initialisation.

**Caveats.**
1. One architecture and one SSL recipe, without tuning (10 pretraining epochs, h = 128, 2 layers, set size 128).
2. The set is capped at the 128 most recent flows, while the hand aggregates count the whole 1 s / 10 s window; 0.89 of the sets are
   full, so during floods the network sees a shorter time span than the aggregates. Absolute counts beyond 128 are visible only
   through the token ages. A larger cap or a count token might close part of the gap.
3. Caveats 2 and 3 of §6.17 apply (block-split labels; DoS and DDoS in separate phases of one testbed).
4. The embedding enters XGBoost as PCA-32 (0.935 of the variance, seed 42); the full 384-d embedding was not tried (§6.13 showed dense
   embeddings dilute XGBoost's column sampling).
5. A pretext task built for counting (predict the number of distinct sources / ports of the set, or contrast sets of different
   destinations instead of halves of one set) was not tried.

**Timing:** 0.77 h per seed (context ≈ 5.5 min, pretraining 15 min, downstream ≈ 25 min); 22:11–02:03 for 5 seeds, GP100 + cores 14-27.

**Conclusion:** all three pre-registered criteria fail, C3 against expectation. A set encoder over the raw past-only flows to a
destination learns part of the per-destination signal (DoS→DDoS 0.17 → 0.05) but stays behind XGBoost on the hand-made counts on every
seed and in every cell (category −0.04, label −0.10 at 100%), its embedding adds nothing to them, and self-supervised pretraining makes
it worse on the category task. For mixed traffic the recommendation of §6.18 stands: compute the per-destination counts by hand.

---

### 6.25 Step 14: a published SSL detector under our protocol – Anomal-E on UNSW-NB15 and IoT-23 (added 2026-12-04; 5 seeds)

`anomale.py` (env `torch`; chain `run_anomale.sh` → `logs/run_anomale.out`) → `results/anomale_<dataset>_s<seed>`;
`aggregate_anomale.py` → `compare_anomale.log`. Pre-registration: `prereg_anomale.md` (written before the real runs; only
smoke / timing runs had been seen). Asked for by the 2026-12-03 reviewer pass (step 3): show that our negative SSL results are not an
artefact of our own SSL implementations.

**Method chosen.** Anomal-E (Caville, Lo, Layeghy, Portmann, Knowledge-Based Systems 258:110030, 2022), a widely cited
self-supervised GNN NIDS with public code (github.com/waimorris/Anomal-E @60510826, one notebook, DGL). It needs IP addresses,
so it runs on UNSW-NB15 (the family of its own NF-UNSW-NB15-v2 benchmark) and IoT-23, not on CICIoT2023 (no IPs).

**Port.** DGL does not install on CentOS 7 / glibc 2.17, so the notebook was ported 1:1 to PyTorch:
- graph: nodes = IP addresses (ports dropped, as in the notebook), each flow an edge, the multigraph made directed (u→v and v→u),
  node features = ones, edge features = flow features after a row-wise L2 `Normalizer`;
- one E-GraphSAGE layer: mean of incoming edge features, `ReLU(W_apply[1, h_neigh])` (128-d); edge embedding `W_edge[h_u, h_v]`
  (256-d). **The edge embedding contains no feature of the flow itself, only the two hosts' neighbourhood means**, so every flow
  between the same two hosts gets the same vector;
- Deep Graph Infomax: corruption = permutation of edge features, summary = sigmoid of the mean edge embedding, bilinear
  discriminator, BCE; Adam 1e-3, 4,000 full-batch epochs, best-loss weights;
- detectors (PyOD 3.6.9 / sklearn): Isolation Forest, HBOS, PCA, CBLOF.
- Implementation checks: the per-node form `W1 h_u + W2 h_v + b` equals the concatenated `W_edge[h_u, h_v]` to 1e-6; the CSR mean and
  gather equal `index_add` (gradients identical); 4.4× faster than the first port (atomic adds into 49 nodes were the bottleneck).

**What the published protocol does** (read from the notebook):
1. stratified *random* 70/30 row split;
2. categoricals target-encoded **with the attack label** (`category_encoders.TargetEncoder` fitted on `y_train.Label`);
3. detector hyperparameters **and contamination chosen by best macro-F1 on the test set** (grids of 4–6 × 6 settings);
4. both directions of every test flow scored, so each test flow counts twice for the embedding, once for raw features.

**Protocols run (same rows, 1 M flows per seed, seeds 42, 1, 2, 3, 4):**
- *pub*: as above (1–4).
- *ours*: `baselines.file_split` with test cap 0.3 (whole capture files held out); label-free ordinal encoding from training rows;
  fixed detector settings (IF 100 trees, HBOS 10 bins, PCA 10 components, CBLOF 8 clusters, fallback 10/5/3/2 only if it raises);
  each flow scored once (forward edge); threshold-free metrics.
- Inputs to the same detectors: `raw`, `anomale`, `untrained` (same encoder, initial weights), `ctx` (mean edge features at u and at v,
  no learning), `raw+ctx`; detectors fitted on ≤ 200k benign training edges (the paper's headline) or on ≤ 200k of all training edges.
  Supervised reference: XGBoost (binary, √ weighting, 200 rounds) on raw and raw+ctx (ours only).
- Pre-registered (benign-fitted, mean over the 4 detectors, paired by seed, ≥ 4/5): H1 replication (pub: anomale > raw, best-on-test
  macro-F1); H2 the anomale − raw AUROC gain is smaller under ours; H3 ctx ≥ anomale − 0.01 AUROC (ours); H4 |anomale − untrained|
  < 0.01 (ours); H5 XGBoost(raw) > best self-supervised cell + 0.05 AUROC.

**Results – UNSW-NB15** (5/5 seeds; graph has only 46–49 IP nodes, DGI loss reaches 0.0000 on every run; ours ≈ 11 min, pub ≈ 24 min
per seed). Benign-fitted detectors, AUROC mean of 4 detectors [95% CI over seeds]:

| input | pub | ours |
|---|---|---|
| raw | 0.550 [0.547, 0.554] | 0.547 [0.522, 0.572] |
| anomale (DGI-trained) | 0.937 [0.934, 0.940] | 0.894 [0.834, 0.955] |
| untrained encoder | 0.940 [0.938, 0.941] | 0.900 [0.821, 0.979] |
| ctx (neighbourhood means, no learning) | 0.937 [0.924, 0.950] | 0.900 [0.874, 0.926] |
| raw+ctx | 0.886 [0.860, 0.913] | 0.890 [0.835, 0.945] |
| supervised XGBoost(raw) | – | 0.999 [0.999, 1.000] |

- **H1 holds (replication):** pub, best-on-test macro-F1 anomale 0.789 vs raw 0.567, +0.223 [+0.217, +0.228] (5/5); every detector
  gains (IF +0.070, HBOS +0.287, PCA +0.244, CBLOF +0.289). The published claim reproduces under the published protocol.
- **H2 holds by the pre-registered rule, but weakly:** anomale − raw AUROC gain pub +0.387 [+0.382, +0.391], ours +0.347
  [+0.270, +0.425]; difference −0.039 [−0.119, +0.040] (4/5 smaller). The interval contains 0. On this dataset, the protocol change
  mostly widens the spread across seeds rather than removing the gain.
- **H3 holds:** ctx − anomale +0.006 [−0.071, +0.082] (4/5 ≥ −0.01). The parameter-free neighbourhood means do as well as the learned
  embedding (also under pub: 0.937 vs 0.937).
- **H4 fails as stated, in the direction of "training does not help":** anomale − untrained −0.006 [−0.040, +0.028]; per seed
  −0.027, −0.019, 0.000, +0.039, −0.023 (untrained higher in 3/5, tied in 1). |Δ| < 0.01 only in 1/5, so the per-seed equality
  criterion fails because of seed noise, not because DGI adds anything.
- **H5 fails as stated:** XGBoost(raw) − best self-supervised cell (max over 5 inputs × 2 fits × 4 detectors per seed, i.e. picked on
  test) +0.025 [+0.020, +0.031] (5/5), below the pre-registered +0.05 margin. *Not pre-registered (secondary):* at the operating points
  the gap is large. Attack recall at 99% benign recall is XGBoost 0.976 [0.958, 0.993] against ≤ 0.08 (mean of 4) for every
  self-supervised input. Benign recall at 99% attack recall is 0.985 against ≤ 0.84.
- Where the gain comes from: raw-feature detectors are near chance or inverted (HBOS 0.43, CBLOF 0.20 AUROC). With ~48 hosts, the
  edge embedding is a lookup on the host pair, so the detector learns "which host pairs are benign". The parameter-free ctx shows the
  same thing, and an untrained encoder already provides it.
- Side note: XGBoost(raw+ctx) is worse than raw under the file split. Attack R@benign R 0.99 falls to 0.618 [0.102, 1.134] and
  macro-F1 to 0.791 [0.515, 1.066], because test-graph context differs from training-graph context.

**Results – IoT-23** (5/5 seeds; seed 2 first crashed in the pub split because a single singleton label left a one-row `_rare`
stratum, so the lone row now goes to the majority class; rerun 2026-12-03 23:50 – 00:45. Graph: ~740k IP nodes for ~750k training flows,
because most scan targets appear once. DGI loss stays at chance (1.38) in 4/5 *ours* runs, seed 3 reaches 0.0002; *pub* reaches
0.17–0.38. *Ours* test sets are 88–98% attack, pub 90.5%. ≈ 24 min ours + 31 min pub per seed.)

| input | pub | ours |
|---|---|---|
| raw | 0.527 [0.524, 0.529] | 0.195 [−0.023, 0.413] |
| anomale (DGI-trained) | 0.680 [0.668, 0.693] | 0.226 [−0.058, 0.511] |
| untrained encoder | 0.610 [0.580, 0.640] | 0.177 [−0.016, 0.370] |
| ctx | 0.588 [0.554, 0.622] | 0.167 [−0.045, 0.379] |
| supervised XGBoost(raw) | – | 0.510 [0.179, 0.840] |

- **H1 holds:** best-on-test macro-F1 anomale 0.383 vs raw 0.337, +0.046 [+0.029, +0.063] (5/5). Much smaller than on UNSW-NB15.
- **H2 holds, clearly:** anomale − raw AUROC gain pub +0.153 [+0.142, +0.165], ours +0.031 [−0.058, +0.121]; difference
  −0.122 [−0.211, −0.033] (4/5 smaller).
- **H3 fails:** ctx − anomale −0.059 [−0.169, +0.050] (1/5 ≥ −0.01). **H4 fails:** anomale − untrained +0.049 [−0.055, +0.153] (3/5).
  Under *ours* every benign-fitted self-supervised input ranks attacks *below* benign (AUROC 0.17–0.23), and benign recall at 99% attack
  recall is 0.000–0.005. H3 and H4 here compare scorers that are all inverted, so their failure says nothing for or against DGI.
  Under *pub* (random split) DGI training does help on IoT-23: anomale 0.680 vs untrained 0.610 vs ctx 0.588 (non-overlapping CIs). That
  gain disappears once whole captures are held out.
- **H5 holds:** XGBoost(raw) − best self-supervised cell +0.216 [+0.141, +0.291] (5/5). The best self-supervised cell is itself below
  0.5, and XGBoost is at chance (0.510 [0.179, 0.840]), consistent with §6.5–§6.8 and §6.21: IoT-23 does not generalise across captures
  per flow for any model. XGBoost(raw+ctx) ranks better (AUROC 0.798) but its default-threshold macro-F1 falls (0.325).
- Why inverted: the held-out captures' benign flows are the infected devices' own one-packet attempts (§6.21), while training benign
  traffic is mostly honeypot / normal-device traffic, so "unlike training benign" means *benign* on the test captures.

**Pre-registered summary**

| | UNSW-NB15 | IoT-23 |
|---|---|---|
| H1 replication (pub) | holds, +0.223 (5/5) | holds, +0.046 (5/5) |
| H2 smaller gain under ours | holds by rule, −0.039 [−0.119, +0.040] | holds, −0.122 [−0.211, −0.033] |
| H3 ctx ≥ anomale − 0.01 | holds, +0.006 (4/5) | fails, −0.059 (1/5); all inputs inverted |
| H4 anomale ≈ untrained | fails, −0.006 (untrained ≥ trained in 3/5, 1 tie) | fails, +0.049 (3/5); all inputs inverted |
| H5 XGBoost > best SSL + 0.05 | fails, +0.025 (5/5); at benign R 0.99 attack R 0.976 vs ≤ 0.08 | holds, +0.216 (5/5); both near/below chance |

**Timing:** UNSW-NB15 ≈ 35 min per seed, IoT-23 ≈ 55 min per seed; 2026-12-03 16:48 – 2026-12-04 00:45 (incl. the seed 2 rerun),
GP100 + cores 14-27.

**Conclusion:** the published Anomal-E result reproduces under its own protocol on both datasets (H1). It does not survive as evidence
that self-supervised *representation learning* helps. On UNSW-NB15 (~48 hosts) the whole gain is host-pair context: an untrained
encoder and the parameter-free neighbourhood means match the DGI embedding (0.900 / 0.900 vs 0.894 AUROC). Supervised XGBoost on raw
features catches 0.976 of attacks at 99% benign recall against ≤ 0.08 for any self-supervised input. On IoT-23 DGI training helps only
under the random split (+0.07 over untrained). With whole captures held out, every benign-fitted scorer is inverted (AUROC ≤ 0.23), and
the pub → ours gain shrinks by −0.12 (CI excludes 0). This is the paper's thesis on a published method: the useful signal is context
that can be computed without learning, and the published gains depend on a random split, a target-encoded label and test-set
selection.

---

### 6.26 Step 15: a timestamped DoS/DDoS dataset – CIC IoT-DIAD 2024, per-flow relabelling, held-out captures and capture-label leakage (added 2026-12-04; 5 seeds)

`build_diad.py` → `~/datasets/CIC-IoT-DIAD-2024.parquet`; `diad_window.py` (A) and `diad_leak.py` (B), chain `run_diad.sh` →
`logs/run_diad.out`, `results/diad{win,leak}_s<seed>`; `aggregate_diad.py` → `logs/compare_diad.log`. Pre-registration:
`prereg_diad.md` (written after the descriptive data checks `diad_purity.py` / `diad_pairs.py` / `diad_pairrule.py`, before any model
was trained). Asked for by the 2026-12-03 reviewer pass (step 4): a realistic, timestamped DoS/DDoS dataset in which context can be
computed the deployable way (past-only, from real timestamps and hosts), which CICIoT2023 does not allow.

**Data.** CIC IoT-DIAD 2024 (Rabbani et al., IEEE IoT Journal 2024), "Anomaly Detection – Flow Based features": 132 CICFlowMeter CSVs,
one per capture, 14.66 GB, downloaded from the CIC site after registration and copied to `~/datasets/CIC-IoT-DIAD-2024/` (SHA-256 of
all 133 files identical on desktop and server: `diad_sha256_{desktop,server}.txt`). Parquet: 27,809,999 flows, 127 captures (the
5 one-flow `DoS-TCP_Flood*` files dropped), 77 features, 1.89 GB.

**What the data check found (before modelling):**
1. The CSV `Label` column is always `NeedManualLabel`; the only label is the capture's file name.
2. **Captures are not label-pure.** In the high-volume floods one attacker (or a set of bots) sends 40–98% of the flows; in the ICMP
   flood / fragmentation, Mirai, web, brute-force and spoofing captures the busiest hosts are the gateway and the benign captures' own
   devices (58–93% of flows in most ICMP-fragmentation captures belong to host pairs that also occur in benign captures).
3. The 4 benign captures are from 7–8 Oct 2022, the attack captures from Jul 2022 – Feb 2023: date is confounded with the label.
4. IP addresses don't identify devices across days (.66 is a normal host in the benign captures and the flooder in DoS-HTTP/SYN).

**Relabelling (fixed before training).** Only the 5 families whose attack traffic can be isolated are used as "clean": DoS-SYN_Flood
(8 captures), DoS-UDP_Flood (15), DoS-HTTP_Flood (2), DDoS-ACK_Fragmentation (13), DDoS-HTTP_Flood (1). An *attack pair* is an
unordered pair of internal hosts (not gateway, not broadcast) with ≥ 1% of the capture's flows and < 0.5% of the flows of every benign
capture; its flows are attacks, everything else in the capture is benign *background*. The rule marks 82–99.5% of the high-volume
captures and 39–66% of the low-rate DoS-UDP_Flood8–16 captures as attack, and 0% of the benign captures.

**A – held-out captures, past-only context, voting** (§6.21 design; clean captures only; ≤ 200k flows per attack label, 20k benign per
capture; held-out attack captures from `file_split --test-cap 0.3`, all their sampled flows in test; 4 folds = leave one benign capture
out). Two kinds of benign test flow: *bg* = background of held-out attack captures (mixed traffic), *cap* = the held-out benign capture.
*Mixed-source* = benign flows whose source's past-only window also
holds attack flows (§6.21). Context: §6.21 statistics over slice / src / dst for D = 1, 10, 60 s, SYN/RST/FIN shares in place of Zeek states.

Weighting √, mean over the 4 folds per seed, 95% CI over 5 seeds:

| model | attack R | benign R bg | benign R cap | AUROC bg | benign R @ attack R 0.99, bg | benign R, mixed-source flows |
|---|---|---|---|---|---|---|
| xgb-row | 0.899 [0.829, 0.968] | 0.918 [0.888, 0.947] | 0.990 | 0.972 | 0.772 [0.623, 0.920] | 0.498 [0.356, 0.640] |
| rf-row | 0.833 | 0.915 | 0.995 | 0.947 | 0.407 [−0.068, 0.883] | 0.690 |
| xgb-vote | 0.910 | 0.928 | 0.999 | 0.975 | 0.749 | 0.378 [0.276, 0.479] |
| rf-vote | 0.854 | 0.923 | 0.999 | 0.966 | 0.799 | 0.564 |
| ctx-src10 | 0.915 | **0.940** [0.916, 0.963] | 1.000 | 0.987 | 0.884 [0.866, 0.901] | 0.632 |
| ctx-all10 | 0.905 | 0.929 | 1.000 | 0.984 | 0.862 [0.831, 0.893] | **0.673** |
| ctx-all60 | 0.980 [0.972, 0.988] | 0.918 | 1.000 | **0.993** | 0.890 | 0.506 |
| ens | **0.982** [0.977, 0.987] | 0.927 | 1.000 | 0.988 | **0.907** [0.883, 0.932] | 0.535 |

None / bal weighting: same picture (differences ≤ 0.02 except rf-row's unstable operating point). Per fold the held-out benign capture
is easy for every model (xgb-row 0.987–0.995, context and vote ≥ 0.998); the hard benign flows are the background of attack captures.

Per seed, benign R @ attack R 0.99 on bg (xgb-row / ctx-all10 / ens): 42: 0.624 / 0.880 / 0.917; 1: 0.854 / 0.872 / 0.907;
2: 0.844 / 0.822 / 0.876; 3: 0.660 / 0.852 / 0.929; 4: 0.877 / 0.883 / 0.908. Context does not add much where the per-flow model is
good, but it removes the collapses (seeds 42 and 3).

Paired differences to xgb-row (√): ctx-src10 benign R bg +0.022 [+0.000, +0.043] (5/5), AUROC bg +0.015 [+0.005, +0.026] (5/5),
mixed-source benign R +0.133 [+0.052, +0.215] (5/5); ctx-all60 attack R +0.081 [+0.007, +0.156] (5/5), AUROC bg +0.021
[+0.009, +0.033] (5/5); ens attack R +0.083 [+0.014, +0.152] (5/5); xgb-vote benign R bg +0.010 [+0.008, +0.011] (5/5) but
mixed-source benign R −0.120 [−0.177, −0.064] (0/5).

**B – does the per-capture label leak through non-attack traffic?** (`diad_leak.py`; 30% of each clean family's captures held out,
one benign capture per fold, XGBoost 100 rounds.)

| analysis | AUROC | flagged: held-out benign capture | flagged: held-out attack-capture background |
|---|---|---|---|
| B1 benign captures vs background (no attack host) of clean attack captures | **0.895** [0.887, 0.904] | 0.169 | 0.829 |
| B1-pib, background restricted to host pairs that occur in benign captures | 0.942 [0.935, 0.949] | 0.157 | 0.884 |
| B1-other, non-clean attack captures, host pairs seen in benign captures | 0.889 [0.884, 0.894] | 0.172 | 0.859 |

B1 AUROC per held-out benign capture: `BenignTraffic` 0.735, the other three 0.943–0.952. Most important features (top 3 over
20 fold × seed fits): `Flow IAT Min` (16), `Packet Length Min` (15), `Bwd Packet Length Min` (6), `ACK Flag Count` (5): timing and
minimum sizes, consistent with the attack changing the network conditions that ordinary flows see, not with different devices
(the pair-restricted B1-pib is *more* separable).

| B2 (same clean captures, held-out) | flagged benign capture | flagged background | flagged background of attack hosts | attack recall |
|---|---|---|---|---|
| trained on per-capture label | 0.221 [0.216, 0.227] | **0.872** [0.843, 0.900] | 0.959 | 1.000 |
| trained on per-flow label (our relabelling) | 0.000 | **0.002** [0.001, 0.002] | 0.371 | 0.937 [0.860, 1.014] |

**Pre-registered summary** (√; mean and ≥ 4/5 seeds)

| hypothesis | result | verdict |
|---|---|---|
| HA1 xgb-row attack R ≥ 0.95 and AUROC cap ≥ 0.99 | attack R 0.899 [0.829, 0.968] (≥ 0.95 in 1/5), AUROC cap 0.995 | **fails** (attack recall) |
| HA2 benign R bg < benign R cap − 0.05 (xgb-row) | −0.072 [−0.102, −0.043], 4/5 | **holds** |
| HA3 ctx-all10 − xgb-row benign R @ attack R 0.99 on bg ≥ +0.02 | +0.090 [−0.065, +0.245]; > 0 in 4/5, ≥ 0.02 in 2/5 | **fails** (per-seed rule) |
| HA4 xgb-vote < xgb-row benign R on bg | +0.010 [+0.008, +0.011], 0/5 | **fails** (voting helps slightly overall; hurts on mixed-source flows, −0.120, 0/5) |
| HB1 B1 AUROC ≥ 0.75 | 0.895 [0.887, 0.904], 5/5 | **holds** |
| HB2 capture label flags ≥ 50% of bg, flow label ≤ 20% | 0.872 vs 0.002, 5/5 | **holds** |

**Timing:** ≈ 25 min per seed (B ≈ 2 min, A ≈ 23 min, context build ≈ 8 min of it); 2026-12-04 10:32–12:39, cores 14-27.

**Conclusion.** (1) The dataset's own labels are per capture, and they leak: a per-flow model separates ordinary background traffic
of attack captures from benign captures at AUROC 0.90 (0.94 for host pairs that also occur in benign captures), and a model trained on
the capture label flags 87% of the background and 22% of an unseen benign capture as attack. Relabelling per flow removes this
(0.2% / 0.0%). Any per-flow result on CIC IoT-DIAD 2024 with capture-level labels measures capture identity as much as attacks.
(2) With per-flow labels and whole captures held out, the unseen benign capture is easy (≥ 0.99), but the benign background of
unseen attack captures is not (0.918, HA2). Past-only context makes the detector more stable rather than uniformly better: AUROC on
the background +0.013 to +0.021 (5/5), attack recall +0.08 with 60 s context (5/5), and benign recall at 99% attack recall 0.82–0.93
on every seed against 0.62–0.88 for the per-flow model; the pre-registered +0.02 margin is met on only 2/5 seeds, so HA3 fails.
(3) Voting replicates §6.21's mechanism, not its sign: it helps slightly overall but costs 0.12 benign recall on benign flows from
hosts that also send attack flows. (4) HA1 fails: per-flow flood detection does not fully transfer across captures (0.90 attack
recall); 60 s context lifts it to 0.98.

**Caveats.** The relabelling is a heuristic (host-pair volume); attack flows of a pair with < 1% of a capture's flows count as
background, and normal flows between two hosts that also flood each other count as attack. In A, bg includes benign flows of
attack hosts with other partners; the "background" of B1 / B2 excludes them (B2 reports them separately). Only 5 of the dataset's families can be relabelled this way; the ICMP, Mirai, web, spoofing, recon and brute-force
captures are only used in B1-other. The four benign captures come from two days, so the unseen benign capture is close to training.

---

### 6.27 Step 16: tuned and modern tabular baselines – Optuna-tuned XGBoost / LightGBM / CatBoost, FT-Transformer, TabPFN-2 (added 2026-12-05; 5 seeds)

`tuned_baselines.py` (env `tab`, §2), chain `run_tuned.sh` → `logs/run_tuned.out`, `results/tuned_{cpu,gpu}_s<seed>`;
`aggregate_tuned.py` → `logs/compare_tuned.log`. Pre-registration: `prereg_tuned.md` (written after smoke tests on a 100k-row
sample only). Asked for by the 2026-12-03 reviewer pass (step 5): is the XGBoost that every SSL comparison is made against a
strawman, and do modern tabular models change the picture?

**Setting.** Exactly the rows and splits of the SSL single-flow table (§6.12, paper Table `tab:ssl-flow`): CICIoT2023, 2M-row sample,
`IAT` and `Number` dropped, whole-file test split, nested whole-file validation split (seed + 1000), label subsets 1 / 10 / 100%
drawn as in `scarf.py`; category (8) and label (34) tasks, 6 cells, seeds 42, 1, 2, 3, 4. Row pairing check: `xgb-default[sqrt]`
here reproduces the table's XGBoost column to three decimals in all 6 cells (0.608 / 0.640 / 0.680, 0.515 / 0.561 / 0.584).

**Models.**
- `xgb-default`: the table's XGBoost (depth 8, lr 0.1, ≤ 1000 rounds, early stopping 30 on validation); both weightings, and the one
  with the better validation score (`xgb-default`).
- `xgb-tuned`, `lgbm-tuned`, `cat-tuned`: Optuna TPE (seeded), 25 trials or 15 min per model and cell; objective = validation
  macro-F1; class weight (none / √) is part of the search. Spaces: XGBoost depth 3–12, lr 0.01–0.3, min_child_weight, subsample,
  colsample, λ, α, γ; LightGBM num_leaves 15–511, lr, min_child_samples, subsample, colsample, λ, α; CatBoost depth 4–10, lr,
  l2_leaf_reg, random_strength, Bernoulli subsample. Up to 2000 rounds, early stopping 50 on validation. Trials fit on ≤ 300k
  stratified fit rows (only the 100% cells are subsampled); the chosen setting is refitted on all fit rows. The best *test* score
  over the trials is recorded as an optimistic bound ("oracle"), never used for selection.
- `ft[sqrt]`: FT-Transformer (rtdl default: 3 blocks, d = 192, 8 heads; AdamW 1e-4), from scratch, the SSL table's fixed budget
  (15 epochs, 4,000–25,000 steps, warmup + cosine, final weights), √ weighting, GPU.
- `tabpfn`: TabPFN-2 (v2 weights, `tabpfn` 7.1.1), category task at 1% labels only (≤ 10 classes; inference on the ≈ 480k test rows
  takes ≈ 2 h per cell on the GP100). Context = stratified ≤ 10,000 of the ≈ 12.4k fit rows; validation scored on ≤ 20k rows.
- SSL reference: `scarf_ft[sqrt]` (and `mlp_scratch[sqrt]`) from `results/scarf2fix_cic_s<seed>`, the same rows per seed.

**Test macro-F1** (mean [95% CI over 5 seeds]):

| Task | Labels | SCARF ft | MLP scratch | XGB default √ | XGB tuned | LGBM tuned | CatBoost tuned | FT-Transformer | TabPFN-2 |
|---|---|---|---|---|---|---|---|---|---|
| category | 1% | 0.544 [0.529, 0.560] | 0.528 | **0.608** [0.585, 0.630] | 0.592 [0.556, 0.628] | 0.588 | 0.582 | 0.554 [0.536, 0.571] | 0.570 [0.539, 0.600] |
| category | 10% | 0.605 [0.577, 0.633] | 0.587 | **0.640** [0.625, 0.656] | 0.612 [0.577, 0.647] | 0.617 | 0.616 | 0.606 [0.576, 0.636] | – |
| category | 100% | 0.641 [0.604, 0.679] | 0.638 | **0.680** [0.645, 0.716] | 0.654 [0.628, 0.681] | 0.655 | 0.614 | 0.643 [0.609, 0.676] | – |
| label | 1% | 0.488 [0.478, 0.499] | 0.467 | **0.515** [0.500, 0.530] | 0.483 [0.437, 0.530] | 0.494 | 0.503 | 0.468 [0.457, 0.479] | – |
| label | 10% | 0.542 [0.531, 0.553] | 0.521 | **0.561** [0.540, 0.583] | 0.535 [0.521, 0.550] | 0.545 | 0.527 | 0.519 [0.501, 0.536] | – |
| label | 100% | 0.567 [0.549, 0.585] | 0.551 | **0.584** [0.563, 0.605] | 0.570 [0.543, 0.596] | 0.583 | 0.559 | 0.565 [0.547, 0.584] | – |

Benign recall (secondary) follows the same order: trees 0.74–0.85, SCARF ft / MLP / FT-Transformer 0.59–0.77, TabPFN 0.76 (category 1%).

**Why tuning loses.** Tuning raises the *validation* score a lot and lowers the *test* score:

| Task | Labels | val: default √ → tuned | test: tuned − default √ | oracle (best test over trials) − default √ | trials (mean) |
|---|---|---|---|---|---|
| category | 1% | 0.506 → 0.565 | −0.015 [−0.068, +0.037] (4/5 ≤ 0.02) | +0.003 [−0.013, +0.019] | 25 |
| category | 10% | 0.475 → 0.534 | −0.029 [−0.066, +0.008] | +0.003 [−0.018, +0.025] | 25 |
| category | 100% | 0.416 → 0.488 (best trial on 300k rows 0.529) | −0.026 [−0.035, −0.017] | −0.014 [−0.033, +0.004] | 20.8 |
| label | 1% | 0.567 → 0.705 | −0.031 [−0.069, +0.006] | +0.012 [+0.004, +0.020] | 25 |
| label | 10% | 0.500 → 0.596 | −0.026 [−0.043, −0.009] | +0.002 [−0.006, +0.010] | 21.6 |
| label | 100% | 0.420 → 0.499 (best trial 0.526) | −0.014 [−0.035, +0.006] | −0.011 [−0.016, −0.006] | 8.8 |

The validation split is a handful of held-out capture files; with 25 trials the search fits those files (+0.06 to +0.14 validation
macro-F1), and the gain does not transfer to the test files. Even choosing on the *test* set (oracle), 25 trials beat the default by
at most +0.012. LightGBM and CatBoost behave the same (tuned LightGBM ≈ tuned XGBoost, |Δ| ≤ 0.013; CatBoost −0.041 to +0.020, few
trials at 34 classes / 100% labels: 4.4 on average).

**Pre-registered tests** (paired by seed; a cell holds if the mean and ≥ 4/5 seeds satisfy it):

| Hypothesis | Result | Verdict |
|---|---|---|
| HT1 `xgb-tuned` − `xgb-default[sqrt]` ≤ +0.02 in all 6 cells | −0.014 to −0.031 in every cell (6/6) | **holds** (tuning makes it worse) |
| HT2 `xgb-tuned` > `scarf_ft[sqrt]` in all 6 cells | category +0.048 (4/5), +0.007 (3/5), +0.013 (4/5); label −0.005 (3/5), −0.007 (1/5), +0.003 (4/5) | **fails** (3/6) |
| HT3 `ft[sqrt]` < `xgb-tuned` in ≥ 4/6 cells | −0.039, −0.006, −0.012, −0.016, −0.017, −0.004; per-seed rule met in 4/6 | **holds** |
| HT4 `tabpfn` < `xgb-tuned`, category 1% | −0.023 [−0.061, +0.016]; lower on 3/5 seeds | **fails** (per-seed rule) |

**Secondary.**
- **The table's XGBoost beats SCARF ft on every seed in every cell:** +0.063, +0.035, +0.039 (category), +0.026, +0.019, +0.018
  (label), all 5/5 and all CIs above 0. HT2 fails only because the tuned XGBoost is weaker than the default one.
- **FT-Transformer ≈ the SSL network.** ft − SCARF ft: +0.009 (5/5) and +0.001 on the category task, −0.021 / −0.023 (0/5) at 1% / 10%
  on the label task, −0.001 at 100%. ft − MLP scratch: +0.000 to +0.026. A modern supervised architecture does what pretraining does,
  no more.
- **TabPFN-2** at 1% labels (10k-row context covering 80% of the labelled rows): 0.570, above SCARF ft (+0.025, 5/5) but below the
  default XGBoost (−0.038 [−0.074, −0.002], lower on 4/5) and level with tuned XGBoost.

**Timing:** 2026-12-04 14:54 – 2026-12-05 16:28, ≈ 4.8 h per seed for the CPU job (cores 14-27; tuning ≤ 15 min per model and cell,
CatBoost slowest) and ≈ 3.1 h for the GPU job (cores 12-13; TabPFN ≈ 2 h of it). The seed 1 GPU job first crashed (TabPFN context
10,001 > 10,000 rows after per-class rounding; fixed by trimming the largest class, seeds 42 / 2–4 unaffected) and was rerun after
the main chain (`rerun_gpu_s1.sh`; the crashed outputs are kept as `*_s1_crashed`).

**Conclusion.** (1) The reference XGBoost is not a strawman: under the whole-file protocol no tuned GBDT beats it, and even the
test-selected oracle gains ≤ +0.012. Hyperparameter search on a few held-out captures overfits those captures; on this data the
default configuration is the stronger baseline. (2) HT2 fails as worded, because the tuned model it names is the weaker one; against
the reference XGBoost of the paper, SCARF loses in every cell on every seed (+0.018 to +0.063). (3) Modern tabular models don't change
the picture: FT-Transformer lands at the SSL network's level (HT3 holds), and TabPFN-2 at 1% labels beats SCARF but not the default
XGBoost. The SSL verdict of §6.11–§6.14 stands against every baseline tried.

**Caveats.** One tuning budget (25 trials / 15 min); a larger search could fit the validation files even more closely, not less.
Tuning uses one validation split of whole files; cross-validation over capture groups could transfer better but costs ×k.
FT-Transformer is not tuned (default configuration, the SSL table's budget). TabPFN-2 is run only in one cell, with a 10k context.

---

## 7. Interpretation

_Revised 2026-11-29 after §6.22 (the earlier version predated §6.11)._

**Data and protocol**
- **The per-flow scores can be trusted.** Leakage-aware splitting and removing the suspect features cost ≤ 0.01 macro-F1 (§6.2).
  The CICIoT2023 difficulty is real, not hidden by a shortcut.
- **The protocol matters more than the model.** Whole capture files must be held out (§6.3, §6.5); benign generalisation must be measured
  by leaving benign captures out (§6.7, §6.19, §6.21), not by seed averages; and labels that sit in < 4 captures, and so get an in-file
  block split, make window results optimistic (§6.22). Validation rows from the training captures are too easy to use for early
  stopping (§6.12).
- **Per-capture labels are not per-flow labels.** On CIC IoT-DIAD 2024 the capture label is learnable from ordinary background
  traffic (AUROC 0.90) and a model trained on it flags 87% of that background as attack (§6.26). Check who sends a capture's flows
  before using its file name as a label.
- **Accuracy is misleading** because DDoS makes up 73% of rows. Report macro-F1 and per-class F1.

**Models**
- **XGBoost ≈ Random Forest.** XGBoost is ahead by 0.004–0.017 macro-F1, within one std, so treat them as tied.
- **A single flow can't separate DoS from DDoS; context can.** The difference is the number of sources, which one flow doesn't show.
  Statistics over neighbouring flows cut DoS→DDoS errors from 20–39% to ≈ 5% on label-pure windows (§6.15). They do the same on real
  mixed traffic with per-flow labels (§6.17, 17% → 2%), and with past-only context (§6.18, 5%). The signal is a hand-made aggregate:
  distinct sources and ports hitting one destination. A set encoder over the raw past-only flows to the destination learns part of it
  (DoS→DDoS 0.05) but not all (5-class −0.04 vs the hand counts, 0/5 seeds; §6.24). On a second, timestamped testbed with whole
  captures held out (CIC IoT-DIAD 2024, §6.26), past-only context mainly makes the detector stable: background AUROC +0.013 to +0.021
  (5/5), attack recall 0.90 → 0.98 (60 s), and no seed collapses (benign recall at 99% attack recall ≥ 0.82 vs 0.62 per flow).
- **Representation learning has not beaten XGBoost on aggregates in any setting tested.** On single flows (SCARF, VIME, §6.11–§6.14)
  and on windows (set transformer, masking + contrastive, §6.20), pretraining beats the same network from scratch at few labels
  (+0.01–0.06). It ties or loses against XGBoost, and loses most clearly at 1% labels, where SSL should help most. Cross-dataset
  pretraining on shared-v1 gives nothing (§6.16). The one apparent win is the 34-class task at W = 100, +0.04 (§6.20). It shrinks to
  +0.007 (ft, 5/5) once the 17 labels split inside their capture are removed (§6.22). It is confined to the SYN/TCP floods, and XGBoost
  is still ahead at 1% labels. On learned per-destination context (§6.24), where the signal is entirely in the context, pretraining is
  worse than random initialisation (5-class −0.03 to −0.06, 0/5), probably because contrastive views that drop half the set change the
  counts the task needs.
- **The same holds for a published SSL detector (§6.25).** Anomal-E (E-GraphSAGE + DGI) reproduces under its own protocol (random split,
  label-target-encoded categoricals, settings picked on the test set), but its gain on UNSW-NB15 is host-pair context that an untrained
  encoder or plain neighbourhood means give equally well; on IoT-23 its random-split gain shrinks by −0.12 AUROC once captures are held out.
- **The XGBoost reference is not a weak baseline, and tuning it on held-out captures hurts (§6.27).** Optuna-tuned XGBoost, LightGBM
  and CatBoost are 0.014–0.031 below the default XGBoost on every single-flow cell: the search fits the few validation captures and
  does not transfer. FT-Transformer matches the SSL network (not XGBoost), and TabPFN-2 at 1% labels sits between them. Against the
  reference XGBoost, SCARF loses on every seed in every cell.

**Benign generalisation (the main open problem)**
- **On CICIoT2023, vote over many flow decisions.** For the unseen `BenignTraffic` capture, mean-probability voting over 100 per-flow
  decisions reaches 0.83–0.90 benign recall (§6.19). Window statistics and every network overfit the three similar benign captures
  (0.28–0.61, §6.19–§6.20). Ranking agrees: benign recall at 99% attack recall is 0.84 for voting, 0.76–0.77 for XGBoost and
  0.56–0.74 for the networks. Benign-only anomaly scores don't do better (best knn-agg 0.82, benign-only SSL 0.42–0.46; §6.23), but
  requiring vote and knn-agg to agree lifts benign recall to 0.985 for −0.03 attack recall.
- **On IoT-23 the hard "benign" captures are not separable by behaviour.** 99–100% of their benign flows are sent by the infected device
  itself and look like its labelled scan flows (within-fold AUROC 0.19–0.47, §6.21). This is a labelling convention, not a model failure;
  report these captures separately or label per host. Voting is safe only for hosts that are not themselves attacking.
- **On CIC IoT-DIAD 2024 the unseen benign capture is easy (≥ 0.99), the background of unseen attack captures is not** (0.92, §6.26).
  Voting helps there slightly overall (+0.010, 5/5) but again costs benign flows of hosts that also attack (−0.12, 0/5), as in §6.21.

**Scores a new method should beat** (file split, −IAT −Number, 5 seeds):

| Setting | Reference | Section |
|---|---|---|
| 34-class, single flow, XGBoost | macro-F1 **0.589 ± 0.010** | §6.3 |
| 8-class, single flow, XGBoost | macro-F1 **0.665 ± 0.020** | §6.3 |
| 8-class, W = 100 windows, window XGBoost (1% / 100% labels) | **0.806 / 0.906** | §6.20 |
| 17 whole-file labels (block-split labels dropped), W = 100, window XGBoost (1% / 100% labels) | **0.924 / 0.960** (best network at 100%: ft 0.967) | §6.22 |
| BoT-IoT 5-class, per flow with past-only context | **0.95** | §6.18 |
| CICIoT2023 unseen `BenignTraffic`, benign recall | single flow 0.63–0.67; vote W = 100 **0.83 (√) / 0.90 (bal)** | §6.4, §6.19 |

---

## 8. Directions for self-supervised learning

_Revised 2026-11-30: what was tried (§6.11–§6.24), and what is left._

1. **Tried, and not better than XGBoost (§6.11–§6.24):**

   | Method | Where | Result |
   |---|---|---|
   | SCARF (contrastive, feature corruption) | single flows | beats scratch by +0.01–0.03; XGBoost wins every cell; embeddings as XGBoost features don't help |
   | VIME-style masking | single flows | same as SCARF |
   | Cross-dataset pretraining on shared-v1 | 4 datasets | zero-shot fails; targets are solved with 1% labels or not learnable |
   | Set transformer, masking + contrastive | CICIoT2023 windows | beats scratch at few labels; ties XGBoost at W = 10, loses at 1% labels at W = 100 |
   | Pretraining on the target's unlabelled traffic (`trans`) | unseen benign capture | no gain (slightly worse) |
   | The same set transformer, block-split labels removed | 17 whole-file labels | +0.007 over XGBoost at W = 100 / 100% labels; behind at 1% |
   | Set encoder pretrained on benign windows only, as an anomaly score (reconstruction / embedding kNN) | unseen benign capture; unseen attack category | worst scorer: 0.42–0.46 benign R @ attack R 0.99 on `BenignTraffic` vs knn-agg 0.82, vote 0.84; no unseen-category gain over XGBoost (§6.23) |
   | Set transformer over the past-only flows to the same destination (equality-only identities), masking + contrastive | BoT-IoT mixed traffic, per flow | scratch 0.915 / ft 0.889 vs XGBoost on hand per-destination counts 0.957 (5-class, 100%; 0/5); embedding adds ≤ 0.007; pretraining hurts on 5 classes (§6.24) |
   | Anomal-E (E-GraphSAGE + Deep Graph Infomax, published code ported to PyTorch) + IF / HBOS / PCA / CBLOF | UNSW-NB15, IoT-23, whole-capture split | reproduces under its own protocol; on UNSW-NB15 untrained / parameter-free context = trained (0.900 / 0.900 vs 0.894 AUROC), XGBoost attack R @ benign R 0.99 0.976 vs ≤ 0.08; IoT-23 inverted (≤ 0.23) (§6.25) |

2. **Not yet tested, and still worth a try** (ordered by expected value):
   - **SSL as a benign model / anomaly score** for unseen benign traffic: train on benign only (or score by reconstruction / density)
     and compare with voting under leave-one-benign-capture-out. This targets the one problem trees don't solve. §6.20 tested only
     classification heads. → **Tested in §6.23 (negative):** no benign-only score (kNN, Isolation Forest, benign-only SSL) beats
     voting at matched attack recall (best −0.02; SSL −0.38 to −0.42). Only the `and` rule vote + knn-agg is worth keeping (benign
     recall +0.09 to +0.16 on `BenignTraffic` for −0.03 attack recall).
   - ~~**Learned per-destination context on mixed traffic.** Learn §6.17–§6.18's hand-made "distinct sources/ports per destination" over
     the raw flows of a past-only time window (BoT-IoT), and test whether it adds anything over the aggregates.~~ → tested in §6.24
     (negative): learned −0.04 vs the hand counts (5-class, 0/5), embedding adds nothing, pretraining hurts. Left open: a pretext task
     built for counting (predict distinct sources / ports, or contrast different destinations) and a larger set cap.
   - ~~**Unseen attacks:** leave one attack category out entirely and detect it as an outlier~~ → tested in §6.23 part B (negative):
     the window XGBoost already flags most unseen categories (Spoofing 0.78, Web 0.75); benign-only scores gain only on BruteForce
     (+0.14) and pass 0 / 7 categories.
   - **Few-shot rare classes** with prototype / nearest-neighbour matching on embeddings, against XGBoost with the same labels.
   - Dropped: TS2Vec-style sequence models on CICIoT2023, because its rows are not time-ordered (§6.15 caveat 3). They are possible
     only on BoT-IoT / IoT-23 / UNSW-NB15, which have timestamps.
3. **Evaluation rules for any new method:**
   - whole-file split;
   - labels in < 4 files dropped or reported separately (§6.22);
   - leave-one-benign-capture-out for benign recall;
   - fixed training budget, no in-capture validation;
   - paired comparison against XGBoost on the same samples, 5 seeds;
   - per-flow labels: if a dataset labels whole captures, relabel per flow (or per host pair) first; otherwise the capture label
     leaks through ordinary traffic (§6.26);
   - compare against the default XGBoost of §6.12 as well as any tuned one: hyperparameter search on a few held-out captures
     overfits them (§6.27), so a "tuned" baseline can be the weaker one.
4. **Compute:** the GP100 works (driver 470, `torch` env). A window SSL run takes 1.6 h/seed (main) or 2.3 h/seed (LOO). Pin jobs to cores
   14-27 (§2).

---

## 9. How to reproduce

```bash
conda activate iot
cd ~/ciciot2023

# 1. build the combined Parquet (≈ 1 min)
python build_parquet.py --root ~/datasets/CICIoT2023 --out ~/datasets/CICIoT2023.parquet

# 2. baselines (≈ 2.5 min per run)
python baselines.py --split random --out results/random_all
python baselines.py --split random --drop IAT --out results/random_noIAT
python baselines.py --split file --out results/file_all
python baselines.py --split file --drop IAT --out results/file_noIAT
python baselines.py --split file --drop Number --out results/file_noNumber
python baselines.py --split file --drop IAT,Number --out results/file_noIAT_noNumber   # = seed 42
for s in 1 2 3 4; do
  python baselines.py --split file --drop IAT,Number --seed $s --out results/final_seed$s
done

# 3. tables
python compare.py results/random_all results/random_noIAT results/file_all results/file_noIAT
python aggregate.py results/final_seed42 results/final_seed1 results/final_seed2 results/final_seed3 results/final_seed4
python benign_check.py
```

All capped and benign-loo runs: `./run_capped.sh` (≈ 75 min), then `python show_capped.py` for the tables.

Main `baselines.py` options: `--data`, `--meta auto|none|<path>`, `--cat-max-levels`, `--sample` (rows, 0 = all),
`--split random|file|benign-loo`, `--test-cap`, `--loo-min-rows` (default 1000), `--min-files` (default 4),
`--drop`, `--tasks`, `--models rf,xgb`, `--rf-trees`, `--xgb-rounds`, `--seed`, `--out`.

---

## 10. File index (`~/ciciot2023/`)

| File | Purpose |
|---|---|
| `REPORT.md` | this report |
| `build_parquet.py` | CSVs → labelled Parquet + file manifest |
| `baselines.py` | RF / XGBoost baselines, random or file split, feature drops |
| `compare.py` | side-by-side macro-F1 / accuracy table of several runs |
| `aggregate.py` | mean / std / min / max over seeds → `seed_summary.json` (`--out` for another name) |
| `run_seeds.sh` | 5-seed runs on the meta datasets → `results/meta_<d>_file_s<seed>`, `seed_summary_<d>.json` |
| `run_capped.sh` | benign-loo + capped file split, 5 seeds → `results/{loo,cap}_<d>_s<seed>`, logs in `logs/` |
| `show_capped.py` | §6.7 / §6.8 tables (per-fold benign recall, test shares) |
| `scarf.py` | §6.11 SCARF pretraining + label-efficiency evaluation (same sample/split as `baselines.py`) → `results/scarf_<d>_s<seed>/scarf.json`, `scarf.log`, `scarf_encoder.pt` |
| `scarf_v1.py` | the §6.11 version of `scarf.py` (fixed step cap, no validation, no class weights) |
| `run_scarf2.sh` / `run_scarf2_fixed.sh` / `compare_scarf2.py` | §6.12: v2 with early stopping + selection / fixed budget (`--patience 0`) / paired tables → `compare_scarf2.log` |
| `scarf_v2.py` | the §6.12 version of `scarf.py` (v3 adds `xgb_scarf` / `xgb_emb`, `--xgb-early 0`, `--ssl vime`) |
| `run_scarf3.sh` / `compare_scarf3.py` | §6.13 budget sensitivity (`results/scarf3ep_*`, `scarf3m1k_*`) and XGBoost on SCARF embeddings (`scarf3xgb_*`) → `compare_scarf3.log` |
| `run_vime.sh` / `compare_vime.py` | §6.14 VIME-style pretraining (`scarf.py --ssl vime` → `results/vime_cic_s*`) → `compare_vime.log` |
| `window.py` / `run_window.sh` / `aggregate_window.py` | §6.15 multi-flow window models vs per-row voting → `results/window_cic_s*`, `compare_window.log` |
| `transfer.py` / `run_transfer.sh` / `aggregate_transfer.py` | §6.16 cross-dataset transfer on shared-v1 → `results/transfer_s*`, `compare_transfer.log` |
| `mixed_window.py` / `run_mixed.sh` / `aggregate_mixed.py` | §6.17 BoT-IoT per-flow models with time-slice / per-host context → `results/mixed_bot_s*`, `compare_mixed.log` |
| `mixed_window.py --mode trailing` / `run_trail.sh` / `aggregate_mixed.py trail_bot mixed_bot` | §6.18 causal trailing context windows → `results/trail_bot_s*`, `compare_trail.log` |
| `benign_window.py` / `run_benign.sh` / `aggregate_benign.py` | §6.19 leave-one-benign-capture-out: row / vote / window / ctx / ens × none / sqrt / bal → `results/benign_win_s*`, `compare_benign.log` |
| `ssl_window.py` / `run_sslwin.sh` / `aggregate_sslwin.py` | §6.20 SSL set encoder on windows (GPU) vs window XGBoost; main + benign LOO → `results/sslwin_{main,loo}_s*`, `compare_sslwin.log` |
| `ssl_window.py --drop-block 1` / `aggregate_dropblock.py` | §6.22 label task without the 17 block-split labels (per-class F1 stored) → `results/sslwin_dropblock_s*`, `compare_dropblock.log` |
| `anomaly_window.py` / `wait_then_anom.sh` / `aggregate_anomwin.py` | §6.23 benign-only anomaly scores vs voting; unseen benign capture + leave-one-attack-category-out → `results/anomwin_s*`, `compare_anomwin.log` |
| `dstctx_ssl.py` / `run_dstctx.sh` / `aggregate_dstctx.py` / `prereg_6.24.md` | §6.24 learned per-destination context (set transformer over past-only flows to the same destination, GPU) vs XGBoost on hand aggregates → `results/dstctx_s*`, `compare_dstctx.log` |
| `anomale.py` / `run_anomale.sh` / `aggregate_anomale.py` / `prereg_anomale.md` | §6.25 Anomal-E port (PyTorch, CSR message passing), published vs our protocol → `results/anomale_<d>_s*`, `compare_anomale.log` |
| `build_diad.py` / `diad_purity.py` / `diad_pairs.py` / `diad_pairrule.py` / `diad_sha256_{desktop,server}.txt` | §6.26 CIC IoT-DIAD 2024: Parquet build with per-flow relabelling, the label-purity and host-pair checks (`logs/diad_purity*.log`, `diad_pairs.log`, `diad_pairrule.log`), download checksums |
| `diad_window.py` / `diad_leak.py` / `run_diad.sh` / `aggregate_diad.py` / `prereg_diad.md` | §6.26 A (held-out captures, context, voting) and B (capture-label leakage) → `results/diad{win,leak}_s*`, `logs/compare_diad.log` |
| `tuned_baselines.py` / `run_tuned.sh` / `rerun_gpu_s1.sh` / `aggregate_tuned.py` / `prereg_tuned.md` / `setup_tab_env.sh` | §6.27 tuned GBDTs (Optuna), FT-Transformer, TabPFN-2 on the SSL single-flow rows → `results/tuned_{cpu,gpu}_s*`, `logs/tuned_*_s*.log`, `logs/compare_tuned.log` |
| `stats_ci.py` | 95% Student-t CIs over seeds for the paper tables, and the paper figures (`paper/fig_*.pdf`) → `stats_ci.log`, `stats_ci.json` |
| `checksums.sh` → `checksums/` | SHA-256 of the 404 raw source files read by the Parquet builds (`sha256_{ciciot2023,botiot,iot23}.txt`, paths relative to `~/datasets`), of the 3 Parquet files + `.files.csv` (`sha256_parquet.txt`), and of those lists (`MANIFEST.sha256`); computed 2026-11-30 |
| `env/` | `pip freeze`, `conda list --export` and `conda env export --no-builds` (prefix line removed) of the `iot` and `torch` envs, 2026-11-30 |
| `iot23_window.py` / `run_iot23win.sh` / `aggregate_iot23win.py` / `iot23_precheck.py` / `iot23_hosts_check.py` | §6.21 IoT-23 benign leave-one-capture-out with past-only per-host context and voting → `results/iot23win_s*`, `compare_iot23win.log`, `results/iot23_precheck.json` |
| `bench_node.py` / `setup_torch_env.sh` | NUMA-node CPU benchmark (§2); creates the `torch` GPU env and tests the GP100 |
| `run_scarf.sh` / `aggregate_scarf.py` | 5-seed SCARF runner (CICIoT2023) / mean ± std and paired Δ tables → `seeds_scarf_cic_summary.log`, `seed_summary_scarf_cic.json` |
| `build_shared.py` | §6.10 shared-v1 feature set → `~/datasets/shared/<name>.parquet` + `.meta.json` (4 flow datasets) |
| `run_shared.sh` | builds shared-v1, then 5-seed file-split baselines → `results/shared_<d>_s<seed>`, `seeds_shared_summary.log` |
| `compare_shared.py` / `shared_dist.py` | §6.10 tables: full vs shared-v1 (paired per seed); benign feature distributions per dataset |
| `run_unsw_ttl.sh` / `run_unsw_nottl.sh` | §6.9 UNSW-NB15 TTL ablation (4 variants × 5 seeds) → `results/unsw_<variant>_s<seed>`, `seeds_unsw_ttl_summary.log` |
| `benign_check.py` | held-out Benign files and benign recall per seed |
| `build_datasets.py` | Parquet loaders for UNSW-NB15, BoT-IoT, IoT-23, MQTT-IoT-IDS2020 (`--datasets unsw,mqtt,bot,iot23`) |
| `check_parquet.py` | opens every `~/datasets/*.parquet` and checks row counts against meta/manifest |
| `build_datasets_small.log` / `_bot.log` / `_iot23.log` | build logs (class counts, notes) |
| `build.log` | Parquet build log (class counts, skipped rows, NaN/inf) |
| `baselines.log` | first run (random split) |
| `ablation.log` | random/file × with/without IAT |
| `ablation_number.log` | file split without Number / without IAT + Number |
| `seeds.log` | final protocol, seeds 1–4 |
| `seed_summary.json` | 5-seed statistics |
| `results/<run>/baselines.json` | metrics, arguments, split plan, top features |
| `results/<run>/report_<task>_<model>.txt` | per-class precision / recall / F1 |

Runs in `results/`: `random_all`, `random_noIAT`, `file_all`, `file_noIAT`, `file_noNumber`,
`file_noIAT_noNumber` (= `final_seed42`, a link), `final_seed1` … `final_seed4`. `results/` also holds the first run's
files (`baselines.json`, `report_*.txt`) directly.


---

## 11. Open issues and next steps

- [x] Copy and verify BoT-IoT (75 files, 18,373,672,900 bytes) and IoT-23 (47 files, 47,344,198,635 bytes).
- [x] `--split benign-loo` and `--test-cap` (added 2026-11-21; §6.7, §6.8). Every run now also reports benign and attack recall.
- [x] Build Parquet loaders for UNSW-NB15, BoT-IoT, IoT-23 and MQTT-IoT-IDS2020 (§3.1).
- [x] `baselines.py --meta` (auto-detects `<data>.meta.json`; categoricals ordinal-encoded from training rows only,
      `--cat-max-levels` 64) and file-split runs on the new datasets: seed 42 (§6.5) and 5 seeds (§6.6, done 2026-11-21).
- [x] UNSW-NB15 TTL ablation (`sttl` / `dttl` / `ct_state_ttl`), 5 seeds (§6.9, done 2026-11-25): no shortcut; `sttl` worth ≈ 0.02 category macro-F1.
- [x] Choose a shared feature subset for cross-dataset experiments: **shared-v1** (§6.10, done 2026-11-25). 12 flow features + `proto`
      for UNSW-NB15, BoT-IoT, IoT-23 and MQTT biflow; within-dataset cost ≤ ~0.02. CICIoT2023 is excluded (packet-window features).
- [x] NVIDIA driver ≥ 470 (done 2026-11-27: 470.256.02). 470 was picked to keep the NVS 315 supported, but that card is Fermi
      (390 only), so it is now unused either way; 470 is enough for torch ≤ 2.5 with CUDA 11.8 wheels (`torch` env, §2).
- [ ] Ask the admin to check CPU socket 0 (multithreaded work ≈ 20× slower than socket 1, §2).
- [x] First self-supervised experiment: SCARF on single flows, CICIoT2023, 5 seeds (§6.11, done 2026-11-25).
      Pretraining beats from-scratch (+0.01–0.04), but XGBoost wins every cell; benign recall not improved.
- [x] Fair neural training (§6.12, done 2026-11-25). A fixed 15-epoch budget with cosine LR closes most of the gap
      (34-class: SCARF ft 0.573 vs XGB 0.584). Validation-based early stopping is unreliable on CICIoT2023 (in-capture validation).
      √ class weighting: binary benign recall 0.76 → 0.92 for XGBoost (new binary reference 0.929).
- [x] Label-fraction-aware budget (§6.13, done 2026-11-25): a 15-epoch budget at 1% *undertrains* multi-class tasks; the
      ≥ 4,000-step floor stays the default. Only binary + sqrt prefers short training.
- [x] SCARF embeddings + raw features → XGBoost (§6.13): never better than raw (Δ −0.001 to −0.018), 10–15× slower.
- [x] Masked-feature (VIME-style) baseline (§6.14): tied with SCARF when fine-tuned, better frozen on the 8-class task, 2.5× cheaper.
- [x] Window-based models for DoS vs DDoS (§6.15).
- [x] Cross-dataset transfer on shared-v1 (§6.16): zero-shot fails (0.23–0.56); pretraining (target, pooled or supervised-source)
      gives nothing, because three targets are solved with 1% labels and IoT-23 is not learnable per connection.
- [x] Mixed windows (§6.17, done 2026-11-26): BoT-IoT per-flow labels with time-slice / per-host context; the DoS/DDoS gain survives
      (5-class 0.88 → 0.97, DoS→DDoS 17% → 2%) with benign recall ≈ 0.99, although 94% of benign flows share a 10 s slice with attacks.
- [x] Trailing (past-only) context windows (§6.18, done 2026-11-26): causal context keeps most of the gain
      (5-class 0.95, DoS→DDoS 5%, benign recall ≈ 0.996); the fixed-bin look-ahead was worth ≈ 0.015. Default from now on: trailing all1.
- [x] SSL on windows (§6.20, done 2026-11-29, GPU, 5 seeds): set-transformer encoder with mask + contrastive pretraining beats scratch
      (+0.02–0.06 at few labels) but not the window XGBoost (8-class 1% labels W = 100: 0.75 vs 0.81); unseen `BenignTraffic` 0.28–0.61 vs vote 0.81–0.90.
- [x] IoT-23 benign leave-one-capture-out with past-only per-host context and voting (§6.21, done 2026-11-29, 5 seeds × 20 folds):
      success criterion missed by every model; hard captures stay at ≤ 0.02 benign recall because their benign flows are the infected
      device's own S0 attempts; voting −0.10 to −0.16 fold-mean benign recall; attack recall 0.47–0.79 (attacks don't transfer across captures).
- [x] §6.20's 34-class result without the block-split labels (§6.22, done 2026-11-29, 5 seeds): ft − xgb at W = 100 / 100% labels
      +0.040 → +0.007 [5/5], scratch − xgb +0.037 → +0.003 [3/5]; at 1% labels XGBoost is ahead by 0.03–0.06.
- [x] Benign-only anomaly scores vs voting (§6.23, done 2026-11-29, 5 seeds): criterion A not met (best knn-agg −0.021 vs vote on
      `BenignTraffic` benign R @ attack R 0.99; rank hybrid +0.005 [5/5]); criterion B 0 / 7 categories (best +0.14 BruteForce);
      SSL is the weakest scorer. `and: vote + knn-agg` gives `BenignTraffic` benign R 0.985 (+0.16) for −0.03 attack recall.
- [x] Learned per-destination context on BoT-IoT (§6.24, done 2026-11-30, GPU, 5 seeds): C1 not met (scratch 0.915 / ft 0.889 vs
      xgb:row+dst 0.957, 0/5), C2 not met (emb adds ≤ 0.007), C3 not met (ft − scratch at 1%: −0.061 / −0.011). DoS→DDoS 0.048
      (scratch) vs 0.037 (hand counts), but DDoS→DoS 0.26 vs 0.11.
- [x] A published SSL method under our protocol (§6.25, done 2026-12-04, Anomal-E, UNSW-NB15 + IoT-23, 5 seeds): H1 holds on both
      (replication), H2 holds on both (weakly on UNSW-NB15), H3 / H4 show no benefit of DGI training on UNSW-NB15 (IoT-23: all inverted),
      H5 holds on IoT-23 and fails on UNSW-NB15 by the AUROC margin (+0.025) while the operating-point gap is 0.976 vs ≤ 0.08.
- [x] A realistic timestamped DoS/DDoS dataset (§6.26, done 2026-12-04, CIC IoT-DIAD 2024, 5 seeds): labels are per capture and impure,
      so 5 flood families were relabelled per flow. HB1 / HB2 hold (capture label leaks: AUROC 0.895; flags 0.872 of background vs 0.002
      with per-flow labels); HA2 holds (background harder than the benign capture, −0.072); HA1 fails (attack recall 0.899), HA3 fails
      by the per-seed rule (+0.090, 2/5 ≥ 0.02), HA4 fails (voting +0.010 overall, −0.120 on mixed-source flows).
- [x] Tuned and modern tabular baselines (§6.27, done 2026-12-05, CICIoT2023 single flows, 5 seeds): HT1 holds (tuned XGBoost
      −0.014 to −0.031 below the default in 6/6 cells; oracle ≤ +0.012), HT2 fails (tuned XGBoost > SCARF ft in 3/6; the default
      XGBoost beats SCARF ft 5/5 in 6/6), HT3 holds (FT-Transformer < tuned XGBoost in 4/6), HT4 fails by the per-seed rule
      (TabPFN-2 − tuned XGBoost −0.023, lower on 3/5). Review steps 1–5 are all done.
- [ ] **Next (proposed after §6.13–§6.18):**
  - Mixed-window check on a second dataset (UNSW-NB15 has `Stime` / `srcip` but no DDoS; CICIoT2023 re-extracted from pcaps would allow it).
  - ~~SSL on windows: pretrain a set/sequence encoder (VIME or contrastive) on unlabelled windows and compare with the window XGBoost~~
    → done, §6.20 (2026-11-29): beats scratch, not XGBoost; no help for unseen benign traffic (best network 0.51–0.61 vs vote 0.81–0.90).
  - ~~IoT-23 benign leave-one-capture-out with past-only per-host context and voting~~ → done, §6.21 (negative: hard captures' benign
    flows are the infected device's own S0 attempts; voting hurts in mixed traffic).
  - ~~Benign generalisation: combine √ weighting with per-flow voting over windows~~ → done, §6.19 (vote W = 100: unseen `BenignTraffic`
    0.83 √ / 0.90 bal). Follow-up: the IoT-23 leave-one-out test is done (§6.21); per-host voting on BoT-IoT is dropped (only 9.5k Normal
    flows over 53 files, and §6.21 answers the mixed-traffic question).
  - ~~Repeat the window study with a cap on block-split labels (or report 8-class only) to remove the in-capture optimism~~
    → done, §6.22 (2026-11-29): without the 17 block-split labels the 34-class W = 100 gain is +0.007 (ft) / +0.003 (scratch).
  - ~~Refresh §7 Interpretation / §8 SSL directions~~ → done 2026-11-29 (after §6.22).
  - ~~SSL / benign-only anomaly scores for unseen benign traffic and unseen attack categories~~ → done, §6.23 (2026-11-29, negative:
    criteria A and B both missed).
  - ~~Learned per-destination context on mixed traffic~~ → done, §6.24 (2026-11-30, negative: C1–C3 all missed).
