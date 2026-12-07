# Context, Not Representation: Self-Supervised Learning for IoT Intrusion Detection

Code, run logs, result files and paper source for a controlled study of self-supervised learning (SSL) on
flow-based IoT intrusion detection (CICIoT2023, BoT-IoT, IoT-23, plus UNSW-NB15 and MQTT-IoT-IDS2020 in the
baseline checks).

**Main finding.** Across single-flow encoders (SCARF, VIME-style masking), set encoders over windows, benign-only
anomaly scores and a learned per-destination context encoder, SSL pretraining never beats XGBoost on the same
inputs. What fixes the hard cases is *context*: label-free per-destination counts fix DoS vs DDoS
(BoT-IoT 5-class macro-F1 0.88 → 0.95, causal windows), and voting over per-flow decisions handles an unseen
benign capture (CICIoT2023 benign recall 0.36 → 0.83–0.90). Details: `paper/main.tex` and `docs/REPORT.md`.

## Layout

| Path | Contents |
|---|---|
| `*.py`, `run_*.sh` | experiment scripts and their 5-seed runners (run from the repository root) |
| `aggregate*.py`, `compare*.py` | build the comparison tables from `results/` |
| `results/<run>_s<seed>/` | per-run outputs: metrics JSON, per-class reports, split plans (model weights not included) |
| `logs/` | stdout of every run |
| `summaries/` | comparison logs (`compare_*.log`) and seed summaries quoted in the paper |
| `checksums/` | SHA-256 of the 404 raw source files and of the derived Parquet files |
| `env/` | `pip freeze`, `conda list` and `conda env export` of the three environments (`iot`, `torch`, `tab`) |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`, IEEEtran) |
| `docs/REPORT.md` | full lab notebook: protocol, every experiment (§6.1–§6.27), file index |
| `docs/prereg_6.24.md` | pre-registered criteria for the learned-context experiment |
| `docs/prereg_anomale.md` | pre-registered hypotheses for the Anomal-E re-evaluation |
| `docs/prereg_diad.md` | pre-registered hypotheses for the CIC IoT-DIAD 2024 experiment |
| `docs/prereg_tuned.md` | pre-registered hypotheses for the tuned and modern tabular baselines |

## Experiments

| Paper section | Script | Runner | Table |
|---|---|---|---|
| Single-flow baselines, protocol | `baselines.py` | `run_seeds.sh`, `run_capped.sh` | `aggregate.py`, `show_capped.py` |
| SCARF / VIME on single flows | `scarf.py` | `run_scarf*.sh`, `run_vime.sh` | `compare_scarf3.py`, `compare_vime.py` |
| Label-pure windows | `window.py` | `run_window.sh` | `aggregate_window.py` |
| Mixed-traffic context (BoT-IoT) | `mixed_window.py` | `run_mixed.sh`, `run_trail.sh` | `aggregate_mixed.py` |
| Benign leave-one-capture-out, voting | `benign_window.py` | `run_benign.sh` | `aggregate_benign.py` |
| SSL set encoder on windows | `ssl_window.py` | `run_sslwin.sh` | `aggregate_sslwin.py`, `aggregate_dropblock.py` |
| Benign-only anomaly scores | `anomaly_window.py` | `wait_then_anom.sh` | `aggregate_anomwin.py` |
| IoT-23 benign LOO | `iot23_window.py` | `run_iot23win.sh` | `aggregate_iot23win.py` |
| Learned per-destination context | `dstctx_ssl.py` | `run_dstctx.sh` | `aggregate_dstctx.py` |
| Anomal-E, published vs our protocol (UNSW-NB15, IoT-23) | `anomale.py` | `run_anomale.sh` | `aggregate_anomale.py` |
| CIC IoT-DIAD 2024: capture-label leakage, held-out captures, context | `build_diad.py`, `diad_leak.py`, `diad_window.py` | `run_diad.sh` | `aggregate_diad.py` |
| Tuned XGBoost / LightGBM / CatBoost, FT-Transformer, TabPFN-2 | `tuned_baselines.py` (env: `setup_tab_env.sh`) | `run_tuned.sh`, `rerun_gpu_s1.sh` | `aggregate_tuned.py` |
| Confidence intervals and figures | `stats_ci.py` | – | `summaries/stats_ci.log` |
| Cross-dataset transfer (negative) | `transfer.py` | `run_transfer.sh` | `aggregate_transfer.py` |

All experiments use seeds 42, 1, 2, 3, 4. Each table in the paper is copied from the matching `summaries/compare_*.log`.

## Setup

1. **Data.** Download the datasets from their publishers (they are not redistributed here):
   [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html),
   [BoT-IoT](https://research.unsw.edu.au/projects/bot-iot-dataset),
   [IoT-23](https://www.stratosphereips.org/datasets-iot23) (v1.0.0, `conn.log.labeled` files).
   Place them under `~/datasets/` (`CICIoT2023/`, `BoT-IoT/`, `IoT-23/`); every script also takes `--data`.
   Verify your copy against `checksums/sha256_*.txt` (paths are relative to `~/datasets`):
   ```bash
   cd ~/datasets && sha256sum -c /path/to/repo/checksums/sha256_ciciot2023.txt
   ```
2. **Environments.** `env/environment_iot.yml` (CPU: trees, aggregation) and `env/environment_torch.yml`
   (GPU: set encoders, PyTorch 2.5.1 + CUDA 11.8):
   ```bash
   conda env create -f env/environment_iot.yml
   conda env create -f env/environment_torch.yml
   ```
   Key versions: Python 3.10.18, numpy 2.2.6, pandas 2.3.2, pyarrow 20.0.0, scikit-learn 1.7.2, XGBoost 3.0.5.
3. **Build the Parquet files.**
   ```bash
   conda activate iot
   python build_parquet.py --root ~/datasets/CICIoT2023 --out ~/datasets/CICIoT2023.parquet
   python build_datasets.py --datasets bot,iot23
   ```
4. **Run an experiment**, e.g. the learned-context study, then its table:
   ```bash
   bash run_dstctx.sh
   python aggregate_dstctx.py > compare_dstctx.log
   ```

The runners pin jobs to cores 14–27 with `taskset` (one NUMA node of the original machine); change or remove
that for your hardware. Neural runs use fp16 on the GPU and can differ slightly across hardware; tree results
are deterministic for a given seed and thread count.

## Notes

- `docs/REPORT.md` is the working notebook and also records dead ends and corrected results; the paper is the
  authoritative summary.
- `scarf_v1.py` / `scarf_v2.py` are the exact versions used in §6.11 / §6.12 of the notebook.

## Citation

```bibtex
@misc{contextnotrepresentation,
  title  = {Context, Not Representation: A Controlled Study of Self-Supervised Learning for IoT Intrusion Detection},
  author = {TODO},
  year   = {2026},
  url    = {https://github.com/idofamiya/iot-ids-context-ssl},
  note   = {TODO: venue / arXiv id}
}
```

## License

Code: MIT (see `LICENSE`). The datasets remain under their publishers' terms.
