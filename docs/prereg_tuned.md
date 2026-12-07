# Pre-registration: tuned and modern tabular baselines (REPORT §6.27, review step 5)

Written 2026-12-04, before any run of `tuned_baselines.py` beyond smoke tests on a 100k-row sample (smoke outputs are
not used). Asked for by the reviewer pass (step 5): are the SSL comparisons made against a weak tree baseline, and do
modern tabular models (FT-Transformer, TabPFN) change the picture?

## Setting (fixed)

CICIoT2023 single flows, exactly the rows and splits of the SSL single-flow table (paper Table `tab:ssl-flow`, REPORT
§6.12): `--sample 2000000 --drop IAT,Number`, whole-file test split, nested whole-file validation split (seed + 1000),
label subsets 1 / 10 / 100% drawn as in `scarf.py`. Tasks: category (8 classes) and label (34 classes); 6 cells.
Seeds 42, 1, 2, 3, 4. Metric: test macro-F1 (benign recall secondary).

Models (`tuned_baselines.py`):
- `xgb-default`: the reference XGBoost of the table (depth 8, lr 0.1, early stopping on validation), both weightings;
  reproducing the table's column checks the row pairing.
- `xgb-tuned`, `lgbm-tuned`, `cat-tuned`: Optuna TPE (seeded), 25 trials or 15 min per model and cell (whichever comes first; CatBoost on 34 classes reaches only a few trials at 100% labels, the trial counts are reported), objective =
  validation macro-F1, class weight (none / √) part of the search; trials fit on ≤ 300k stratified fit rows (only the
  100% cells are subsampled), the chosen setting is refitted on all fit rows. The best *test* score over the trials is
  also recorded as an optimistic bound ("oracle"); it is never used for selection or for the hypotheses.
- `ft`: FT-Transformer (rtdl default configuration, AdamW 1e-4), from scratch, the SSL table's fixed budget (15 epochs,
  4,000–25,000 steps, warmup + cosine, final weights), √ weighting (as the table).
- `tabpfn`: TabPFN-2 weights, category task only (TabPFN-2 supports ≤ 10 classes), context = stratified ≤ 10,000 fit
  rows, default ensemble; run only in the 1% category cell (HT4), because inference on the 481k test rows takes
  hours per cell on the GP100 (smoke test: ≈ 280 s for 25k rows with a 6k context). Its validation score uses ≤ 20k rows.
- SSL reference: `scarf_ft[sqrt]` (fixed budget) from `results/scarf2fix_cic_s<seed>`, the same rows per seed.

## Hypotheses

A cell "holds" if the stated difference holds for the 5-seed mean and in ≥ 4/5 seeds (paired by seed).

- **HT1** the reference XGBoost is not a strawman: `xgb-tuned` − `xgb-default[sqrt]` ≤ +0.02 macro-F1 in all 6 cells.
- **HT2** SSL still loses to a tuned tree model: `xgb-tuned` > `scarf_ft[sqrt]` in all 6 cells.
- **HT3** a strong supervised tabular network does not beat tuned trees either: `ft[sqrt]` < `xgb-tuned` in ≥ 4 of 6 cells.
- **HT4** a tabular foundation model does not beat tuned trees at few labels: `tabpfn` < `xgb-tuned` on the category task
  at 1% labels (where its 10k-row context covers almost all of the ≈ 12.4k labelled rows).

Expected: HT1–HT4 hold. If HT1 fails, the paper's reference numbers are raised to the tuned ones and every SSL margin
is recomputed against them. Everything else (LightGBM, CatBoost, the oracle bound, FT vs SCARF ft, 
benign recall, run times) is secondary.
