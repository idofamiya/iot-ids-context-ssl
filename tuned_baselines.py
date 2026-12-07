#!/usr/bin/env python
"""Step 5 (REPORT 6.27): tuned and modern tabular baselines on CICIoT2023 single flows, on exactly the rows of the
SSL single-flow table (scarf.py: --sample 2M, --drop IAT,Number, file split, nested file-split validation with
seed + 1000, label subsets drawn with rng(seed) as in scarf.py). Pre-registration: prereg_tuned.md.

Models (--models, comma list):
  xgb-default   scarf.py's XGBoost (depth 8, lr 0.1, <= 1000 rounds, early stopping 30 on validation; class weight
                none / sqrt picked on validation) - reproduces the reference column, checks the pairing.
  xgb-tuned     Optuna TPE over XGBoost hyperparameters + class weight; objective = validation macro-F1
  lgbm-tuned    same for LightGBM
  cat-tuned     same for CatBoost
                Tuning: --trials trials (timeout --tune-timeout s per model and cell); trials fit on at most --tune-max
                rows of the labelled fit rows (stratified subsample, same for all models), early stopping on the
                validation rows; the best trial's parameters are refitted on all fit rows. Also stored: the best
                TEST macro-F1 over the trials ("oracle", an optimistic bound on what tuning could reach; never used
                for selection).
  ft            FT-Transformer (Gorishniy et al. 2021, rtdl_revisiting_models, default configuration), from scratch,
                GPU, the fixed budget of the SSL table (15 epochs, >= 4000 and <= 25000 steps, warmup + cosine, final
                weights), class weight sqrt (the table's weighting; --ft-cw).
  tabpfn        TabPFN-2 (ModelVersion.V2 weights), category task only (<= 10 classes): context = stratified
                subsample of <= --pfn-max fit rows; no training; only the --pfn-fractions cells (default 1%), validation
                scored on <= --pfn-val rows (inference is slow on the GP100).

Usage: python tuned_baselines.py --seed 42 --models xgb-default,xgb-tuned,lgbm-tuned,cat-tuned --threads 14 --out results/tuned_cpu_s42
       python tuned_baselines.py --seed 42 --models ft,tabpfn --threads 2 --out results/tuned_gpu_s42
"""
import argparse, copy, json, math, os, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import baselines as B
import scarf as S


def strat_sub(rows, y, n, rng):
    """Stratified subsample of rows (keeps every class, proportional, >= 1 per class)."""
    if len(rows) <= n:
        return rows
    out = []
    for c in np.unique(y[rows]):
        r = rows[y[rows] == c]
        k = max(1, int(round(n * len(r) / len(rows))))
        out.append(r if k >= len(r) else rng.choice(r, k, replace=False))
    return np.sort(np.concatenate(out))


def sw_for(y, k, cw):
    return None if cw == "none" else S.class_weights(y, k, cw).numpy()[y]


# ---------------------------------------------------------------- GBDTs
def gbdt_fit(kind, p, Xtr, ytr, Xva, yva, k, threads, seed, max_rounds=2000, es=50):
    cw = p.get("cw", "none")
    sw = sw_for(ytr, k, cw)
    hp = {a: b for a, b in p.items() if a != "cw"}
    if kind == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=max_rounds, tree_method="hist", n_jobs=threads, random_state=seed,
                          early_stopping_rounds=es, objective="binary:logistic" if k == 2 else "multi:softprob", **hp)
        m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)], verbose=False)
        return m, int(m.best_iteration)
    if kind == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=max_rounds, n_jobs=threads, random_state=seed, verbose=-1, **hp)
        m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(es, verbose=False)])
        return m, int(m.best_iteration_ or max_rounds)
    if kind == "cat":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=max_rounds, thread_count=threads, random_seed=seed, verbose=False,
                               loss_function="Logloss" if k == 2 else "MultiClass", od_type="Iter", od_wait=es,
                               allow_writing_files=False, **hp)
        m.fit(Xtr, ytr, sample_weight=sw, eval_set=(Xva, yva), use_best_model=True)
        return m, int(m.get_best_iteration())
    raise ValueError(kind)


def suggest(kind, t):
    p = dict(cw=t.suggest_categorical("cw", ["none", "sqrt"]))
    if kind == "xgb":
        p.update(max_depth=t.suggest_int("max_depth", 3, 12),
                 learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                 min_child_weight=t.suggest_float("min_child_weight", 1e-2, 100, log=True),
                 subsample=t.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100, log=True),
                 reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                 gamma=t.suggest_float("gamma", 1e-4, 5, log=True))
    elif kind == "lgbm":
        p.update(num_leaves=t.suggest_int("num_leaves", 15, 511, log=True),
                 learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                 min_child_samples=t.suggest_int("min_child_samples", 5, 200, log=True),
                 subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100, log=True),
                 reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True))
    elif kind == "cat":
        p.update(depth=t.suggest_int("depth", 4, 10),
                 learning_rate=t.suggest_float("learning_rate", 0.02, 0.3, log=True),
                 l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True),
                 random_strength=t.suggest_float("random_strength", 1e-2, 10, log=True),
                 bootstrap_type="Bernoulli", subsample=t.suggest_float("subsample", 0.5, 1.0))
    return p


# ---------------------------------------------------------------- FT-Transformer (GPU, fixed budget as the SSL table)
def train_ft(Xtr, ytr, Xva, yva, Xte, k, cw, args, dev):
    from rtdl_revisiting_models import FTTransformer
    torch.manual_seed(args.seed)
    net = FTTransformer(n_cont_features=Xtr.shape[1], cat_cardinalities=[], d_out=k,
                        **FTTransformer.get_default_kwargs()).to(dev)
    opt = net.make_default_optimizer()  # AdamW, lr 1e-4, wd 1e-5 (not on norms / biases / embeddings)
    X, y = torch.from_numpy(Xtr).to(dev), torch.from_numpy(ytr).long().to(dev)   # whole training set on the GPU
    n, bs = len(X), min(args.batch, len(X))
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed)
    spe = max(1, n // bs)
    total = int(min(args.max_steps, max(args.min_steps, args.max_epochs * spe)))
    warm = max(1, int(0.05 * total))
    base = [g["lr"] for g in opt.param_groups]
    w = S.class_weights(ytr, k, cw)
    w = None if w is None else w.to(dev)
    perm, p, t0 = torch.randperm(n, device=dev, generator=gen), 0, time.time()
    net.train()
    for step in range(total):
        if p + bs > n:
            perm, p = torch.randperm(n, device=dev, generator=gen), 0
        i = perm[p:p + bs]; p += bs
        f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        loss = F.cross_entropy(net(X[i], None), y[i], weight=w)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    @torch.no_grad()
    def pred(Z):
        net.eval()
        return np.concatenate([net(torch.from_numpy(Z[j:j + 8192]).to(dev), None).argmax(1).cpu().numpy()
                               for j in range(0, len(Z), 8192)])
    return pred(Xva), pred(Xte), dict(steps=total, epochs=round(total / spe, 2), train_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/datasets/CICIoT2023.parquet")
    ap.add_argument("--sample", type=int, default=2_000_000)
    ap.add_argument("--drop", default="IAT,Number")
    ap.add_argument("--tasks", default="category,label")
    ap.add_argument("--fractions", default="0.01,0.1,1.0")
    ap.add_argument("--models", default="xgb-default,xgb-tuned,lgbm-tuned,cat-tuned")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--tune-timeout", type=float, default=900)
    ap.add_argument("--tune-max", type=int, default=300_000)
    ap.add_argument("--pfn-max", type=int, default=10_000)
    ap.add_argument("--pfn-fractions", default="0.01", help="label fractions TabPFN runs on (inference is slow on the GP100)")
    ap.add_argument("--pfn-val", type=int, default=20_000, help="validation rows scored by TabPFN (stratified)")
    ap.add_argument("--ft-cw", default="sqrt")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--max-epochs", type=float, default=15)
    ap.add_argument("--min-steps", type=int, default=4000)
    ap.add_argument("--max-steps", type=int, default=25000)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "tuned.log", "w")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t00 = time.time()
    data = os.path.expanduser(args.data)
    drop = [c.strip() for c in args.drop.split(",") if c.strip()]
    meta_json, meta_path = B.resolve_meta(data, "auto")
    num_cols, cat_cols = B.choose_columns(pq.ParquetFile(data).schema_arrow.names, meta_json, drop)
    X_num, cats, meta, gidx = B.load_sample(data, args.sample, args.seed, num_cols, cat_cols)
    test_mask, plan = B.file_split(meta, gidx, data, 0.2, 4, args.seed, None)
    tr_all, te_all = np.where(~test_mask)[0], np.where(test_mask)[0]
    val_in_tr, val_plan = B.file_split(meta.iloc[tr_all].reset_index(drop=True), gidx[tr_all], data,
                                       0.15, 4, args.seed + 1000, None)
    va_all, fit_all = tr_all[val_in_tr], tr_all[~val_in_tr]
    log(f"seed={args.seed} rows {len(meta):,}: fit {len(fit_all):,}, validation {len(va_all):,}, test {len(te_all):,}")
    Xp, _ = S.preprocess(X_num, cats, tr_all, 64)
    X_cat, _ = B.encode_categoricals(cats, tr_all, 64)
    X_raw = (X_num if X_cat is None else np.hstack([X_num, X_cat])).astype(np.float32)
    models = args.models.split(",")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    benign = meta["is_attack"].to_numpy().astype(int) == 0
    results = []

    def save():
        (out / "tuned.json").write_text(json.dumps(dict(args=vars(args), split_plan=plan, val_plan=val_plan,
                                                        results=results), indent=1, default=str))

    for task in args.tasks.split(","):
        y_raw = meta[B.TASK_COL[task]].astype(str).to_numpy()
        classes, y = np.unique(y_raw, return_inverse=True)
        benign_classes = set(y_raw[benign])
        for frac in [float(f) for f in args.fractions.split(",")]:
            rng = np.random.default_rng(args.seed)          # exactly as scarf.py
            fit = S.label_subset(fit_all, y, frac, 10, rng)
            va = S.label_subset(va_all, y, frac, 10, rng)
            train_classes = np.unique(y[fit])
            remap = -np.ones(len(classes), dtype=int); remap[train_classes] = np.arange(len(train_classes))
            va = va[remap[y[va]] >= 0]
            te = te_all[remap[y[te_all]] >= 0]
            k = len(train_classes)
            ytr, yva, yte = remap[y[fit]], remap[y[va]], remap[y[te]]
            pred_benign = np.isin(classes[train_classes], list(benign_classes))
            true_benign = benign[te]
            rs = np.random.default_rng(args.seed + 7)
            tune = strat_sub(np.arange(len(fit)), ytr, args.tune_max, rs)   # positions within fit
            log(f"\n=== task={task} ({k} classes) labels={frac:.0%}: fit {len(fit):,} (tuning on {len(tune):,}), "
                f"val {len(va):,}, test {len(te):,}")

            def rec(model, pv, pt, **info):
                r = dict(task=task, fraction=frac, model=model, n_classes=int(k), fit_rows=int(len(fit)),
                         val_rows=int(len(va)), test_rows=int(len(te)),
                         val_macro_f1=float(f1_score(yva, pv, average="macro")), **info,
                         **S.score(yte, pt, pred_benign, true_benign))
                results.append(r); save()
                log(f"  {model:<14} val={r['val_macro_f1']:.4f}  test macroF1={r['macro_f1']:.4f}  "
                    f"benignR={B.fmt(r['benign_recall'])}  " + "  ".join(f"{a}={b}" for a, b in info.items()
                                                                       if a not in ("trials", "params")))
                return r

            for model in models:
                t0 = time.time()
                if model == "xgb-default":
                    best = None
                    for cw in ("none", "sqrt"):
                        m, it = gbdt_fit("xgb", dict(cw=cw, max_depth=8, learning_rate=0.1), X_raw[fit], ytr,
                                         X_raw[va], yva, k, args.threads, args.seed, max_rounds=1000, es=30)
                        pv, pt = m.predict(X_raw[va]), m.predict(X_raw[te])
                        r = rec(f"xgb-default[{cw}]", pv, pt, best_iteration=it, seconds=round(time.time() - t0, 1))
                        if best is None or r["val_macro_f1"] > best[0]["val_macro_f1"]:
                            best = (r, pv, pt)
                    rec("xgb-default", best[1], best[2], selected=best[0]["model"])
                elif model.endswith("-tuned"):
                    import optuna
                    optuna.logging.set_verbosity(optuna.logging.WARNING)
                    kind = model.split("-")[0]
                    Xt, yt = X_raw[fit][tune], ytr[tune]
                    trials = []

                    def objective(t):
                        p = suggest(kind, t)
                        t1 = time.time()
                        m, it = gbdt_fit(kind, p, Xt, yt, X_raw[va], yva, k, args.threads, args.seed)
                        f_va = float(f1_score(yva, m.predict(X_raw[va]).ravel(), average="macro"))
                        f_te = float(f1_score(yte, m.predict(X_raw[te]).ravel(), average="macro"))
                        trials.append(dict(params=p, val=f_va, test=f_te, iters=it, s=round(time.time() - t1, 1)))
                        return f_va

                    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
                    st.optimize(objective, n_trials=args.trials, timeout=args.tune_timeout)
                    bp = suggest(kind, optuna.trial.FixedTrial(st.best_params))
                    m, it = gbdt_fit(kind, bp, X_raw[fit], ytr, X_raw[va], yva, k, args.threads, args.seed)
                    pv, pt = m.predict(X_raw[va]).ravel(), m.predict(X_raw[te]).ravel()
                    rec(model, pv, pt, params=bp, best_iteration=it, n_trials=len(trials),
                        oracle_test_f1=max(t_["test"] for t_ in trials), best_trial_val=st.best_value,
                        seconds=round(time.time() - t0, 1), trials=trials)
                elif model == "ft":
                    fa = argparse.Namespace(**vars(args))
                    for cw in args.ft_cw.split(","):   # default sqrt only = the SSL table's weighting
                        pv, pt, info = train_ft(Xp[fit], ytr, Xp[va], yva, Xp[te], k, cw, fa, dev)
                        rec(f"ft[{cw}]", pv, pt, **info)
                elif model == "tabpfn":
                    if k > 10:
                        log(f"  tabpfn: {k} classes > 10, skipped"); continue
                    if frac not in [float(x) for x in args.pfn_fractions.split(",")]:
                        log(f"  tabpfn: labels {frac:.0%} not in --pfn-fractions, skipped"); continue
                    from tabpfn import TabPFNClassifier
                    from tabpfn.constants import ModelVersion
                    ctx = strat_sub(np.arange(len(fit)), ytr, args.pfn_max, np.random.default_rng(args.seed + 11))
                    if len(ctx) > args.pfn_max:   # per-class rounding can overshoot by a few rows (TabPFN hard limit)
                        big = np.flatnonzero(ytr[ctx] == np.bincount(ytr[ctx]).argmax())
                        ctx = np.delete(ctx, big[np.random.default_rng(args.seed + 12).choice(
                            len(big), len(ctx) - args.pfn_max, replace=False)])
                    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=dev,
                                                                      random_state=args.seed)
                    clf.fit(X_raw[fit][ctx], ytr[ctx])

                    def pp(Z):
                        return np.concatenate([clf.predict(Z[j:j + 20000]) for j in range(0, len(Z), 20000)])
                    vs = strat_sub(np.arange(len(va)), yva, args.pfn_val, np.random.default_rng(args.seed + 13))
                    pv_s, pt = pp(X_raw[va][vs]), pp(X_raw[te])
                    pv = np.full(len(va), -1); pv[vs] = pv_s   # validation scored on the subsample only
                    r = rec("tabpfn", pv, pt, context_rows=int(len(ctx)), val_rows_scored=int(len(vs)),
                            seconds=round(time.time() - t0, 1))
                    r["val_macro_f1"] = float(f1_score(yva[vs], pv_s, average="macro")); save()
                else:
                    raise ValueError(model)
    log(f"\ntuned.json in {out.resolve()}  ({time.time() - t00:.0f}s)")


if __name__ == "__main__":
    main()
