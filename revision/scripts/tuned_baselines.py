"""R2-1: tuned baselines on the SAME inner-validation set as TIDE-Net.

For every task, shift protocol (P2-P5) and outer fold:
  * the inner split (tr_in, va) is exactly the one TIDE-Net used (inner_split, seed 0);
  * N_CONFIG random hyper-parameter configurations per model and target are fitted on tr_in and scored on va by the
    criterion that early-stops TIDE-Net: the censored (Tobit) negative log-likelihood, with sigma = SD of the
    uncensored validation residuals;
  * the best configuration is refitted with the five seeds (0-4) on tr_in; XGBoost and the MLP early-stop on va
    (MLP: patience 30 epochs, as TIDE-Net), sigma = SD of va residuals, p from Equation (7);
  * predictions are saved as <task>__<protocol>__<model>-T__s<seed>.csv in the format of the main runs.
Usage: python tuned_baselines.py MODEL [MODEL ...]     (MODEL in RF, XGBoost, MLP, Ridge)
Environment: TIDE_RESULTS (output root), TIDE_CLEAN (clean.csv), TIDE_LIB (tide_lib.py), N_CONFIG (default 20)."""
import os, sys, json, copy, time
exec(open(os.environ.get('TIDE_LIB', '/home/claude/w/rev/scripts/tide_lib.py')).read())
from scipy.stats import norm

N_CONFIG = int(os.environ.get('N_CONFIG', 20))
SEEDS = [0, 1, 2, 3, 4]
PROTOS = ['P2', 'P3', 'P4', 'P5']
TASKS = ['NOW-LC', 'FC-1']
OUT = os.path.join(RESULTS_DIR, 'preds_tuned'); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(RESULTS_DIR, 'tuned_configs.jsonl')


def sample_config(name, rng):
    if name == 'RF':
        return dict(max_depth=rng.choice([None, 6, 10, 16]).item() if False else [None, 6, 10, 16][rng.integers(4)],
                    min_samples_leaf=int(rng.choice([1, 2, 5, 10, 20])), max_features=float(rng.choice([0.2, 0.33, 0.5, 0.7, 1.0])))
    if name == 'XGBoost':
        return dict(max_depth=int(rng.integers(2, 9)), learning_rate=float(10 ** rng.uniform(-2, np.log10(0.2))),
                    subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.4, 1.0)),
                    min_child_weight=float(10 ** rng.uniform(0, 1)), reg_lambda=float(10 ** rng.uniform(-1, 1)), gamma=float(rng.uniform(0, 1)))
    if name == 'MLP':
        hs = [(32,), (64,), (128,), (64, 64), (128, 64), (128, 128)]
        return dict(hidden_layer_sizes=hs[rng.integers(len(hs))], alpha=float(10 ** rng.uniform(-5, -1)),
                    learning_rate_init=float(10 ** rng.uniform(-4, -2)), batch_size=int(rng.choice([32, 64, 128])))
    if name == 'Ridge':
        return dict(alpha=float(10 ** rng.uniform(-3, 3)))


def fit_predict(name, cfg, Xtr, ytr, Xva, yva_ok, Xte, seed):
    """returns predictions on (va, te). yva_ok = (Xva_ok, yva_ok) for early stopping."""
    if name == 'RF':
        m = RandomForestRegressor(n_estimators=300, n_jobs=1, random_state=seed, **cfg).fit(Xtr, ytr)
        return m.predict(Xva), m.predict(Xte)
    if name == 'Ridge':
        m = Ridge(alpha=cfg['alpha']).fit(Xtr, ytr); return m.predict(Xva), m.predict(Xte)
    if name == 'XGBoost':
        m = xgb.XGBRegressor(n_estimators=2000, tree_method='hist', verbosity=0, random_state=seed, early_stopping_rounds=50, n_jobs=1, **cfg)
        Xe, ye = yva_ok
        m.fit(Xtr, ytr, eval_set=[(Xe, ye)], verbose=False)
        return m.predict(Xva), m.predict(Xte)
    if name == 'MLP':   # manual early stopping on the shared inner-validation set (patience 30 epochs, as TIDE-Net)
        Xe, ye = yva_ok
        m = MLPRegressor(max_iter=1, warm_start=True, random_state=seed, shuffle=True, **cfg)
        best, best_state, wait = np.inf, None, 0
        for ep in range(600):
            m.fit(Xtr, ytr)
            l = float(np.mean((m.predict(Xe) - ye) ** 2))
            if l < best - 1e-6: best, best_state, wait = l, (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_)), 0
            else:
                wait += 1
                if wait >= 30: break
        m.coefs_, m.intercepts_ = best_state
        return m.predict(Xva), m.predict(Xte)


def tobit_nll(y, cens, mu, sigma):
    z = (y - mu) / sigma
    return float(-np.mean(np.where(cens, norm.logcdf(z), norm.logpdf(z) - np.log(sigma))))


def run_fold(name, S, tr_in, va, te, rng):
    prep = fit_prep(S, tr_in); miss_cols = np.where(np.isnan(S['X'][tr_in]).any(0))[0]
    Xtr, Xva, Xte = (baseline_matrix(S, i, prep, miss_cols) for i in (tr_in, va, te))
    res = {s: {} for s in SEEDS}; chosen = {}
    for j, t in enumerate(TARGETS):
        y = y_sub(S, j); ok_tr = S['YO'][tr_in, j]; ok_va = S['YO'][va, j] & ~S['YC'][va, j]; obs_va = S['YO'][va, j]
        ytrue = S['Y'][va, j]; cens = S['YC'][va, j]
        es = (Xva[ok_va], y[va][ok_va])
        best = (np.inf, None)
        for c in range(N_CONFIG):
            cfg = sample_config(name, rng)
            pv, _ = fit_predict(name, cfg, Xtr[ok_tr], y[tr_in][ok_tr], Xva, es, Xva[:1], seed=0)
            sig = max(float(np.std((y[va] - pv)[ok_va])), 1e-3)
            score = tobit_nll(ytrue[obs_va], cens[obs_va], pv[obs_va], sig)
            if np.isfinite(score) and score < best[0]: best = (score, cfg)
        chosen[t] = dict(cfg=best[1], val_nll=best[0])
        for s in SEEDS if name != 'Ridge' else [0]:
            pv, pt = fit_predict(name, best[1], Xtr[ok_tr], y[tr_in][ok_tr], Xva, es, Xte, seed=s)
            sig = max(float(np.std((y[va] - pv)[ok_va])), 1e-3)
            res[s][t] = (pt.astype(np.float32), np.full(len(te), sig, np.float32))
    return res, chosen


def run_model(name):
    order = [(t, p) for t in TASKS for p in PROTOS]
    if os.environ.get('ORDER') == 'reverse': order = order[::-1]
    for task, proto in order:
        S = DATASETS[task]
        if True:
            paths = {s: os.path.join(OUT, f'{task}__{proto}__{name}-T__s{s}.csv') for s in (SEEDS if name != 'Ridge' else [0])}
            if all(os.path.exists(p) for p in paths.values()): continue
            t0 = time.time(); rows = {s: [] for s in paths}
            rng = np.random.default_rng(12345)
            for fold, (tr, te) in enumerate(outer_splits(S, proto, seed=0)):
                if len(te) == 0 or len(tr) < 30: continue
                tr_in, va = inner_split(S, tr, proto, 0)     # the inner split TIDE-Net seed 0 used
                res, chosen = run_fold(name, S, tr_in, va, te, rng)
                with open(LOG, 'a') as f: f.write(json.dumps(dict(task=task, protocol=proto, model=name, fold=fold,
                                                                  chosen={k: dict(cfg={a: (list(b) if isinstance(b, tuple) else b) for a, b in v['cfg'].items()}, val_nll=v['val_nll']) for k, v in chosen.items()})) + '\n')
                clim = {t: climatology(S, tr_in, te, j) for j, t in enumerate(TARGETS)}
                for s in paths:
                    for j, t in enumerate(TARGETS):
                        mu, sg = res[s][t]
                        rows[s].append(pd.DataFrame(dict(task=task, protocol=proto, model=name + '-T', seed=s, fold=fold, row=te,
                                                         site=S['meta'].site.values[te], year=S['meta'].year.values[te], target=t,
                                                         y=S['Y'][te, j], ycens=S['YC'][te, j], yobs=S['YO'][te, j], mu=mu, sigma=sg, mu_lat=mu,
                                                         p_exc=norm.cdf((mu - TAU[t]) / sg), clim=clim[t])))
            for s, p in paths.items(): pd.concat(rows[s], ignore_index=True).to_csv(p, index=False)
            print(f'done {task} {proto} {name}-T  {time.time()-t0:7.1f}s', flush=True)

for name in sys.argv[1:]:
    run_model(name)
