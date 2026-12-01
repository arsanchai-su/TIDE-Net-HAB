"""R2-1/R2-2: TIDE-Net-E against the tuned baselines.
(1) pooled metrics of default and tuned baselines (does tuning help?);
(2) paired Brier differences, P2-P5, against the five-seed tuned XGBoost/RF (seed-averaged) and the tuned MLP-E (mixture);
(3) the 16 primary endpoints against the best of ALL baselines, default and tuned.
Every test: paired bootstrap over test samples and over station-seasons, 2000 resamples.
Usage: python tuned_tests.py ORIG_PRED_DIR TUNED_PRED_DIR OUT_DIR"""
import sys, os, glob
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, r2_score

PO, PT, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
TAU = np.log1p(1.0); B = 2000
K = ["task", "protocol", "fold", "row", "target"]


def load(task, proto, model):
    d = PT if model.endswith('-T') else PO
    fs = sorted(glob.glob(f'{d}/{task}__{proto}__{model}__s*.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def mixture(g):
    g = g.assign(m2=g.sigma ** 2 + g.mu_lat ** 2)
    a = g.groupby(K).agg(site=('site', 'first'), year=('year', 'first'), y=('y', 'first'), ycens=('ycens', 'first'), yobs=('yobs', 'first'),
                         mu=('mu', 'mean'), mu_lat=('mu_lat', 'mean'), m2=('m2', 'mean'), p_exc=('p_exc', 'mean')).reset_index()
    a['sigma'] = np.sqrt(np.maximum(a.m2 - a.mu_lat ** 2, 1e-6)); return a.drop(columns='m2')


def get(task, proto, name, target):
    """name: 'TIDE-Net-E', 'MLP-E', 'MLP-T-E' (mixtures); 'XGBoost-A', 'RF-A', 'XGBoost-T-A', 'RF-T-A' (seed averages);
    otherwise a single model (first seed)."""
    if name.endswith('-E') or name.endswith('-A'):
        g = load(task, proto, name[:-2]); return mixture(g[g.target == target])
    g = load(task, proto, name); g = g[g.target == target]; return g[g.seed == g.seed.min()]


def metr(g, target):
    yo, yc = g.yobs.astype(bool).values, g.ycens.astype(bool).values; ok = yo & ~yc
    r = {}
    y, ml, sg = g.y.values[ok], g.mu_lat.values[ok], g.sigma.values[ok]; z = (y - ml) / sg
    r['CRPS'] = float(np.mean(sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    r['R2'] = r2_score(y, g.mu.values[ok])
    if target == 'pmc':
        known = yo & (~yc | (g.y.values <= TAU)); lab = ((g.y.values > TAU) & ~yc)[known].astype(int); p = g.p_exc.values[known]
        r['Brier'] = float(np.mean((p - lab) ** 2)); r['AUPRC'] = average_precision_score(lab, p)
    return r


def paired(gA, gB, metric, seed=0):
    m = gA.merge(gB[K + ['p_exc', 'mu_lat', 'sigma']], on=K, suffixes=('_a', '_b'))
    yo, yc = m.yobs.astype(bool).values, m.ycens.astype(bool).values
    if metric == 'CRPS':
        ok = yo & ~yc; y = m.y.values[ok]
        def crps(mu, sg):
            z = (y - mu) / sg; return sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        va, vb = crps(m.mu_lat_a.values[ok], m.sigma_a.values[ok]), crps(m.mu_lat_b.values[ok], m.sigma_b.values[ok])
        cl = (m.site.astype(str) + '_' + m.year.astype(str)).values[ok]; stat = lambda i: va[i].mean() - vb[i].mean()
    else:
        known = yo & (~yc | (m.y.values <= TAU)); lab = ((m.y.values > TAU) & ~yc)[known].astype(int)
        pa, pb = m.p_exc_a.values[known], m.p_exc_b.values[known]; cl = (m.site.astype(str) + '_' + m.year.astype(str)).values[known]
        if metric == 'Brier':
            va, vb = (pa - lab) ** 2, (pb - lab) ** 2; stat = lambda i: va[i].mean() - vb[i].mean()
        else:
            stat = lambda i: (average_precision_score(lab[i], pa[i]) - average_precision_score(lab[i], pb[i])) if lab[i].min() != lab[i].max() else np.nan
    n = len(cl); rng = np.random.default_rng(seed); full = stat(np.arange(n))
    s = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
    b = np.array([stat(np.concatenate([idx[c] for c in rng.choice(u, len(u))])) for _ in range(B)])
    lo, hi = np.nanpercentile(s, [2.5, 97.5]); blo, bhi = np.nanpercentile(b, [2.5, 97.5])
    return full, lo, hi, blo, bhi

TASKS = ['NOW-LC', 'FC-1']; PROTOS = ['P2', 'P3', 'P4', 'P5']

import os as _os
ONLY3 = _os.environ.get('ONLY3') == '1'
# (1) pooled metrics, default vs tuned
rows = []
for task in ([] if ONLY3 else TASKS):
    for proto in PROTOS:
        for name in ['TIDE-Net-E', 'MLP-E', 'MLP-T-E', 'XGBoost-A', 'XGBoost-T-A', 'RF-A', 'RF-T-A', 'Ridge', 'Ridge-T']:
            for tg in ['pmc', 'chl']:
                try: g = get(task, proto, name, tg)
                except Exception: continue
                rows.append(dict(task=task, protocol=proto, model=name, target=tg, **metr(g, tg)))
M = pd.DataFrame(rows)
if not ONLY3: M.to_csv(f'{OUT}/tuned_pooled_metrics.csv', index=False)

# (2) paired Brier, P2-P5, vs tuned comparators
rows = []
for task in ([] if ONLY3 else TASKS):
    for comp in ['XGBoost-T-A', 'RF-T-A', 'MLP-T-E']:
        for proto in PROTOS:
            A = get(task, proto, 'TIDE-Net-E', 'pmc'); Bm = get(task, proto, comp, 'pmc')
            d, lo, hi, blo, bhi = paired(A, Bm, 'Brier')
            rows.append(dict(task=task, comparator=comp, protocol=proto, delta=d, lo=lo, hi=hi, block_lo=blo, block_hi=bhi,
                             sig_better=hi < 0 and bhi < 0, sig_worse=lo > 0 and blo > 0))
T4 = pd.DataFrame(rows)
if not ONLY3: T4.to_csv(f'{OUT}/tuned_brier_paired.csv', index=False)

# (3) primary endpoints vs best of default + tuned baselines
CAND = ['MLP-E', 'MLP-T-E', 'XGBoost', 'XGBoost-T', 'RF', 'RF-T', 'Ridge', 'Ridge-T', 'MLP', 'MLP-T']
rows = []
for task in TASKS:
    for proto in ['P4', 'P5']:
        for met, tg in [('Brier', 'pmc'), ('AUPRC', 'pmc'), ('CRPS', 'pmc'), ('CRPS', 'chl')]:
            A = get(task, proto, 'TIDE-Net-E', tg); va = metr(A, tg)[met]
            best = None
            for c in CAND:
                try: g = get(task, proto, c, tg)
                except Exception: continue
                if c.endswith('-E'): v = metr(g, tg)[met]
                else:   # as in the original analysis: rank single models by their mean over seeds, test the first seed
                    allg = load(task, proto, c); allg = allg[allg.target == tg]
                    v = float(np.mean([metr(h, tg)[met] for _, h in allg.groupby('seed')]))
                if best is None or (v > best[1] if met == 'AUPRC' else v < best[1]): best = (c, v, g)
            d, lo, hi, blo, bhi = paired(A, best[2], met)
            lower = met != 'AUPRC'
            better = (hi < 0 and bhi < 0) if lower else (lo > 0 and blo > 0)
            worse = (lo > 0 and blo > 0) if lower else (hi < 0 and bhi < 0)
            rows.append(dict(task=task, protocol=proto, endpoint=f'{met} ({tg})', TIDE_Net_E=va, best_baseline=best[0], baseline_value=best[1],
                             delta=d, lo=lo, hi=hi, block_lo=blo, block_hi=bhi,
                             verdict='TIDE-Net-E better' if better else ('baseline better' if worse else 'n.s.')))
TP = pd.DataFrame(rows); TP.to_csv(f'{OUT}/tuned_primary_endpoints.csv', index=False)
pd.set_option('display.width', 250)
print(TP.round(4).to_string())
print('verdict counts:', TP.verdict.value_counts().to_dict())
