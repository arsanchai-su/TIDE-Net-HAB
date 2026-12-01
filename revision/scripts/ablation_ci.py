"""R2-5: uncertainty of the ablation. Full TIDE-Net (seeds 0-2) vs each ablated variant (seeds 0-2).
(a) seed-level mean +- SD; (b) paired difference of the 3-seed averages with 95% CIs from a sample bootstrap and a
station-season block bootstrap (2000 resamples)."""
import glob, numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score
PRED = '/home/claude/w/res/preds'; TAU = np.log1p(1.0); B = 2000
K = ["fold", "row", "target"]


def load(task, proto, model, seeds=(0, 1, 2)):
    return pd.concat([pd.read_csv(f'{PRED}/{task}__{proto}__{model}__s{s}.csv') for s in seeds], ignore_index=True)


def labels(g):
    yo, yc = g.yobs.astype(bool).values, g.ycens.astype(bool).values
    known = yo & (~yc | (g.y.values <= TAU)); lab = ((g.y.values > TAU) & ~yc)[known].astype(int)
    return known, lab


def per_seed(g):
    out = {}
    for s, h in g.groupby('seed'):
        p = h[h.target == 'pmc']; kn, lab = labels(p); pr = p.p_exc.values[kn]
        out[s] = dict(Brier=np.mean((pr - lab) ** 2), AUPRC=average_precision_score(lab, pr))
    return pd.DataFrame(out).T


def avg(g):
    return g.groupby(K).agg(y=('y', 'first'), ycens=('ycens', 'first'), yobs=('yobs', 'first'), site=('site', 'first'),
                            year=('year', 'first'), p_exc=('p_exc', 'mean')).reset_index()

VARIANTS = ['-tokdrop', '-misstok', '-censor', '-adv', '-decay', '-history']
rows = []
rng = np.random.default_rng(0)
for task in ['FC-1', 'NOW-LC']:
    for proto in ['P4', 'P5']:
        full = load(task, proto, 'TIDE-Net'); fs = per_seed(full); fa = avg(full[full.target == 'pmc'])
        for v in VARIANTS:
            fn = glob.glob(f'{PRED}/{task}__{proto}__TIDE-Net{v}__s0.csv')
            if not fn: continue
            ab = load(task, proto, 'TIDE-Net' + v); as_ = per_seed(ab); aa = avg(ab[ab.target == 'pmc'])
            m = fa.merge(aa[K + ['p_exc']], on=K, suffixes=('_f', '_a'))
            kn, lab = labels(m); pf, pa = m.p_exc_f.values[kn], m.p_exc_a.values[kn]
            cl = (m.site.astype(str) + '_' + m.year.astype(str)).values[kn]
            for met in ['Brier', 'AUPRC']:
                if met == 'Brier':
                    stat = lambda i: np.mean((pa[i] - lab[i]) ** 2) - np.mean((pf[i] - lab[i]) ** 2)
                else:
                    stat = lambda i: (average_precision_score(lab[i], pa[i]) - average_precision_score(lab[i], pf[i])) if lab[i].min() != lab[i].max() else np.nan
                n = len(lab); d0 = stat(np.arange(n))
                bs = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
                u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
                bb = np.array([stat(np.concatenate([idx[c] for c in rng.choice(u, len(u))])) for _ in range(B)])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]); blo, bhi = np.nanpercentile(bb, [2.5, 97.5])
                rows.append(dict(task=task, protocol=proto, variant=v, metric=met,
                                 full_mean=fs[met].mean(), full_sd=fs[met].std(ddof=1), abl_mean=as_[met].mean(), abl_sd=as_[met].std(ddof=1),
                                 delta=d0, lo=lo, hi=hi, block_lo=blo, block_hi=bhi,
                                 sig=(lo > 0 or hi < 0), block_sig=(blo > 0 or bhi < 0)))
A = pd.DataFrame(rows)
A.to_csv('/home/claude/w/rev/tables/ablation_ci.csv', index=False)
pd.set_option('display.width', 220)
print(A.round(4).to_string())
