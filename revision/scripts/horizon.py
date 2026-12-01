"""R2-4: FC-1 skill by forecast horizon (days to the next sampling event)."""
import os, glob
exec(open('/home/claude/w/rev/scripts/tide_lib.py').read())
from sklearn.metrics import average_precision_score, r2_score
PRED = '/home/claude/w/res/preds'
S = DATASETS['FC-1']; gap = S['ctx'][:, 0] * 7.0
K = ["task", "protocol", "fold", "row", "target"]


def load(proto, model):
    fs = sorted(glob.glob(f'{PRED}/FC-1__{proto}__{model}__s*.csv'))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def ens(g):  # equal-weight mixture over seeds (Eq. 9); for tree models = seed average
    g = g.assign(m2=g.sigma ** 2 + g.mu_lat ** 2)
    a = g.groupby(K).agg(y=('y', 'first'), ycens=('ycens', 'first'), yobs=('yobs', 'first'), site=('site', 'first'), year=('year', 'first'),
                         mu=('mu', 'mean'), mu_lat=('mu_lat', 'mean'), m2=('m2', 'mean'), p_exc=('p_exc', 'mean')).reset_index()
    a['sigma'] = np.sqrt(np.maximum(a.m2 - a.mu_lat ** 2, 1e-6)); return a

MODELS = {'TIDE-Net-E': 'TIDE-Net', 'MLP-E': 'MLP', 'XGBoost': 'XGBoost', 'RF': 'RF', 'Persistence': 'Persistence', 'Climatology': 'Climatology'}
BINS = [(0, 7, '≤7 d'), (7, 14, '8–14 d'), (14, 21, '15–21 d')]
rows = []
rng = np.random.default_rng(0)
for proto in ['P4', 'P5']:
    for name, base in MODELS.items():
        g = ens(load(proto, base)); g['gap'] = gap[g.row.values]
        for lo, hi, lab in BINS + [(0, 21, 'all')]:
            b = g[(g.gap > lo) & (g.gap <= hi)]
            p = b[b.target == 'pmc']; yo = p.yobs.astype(bool); yc = p.ycens.astype(bool)
            known = yo & (~yc | (p.y <= TAU['pmc'])); lab_ = ((p.y > TAU['pmc']) & ~yc)[known].astype(int).values; pr = p.p_exc[known].values
            brier = float(np.mean((pr - lab_) ** 2)) if len(lab_) else np.nan
            bs = [np.mean((pr[i] - lab_[i]) ** 2) for i in (rng.integers(0, len(pr), len(pr)) for _ in range(1000))] if len(pr) > 5 else [np.nan]
            ap = average_precision_score(lab_, pr) if lab_.min() != lab_.max() else np.nan
            c = b[b.target == 'chl']; ok = c.yobs.astype(bool) & ~c.ycens.astype(bool)
            r2 = r2_score(c.y[ok], c.mu[ok]) if ok.sum() > 5 else np.nan
            rows.append(dict(protocol=proto, model=name, horizon=lab, n_pmc=len(lab_), prevalence=lab_.mean() if len(lab_) else np.nan,
                             Brier=brier, Brier_lo=np.nanpercentile(bs, 2.5), Brier_hi=np.nanpercentile(bs, 97.5), AUPRC=ap, R2_chl=r2, n_chl=int(ok.sum())))
H = pd.DataFrame(rows)
os.makedirs('/home/claude/w/rev/tables', exist_ok=True)
H.to_csv('/home/claude/w/rev/tables/horizon.csv', index=False)
pd.set_option('display.width', 200)
print(H.round(3).to_string())
