import sys, glob, numpy as np, pandas as pd
R=sys.argv[1]; K=["task","protocol","fold","row","target"]
def ld(t,p,m):
    d=pd.concat(pd.read_csv(f) for f in glob.glob(f"{R}/preds/{t}__{p}__{m}__s*.csv")); return d[d.target=="chl"]
def avg(d): return d.groupby(K).agg(y=("y","first"),ycens=("ycens","first"),yobs=("yobs","first"),site=("site","first"),year=("year","first"),mu=("mu","mean")).reset_index()
rng=np.random.default_rng(0)
for t,p,c in [("NOW-LC","P4","XGBoost"),("NOW-LC","P4","RF"),("FC-1","P5","XGBoost"),("NOW-LC","P5","RF"),("FC-1","P4","RF")]:
    a=avg(ld(t,p,"TIDE-Net")); b=avg(ld(t,p,c)); m=a.merge(b[K+["mu"]],on=K,suffixes=("_a","_b"))
    m=m[m.yobs.astype(bool)&~m.ycens.astype(bool)]; y=m.y.values; pa=m.mu_a.values; pb=m.mu_b.values
    cl=(m.site.astype(str)+m.year.astype(str)).values; u=np.unique(cl); idx={k:np.where(cl==k)[0] for k in u}
    r2=lambda i:(1-((y[i]-pa[i])**2).sum()/((y[i]-y[i].mean())**2).sum())-(1-((y[i]-pb[i])**2).sum()/((y[i]-y[i].mean())**2).sum())
    s=np.array([r2(rng.integers(0,len(y),len(y))) for _ in range(2000)])
    bl=np.array([r2(np.concatenate([idx[k] for k in rng.choice(u,len(u))])) for _ in range(2000)])
    print(t,p,c,"d=%.3f"%r2(np.arange(len(y))),"sample CI",np.percentile(s,[2.5,97.5]).round(3),"block CI",np.percentile(bl,[2.5,97.5]).round(3))
