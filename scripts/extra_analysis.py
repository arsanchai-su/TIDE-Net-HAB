"""Extra analyses for the TIDE-Net manuscript, computed from the saved out-of-fold predictions.
1) Table: paired Brier differences TIDE-Net-E vs seed-averaged XGBoost / RF and MLP-E (P2-P5), with
   (a) sample bootstrap and (b) station-season block bootstrap, B = 2000.
2) Primary endpoints re-tested with the station-season block bootstrap.
3) Learned half-lives (mean / median), surrogate-tree fidelity.
Usage: python extra_analysis.py RESULTS_DIR OUT_DIR
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeRegressor, export_text

R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TAU = np.log1p(1.0)
B = 2000
K = ["task", "protocol", "fold", "row", "target"]


def load(task, proto, model):
    fs = sorted(glob.glob(f"{R}/preds/{task}__{proto}__{model}__s*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def mixture(g):  # Eq. 9: equal-weight Gaussian mixture over seeds
    g = g.assign(m2=g.sigma ** 2 + g.mu_lat ** 2)
    a = g.groupby(K).agg(site=("site", "first"), year=("year", "first"), y=("y", "first"), ycens=("ycens", "first"),
                         yobs=("yobs", "first"), mu_lat=("mu_lat", "mean"), m2=("m2", "mean"), p_exc=("p_exc", "mean")).reset_index()
    a["sigma"] = np.sqrt(np.maximum(a.m2 - a.mu_lat ** 2, 1e-6))
    return a.drop(columns="m2")


def get(task, proto, model, target):
    base = model[:-2] if model.endswith("-E") or model.endswith("-A") else model
    g = load(task, proto, base)
    g = g[g.target == target]
    if model.endswith("-E") or model.endswith("-A"):
        return mixture(g)
    return g[g.seed == g.seed.min()]


def paired(gA, gB, target, metric, block, seed=0):
    m = gA.merge(gB[K + ["p_exc", "mu_lat", "sigma"]], on=K, suffixes=("_a", "_b"))
    yo, yc = m.yobs.astype(bool).values, m.ycens.astype(bool).values
    if metric == "CRPS":
        ok = yo & ~yc; y = m.y.values[ok]
        def crps(mu, sg):
            z = (y - mu) / sg
            return sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        va, vb = crps(m.mu_lat_a.values[ok], m.sigma_a.values[ok]), crps(m.mu_lat_b.values[ok], m.sigma_b.values[ok])
        cl = (m.site.astype(str) + "_" + m.year.astype(str)).values[ok]
        stat = lambda i: va[i].mean() - vb[i].mean()
    else:
        known = yo & (~yc | (m.y.values <= TAU)); lab = ((m.y.values > TAU) & ~yc)[known].astype(int)
        pa, pb = m.p_exc_a.values[known], m.p_exc_b.values[known]
        cl = (m.site.astype(str) + "_" + m.year.astype(str)).values[known]
        if metric == "Brier":
            va, vb = (pa - lab) ** 2, (pb - lab) ** 2
            stat = lambda i: va[i].mean() - vb[i].mean()
        else:
            stat = lambda i: (average_precision_score(lab[i], pa[i]) - average_precision_score(lab[i], pb[i])) if lab[i].min() != lab[i].max() else np.nan
    n = len(cl); rng = np.random.default_rng(seed); full = stat(np.arange(n))
    if block:
        ucl = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in ucl}
        draw = lambda: np.concatenate([idx[c] for c in rng.choice(ucl, len(ucl), replace=True)])
    else:
        draw = lambda: rng.integers(0, n, n)
    bs = np.array([stat(draw()) for _ in range(B)]); bs = bs[~np.isnan(bs)]
    return full, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(np.unique(cl)), n


# ---------- 1) Brier differences vs seed-averaged tree ensembles and MLP-E ----------
rows = []
for task in ["NOW-LC", "FC-1"]:
    for comp, label in [("XGBoost-A", "XGBoost"), ("RF-A", "RF"), ("MLP-E", "MLP-E")]:
        for proto in ["P2", "P3", "P4", "P5"]:
            A = get(task, proto, "TIDE-Net-E", "pmc"); Bm = get(task, proto, comp, "pmc")
            d, lo, hi, ncl, n = paired(A, Bm, "pmc", "Brier", block=False)
            _, blo, bhi, _, _ = paired(A, Bm, "pmc", "Brier", block=True)
            rows.append(dict(task=task, comparator=label, protocol=proto, delta=d, ci_lo=lo, ci_hi=hi, sig=hi < 0 or lo > 0,
                             block_lo=blo, block_hi=bhi, block_sig=bhi < 0 or blo > 0, n=n, n_clusters=ncl))
T3 = pd.DataFrame(rows); T3.to_csv(f"{OUT}/table_brier_paired.csv", index=False)
print(T3.round(4).to_string())
print("sample-bootstrap sig (P2-P5, vs XGB/RF):", T3[T3.comparator != "MLP-E"].sig.sum(), "/16;  block:", T3[T3.comparator != "MLP-E"].block_sig.sum())
print("vs MLP-E sig:", T3[T3.comparator == "MLP-E"].sig.sum(), "/8; block:", T3[T3.comparator == "MLP-E"].block_sig.sum())
print("any significantly worse:", ((T3.ci_lo > 0)).sum(), ((T3.block_lo > 0)).sum())

# ---------- 2) primary endpoints with block bootstrap ----------
TP = pd.read_csv(f"{R}/tables/tableP_primary_endpoints.csv")
out = []
for _, r in TP.iterrows():
    met, tgt = r.endpoint.split(" (")[0], r.endpoint.split("(")[1].rstrip(")")
    A = get(r.task, r.protocol, "TIDE-Net-E", tgt); Bm = get(r.task, r.protocol, r.best_baseline, tgt)
    d, blo, bhi, ncl, n = paired(A, Bm, tgt, met, block=True)
    lower_better = met in ("Brier", "CRPS")
    v = "TIDE-Net-E better" if ((bhi < 0) if lower_better else (blo > 0)) else ("baseline better" if ((blo > 0) if lower_better else (bhi < 0)) else "n.s.")
    out.append(dict(r, block_delta=d, block_lo=blo, block_hi=bhi, block_verdict=v, n_clusters=ncl))
TPb = pd.DataFrame(out); TPb.to_csv(f"{OUT}/tableP_with_block.csv", index=False)
print(TPb[["task", "protocol", "endpoint", "best_baseline", "delta", "ci_lo", "ci_hi", "verdict", "block_lo", "block_hi", "block_verdict"]].round(4).to_string())

# ---------- 3) half-lives and surrogate fidelity ----------
info = pd.read_json(f"{R}/tide_info.jsonl", lines=True)
res = {}
if "lambda" in info:
    sel = info[info.tag.str.contains("FC-1__P4__TIDE-Net__") & info["lambda"].notna()]
    hl = np.log(2) / np.array(sel["lambda"].tolist())
    res["halflife_n"] = len(hl); res["halflife_mean"] = hl.mean(0).round(2).tolist(); res["halflife_median"] = np.median(hl, 0).round(2).tolist()
    att = np.array(sel["att_mean"].tolist()); res["att_mean"] = att.mean(0).round(3).tolist()

df = pd.read_csv(f"{R}/data/clean.csv", parse_dates=["date"])
LOWCOST = json.load(open(f"{R}/run_config.json"))["LOWCOST"]; LAB = json.load(open(f"{R}/run_config.json"))["LABPROXY"]
FEATS = LOWCOST + LAB + ["chl", "pmc"]; T = ["chl", "pmc"]
Xs = []
for sid, g in df.groupby("series_id"):
    g = g.sort_values("date").reset_index(drop=True); d8 = g.date.values
    for i in range(len(g) - 1):
        gap = (d8[i + 1] - d8[i]) / np.timedelta64(1, "D")
        if gap <= 0 or gap > 21: continue
        if np.all(np.isnan(g.loc[i + 1, T].values.astype(float))): continue
        Xs.append(g.loc[i, FEATS].values.astype(float))
X = pd.DataFrame(np.array(Xs), columns=FEATS)
res["FC1_N_rebuilt"] = len(X)
d = get("FC-1", "P4", "TIDE-Net-E", "pmc")
Xd = X.iloc[d.row.values].reset_index(drop=True); Xd = Xd.fillna(Xd.median()); prob = d.p_exc.values
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=30).fit(Xd, prob)
res["surrogate_R2"] = round(float(tree.score(Xd, prob)), 3)
res["surrogate_rules_match"] = export_text(tree, feature_names=FEATS)[:60]
json.dump(res, open(f"{OUT}/extra.json", "w"), indent=1)
print(json.dumps(res, indent=1))
