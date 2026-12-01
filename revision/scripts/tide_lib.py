import os, sys, json, time, math, glob, warnings, itertools, hashlib, io, zipfile, re, unicodedata
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    os.system("pip -q install xgboost scikit-learn>=1.3 > /dev/null")

import types; torch=types.SimpleNamespace(device=lambda x: x, cuda=types.SimpleNamespace(is_available=lambda: False), __version__='stub', manual_seed=lambda s: None); nn=None; F=None
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.tree import DecisionTreeRegressor, export_text
import xgboost as xgb

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, "| torch", torch.__version__, "| xgboost", xgb.__version__)

# ---------------- CONFIG ----------------
CFG = dict(
    QUICK_MODE = False,          # True = fast smoke test (1 seed, few epochs, few folds)
    USE_SYNTHETIC = False,       # True = run on synthetic data (pipeline testing only, NOT for the paper)
    MOUNT_DRIVE = True,          # save results to Google Drive (survives disconnects)
    DRIVE_DIR = "/content/drive/MyDrive/HAB_TIDE_Net_v3",   # v3: new folder (new data + new columns); v1/v2 caches are not reused
    STATION_REGEX = r"^WE\d+$",  # keep only fixed stations (sites are normalised first: 'WE02' -> 'WE2'); drops 'WE 2013.4', '2017.3', '1-AUG' …
    KEEP_DEPTHS = ["Surface", "Bottom"],   # drop 'Scum' and 'Mid-Column' samples (non-routine; 'Benthic' is mapped to Bottom)
    MIN_TRAIN_OBS = 20,          # a feature with fewer observed values in the training fold is treated as missing (fold-specific)
    Z_CLIP = 8.0,                # clip standardised inputs to ±Z_CLIP
    # ---- data: 2012–2021 = three NCEI accessions (ESSD 2023, Data availability) ----
    ACCESSIONS = {"0187718": "2012–2018", "0209116": "2019", "0254720": "2020–2021"},
    FALLBACK_URLS = [            # used if the crawler cannot find the 2012–2018 file
        "https://www.nodc.noaa.gov/archive/arc0135/0187718/2.2/data/0-data/lake_erie_habs_field_sampling_results_2012_2018_v2.csv",
    ],
    LOCAL_DATA_PATH = "",        # optional: a CSV/XLSX file OR a folder of them (e.g. files you downloaded by hand); overrides the download
    COLUMN_OVERRIDES = {},       # manual fixes if a release uses unexpected headers, e.g. {"2020-2021": {"site": "StationID", "chl": "Chla_ugL"}}
    REQUIRE_FULL_PERIOD = True,  # stop with instructions if 2019–2021 could not be obtained (set False to run on whatever was found)
    EXTERNAL_TEST_FROM = 2019,   # P5: train < 2019, test >= 2019
    SEEDS = [0, 1, 2, 3, 4],     # 5 seeds; TIDE-Net-E / MLP-E are the mixture over these seeds
    ABLATION_SEEDS = 3,          # ablations use the first 3 seeds (runtime)
    TOKEN_DROPOUT = 0.10,        # (1) probability of masking an observed input token during training
    TARGETS = ["chl", "pmc"],    # extracted chlorophyll-a, particulate microcystin
    MC_THRESHOLD = 1.0,          # µg/L — WHO provisional drinking-water guideline for MC-LR (change to 6 / 8 / 20 for recreational analyses)
    K_HISTORY = 6,               # past sampling events used by the forecaster
    MAX_FORECAST_GAP_DAYS = 21,  # next event must be within this many days to form a forecast sample
    MIN_SITE_SAMPLES = 60,       # stations with fewer samples are never held out in LOSO (they stay in training)
    MIN_TRAIN_YEARS = 2,         # forward chaining starts once this many years are available
    N_FOLDS = 5,
    DROP_FEATURE_MISSING_FRAC = 0.97,
    # TIDE-Net hyper-parameters (fixed a priori, identical across protocols)
    D_MODEL = 64, N_HEADS = 4, N_LAYERS = 2, DROPOUT = 0.15,
    LR = 1e-3, WEIGHT_DECAY = 1e-4, BATCH = 128, MAX_EPOCHS = 300, PATIENCE = 30,
    ADV_WEIGHT = 0.1, EXCEED_WEIGHT = 0.5,
)
if CFG["QUICK_MODE"]:
    CFG.update(SEEDS=[0, 1], ABLATION_SEEDS=1, MAX_EPOCHS=40, PATIENCE=8, N_FOLDS=3)

RESULTS_DIR = os.environ.get("TIDE_RESULTS","results")
if IN_COLAB and CFG["MOUNT_DRIVE"]:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        RESULTS_DIR = CFG["DRIVE_DIR"]
    except Exception as e:
        print("Drive not mounted:", e)
for sub in ["", "preds", "figures", "tables", "data"]:
    os.makedirs(os.path.join(RESULTS_DIR, sub), exist_ok=True)
print("Results ->", os.path.abspath(RESULTS_DIR))

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

df = pd.read_csv(os.environ['TIDE_CLEAN'], parse_dates=['date'])

def present(cols, min_obs=0.0):
    keep = []
    for c in cols:
        if c in df and df[c].notna().mean() > (1 - CFG["DROP_FEATURE_MISSING_FRAC"]): keep.append(c)
    return keep

ALWAYS = ["is_bottom", "doy_sin", "doy_cos"]
LOWCOST = present(["temp", "ctd_cond", "turbidity", "ctd_do", "ctd_par", "ctd_beam", "ctd_trans", "secchi", "station_depth", "sample_depth_m", "wind", "wave"]) + ALWAYS
LABPROXY = present(["pc", "poc", "pon", "tss", "vss", "doc", "cdom", "tp", "tdp", "srp", "nh3", "nox", "urea", "dmc"])
FC_FEATS = LOWCOST + LABPROXY + ["chl", "pmc"]
TARGETS = CFG["TARGETS"]
print("LOWCOST :", LOWCOST); print("LABPROXY:", LABPROXY)

def _event_arrays(d, feats):
    X = d[feats].values.astype(np.float32)
    C = np.stack([d[f + "_cens"].values if f + "_cens" in d else np.zeros(len(d)) for f in feats], 1).astype(np.float32)
    return X, C

def build_nowcast(d, feats, name):
    d = d[d[TARGETS].notna().any(axis=1)].reset_index(drop=True)
    X, C = _event_arrays(d, feats)
    Y = d[TARGETS].values.astype(np.float32); YC = d[[t + "_cens" for t in TARGETS]].values.astype(bool); YO = ~np.isnan(Y)
    meta = d[["site", "depth_cat", "date", "year", "week", "event_id", "series_id", "doy"]].copy()
    return dict(name=name, feats=feats, X=X, C=C, Xh=None, Ch=None, dt=None, hmask=None, Y=Y, YC=YC, YO=YO,
                ctx=np.zeros((len(d), 1), np.float32), meta=meta, persist=None, frame=d)

def build_forecast(d, feats, name, K=CFG["K_HISTORY"], max_gap=CFG["MAX_FORECAST_GAP_DAYS"]):
    Xs, Cs, Xh, Ch, DT, HM, Y, YC, YO, CTX, P, PO, metas = [], [], [], [], [], [], [], [], [], [], [], [], []
    for sid, g in d.groupby("series_id"):
        g = g.sort_values("date").reset_index(drop=True)
        X, C = _event_arrays(g, feats); dates = g.date.values
        for i in range(len(g) - 1):
            gap = (dates[i + 1] - dates[i]) / np.timedelta64(1, "D")
            if gap <= 0 or gap > max_gap: continue
            yt = g.loc[i + 1, TARGETS].values.astype(np.float32)
            if np.all(np.isnan(yt)): continue
            hx = np.full((K, len(feats)), np.nan, np.float32); hc = np.zeros((K, len(feats)), np.float32)
            hd = np.zeros(K, np.float32); hm = np.zeros(K, bool)
            for k in range(1, K + 1):
                j = i - k
                if j < 0: break
                hx[k - 1], hc[k - 1] = X[j], C[j]; hd[k - 1] = (dates[i] - dates[j]) / np.timedelta64(1, "D"); hm[k - 1] = True
            Xs.append(X[i]); Cs.append(C[i]); Xh.append(hx); Ch.append(hc); DT.append(hd); HM.append(hm)
            Y.append(yt); YC.append(g.loc[i + 1, [t + "_cens" for t in TARGETS]].values.astype(bool)); YO.append(~np.isnan(yt))
            CTX.append([gap / 7.0]); P.append(g.loc[i, TARGETS].values.astype(np.float32))
            m = g.loc[i + 1, ["site", "depth_cat", "date", "year", "week", "event_id", "series_id", "doy"]].to_dict(); metas.append(m)
    A = lambda z, t=np.float32: np.asarray(z, dtype=t)
    return dict(name=name, feats=feats, X=A(Xs), C=A(Cs), Xh=A(Xh), Ch=A(Ch), dt=A(DT), hmask=A(HM, bool), Y=A(Y), YC=A(YC, bool),
                YO=A(YO, bool), ctx=A(CTX), meta=pd.DataFrame(metas), persist=A(P), frame=None)

def add_leaky_rolling(d, feats, w=2):
    """L4: centred rolling means (use FUTURE values) — a common preprocessing mistake."""
    d = d.copy(); new = []
    for f in [f for f in feats if f not in ALWAYS]:
        nm = f + "_roll_c"; d[nm] = d.groupby("series_id")[f].transform(lambda s: s.rolling(2 * w + 1, center=True, min_periods=1).mean())
        d[nm + "_cens"] = 0; new.append(nm)
    return d, feats + new

DATASETS = {
    "NOW-LC": build_nowcast(df, LOWCOST, "NOW-LC"),
    "NOW-LAB": build_nowcast(df, LOWCOST + LABPROXY, "NOW-LAB"),
    "FC-1": build_forecast(df, FC_FEATS, "FC-1"),
}
_dl, _fl = add_leaky_rolling(df, LOWCOST)
DATASETS["NOW-LC-LEAKYPREP"] = build_nowcast(_dl, _fl, "NOW-LC-LEAKYPREP"); DATASETS["NOW-LC-LEAKYPREP"]["leaky_scaler"] = True
for k, S in DATASETS.items():
    print(f"{k:18s} N={len(S['Y']):5d}  F={S['X'].shape[1]:3d}  history={'yes' if S['Xh'] is not None else 'no'}")

def _group_kfold(groups, k, rng):
    ug = np.array(sorted(set(groups))); rng.shuffle(ug)
    for chunk in np.array_split(ug, k):
        te = np.isin(groups, chunk); yield np.where(~te)[0], np.where(te)[0]

def outer_splits(S, protocol, seed=0):
    m = S["meta"]; n = len(m); rng = np.random.default_rng(seed); k = CFG["N_FOLDS"]
    if protocol == "P0":
        idx = rng.permutation(n)
        for ch in np.array_split(idx, k): yield np.setdiff1d(np.arange(n), ch), np.sort(ch)
    elif protocol == "P1":
        yield from _group_kfold(m.event_id.values, k, rng)
    elif protocol == "P2":
        yrs = sorted(m.year.unique())
        for y in yrs[CFG["MIN_TRAIN_YEARS"]:]:
            yield np.where(m.year < y)[0], np.where(m.year == y)[0]
    elif protocol == "P3":
        cnt = m.site.value_counts(); big = sorted(cnt[cnt >= CFG["MIN_SITE_SAMPLES"]].index)
        if CFG["QUICK_MODE"]: big = big[:3]
        for s in big: yield np.where(m.site != s)[0], np.where(m.site == s)[0]
    elif protocol == "P4":
        yrs = sorted(m.year.unique())
        if CFG["QUICK_MODE"]: yrs = yrs[-3:]
        for y in yrs: yield np.where(m.year != y)[0], np.where(m.year == y)[0]
    elif protocol == "P5":   # external temporal validation: develop on < EXTERNAL_TEST_FROM, test on >= it (one fold)
        tr, te = np.where(m.year < CFG["EXTERNAL_TEST_FROM"])[0], np.where(m.year >= CFG["EXTERNAL_TEST_FROM"])[0]
        if len(tr) and len(te): yield tr, te
    else: raise ValueError(protocol)

def inner_split(S, tr, protocol, seed=0):
    m = S["meta"].iloc[tr]; rng = np.random.default_rng(seed + 999)
    if protocol == "P0":
        v = rng.random(len(tr)) < 0.15
    elif protocol == "P1":
        ev = m.event_id.unique(); vev = rng.choice(ev, max(1, int(0.15 * len(ev))), replace=False); v = m.event_id.isin(vev).values
    elif protocol in ("P2", "P4", "P5"):
        v = (m.year == m.year.max()).values
    elif protocol == "P3":
        cnt = m.site.value_counts(); cand = cnt[cnt >= CFG["MIN_SITE_SAMPLES"]].index.tolist() or cnt.index.tolist()
        v = (m.site == rng.choice(cand)).values
    if v.all() or (~v).sum() < 20: v = rng.random(len(tr)) < 0.15
    return tr[~v], tr[v]

class Prep:
    """Fold-specific scaler. Features with < MIN_TRAIN_OBS observed training values (e.g. wind/wave, which start in 2015)
    or ~zero variance are marked INACTIVE and treated as missing in train AND test, so a model never sees raw,
    unscaled values of a variable it was not trained on (this caused the v1 MLP blow-up under P2)."""
    def fit(self, X):
        n = (~np.isnan(X)).sum(0)
        self.mean = np.nanmean(X, 0); self.std = np.nanstd(X, 0); self.median = np.nanmedian(X, 0)
        self.active = (n >= CFG["MIN_TRAIN_OBS"]) & (np.nan_to_num(self.std) > 1e-3)
        self.mean[~self.active] = 0; self.median[~self.active] = 0; self.std[~self.active] = 1
        return self
    def _mask(self, X):
        X = np.array(X, dtype=np.float32, copy=True); X[..., ~self.active] = np.nan; return X
    def tf(self, X):
        """returns (scaled values with missing -> 0, observed mask)"""
        X = self._mask(X); M = ~np.isnan(X)
        Z = np.clip((X - self.mean) / self.std, -CFG["Z_CLIP"], CFG["Z_CLIP"]); Z = np.where(M, Z, 0.0)
        return Z.astype(np.float32), M.astype(np.float32)
    def tf_median(self, X):
        X = self._mask(X); Z = np.where(np.isnan(X), self.median, X)
        return np.clip((Z - self.mean) / self.std, -CFG["Z_CLIP"], CFG["Z_CLIP"]).astype(np.float32)

def fit_prep(S, tr):
    return Prep().fit(S["X"] if S.get("leaky_scaler") else S["X"][tr])

TAU = {"pmc": np.log1p(CFG["MC_THRESHOLD"]), "chl": np.log1p(20.0)}

def y_sub(S, j):
    """log1p target with censored -> log1p(DL/2)"""
    y = S["Y"][:, j].copy(); c = S["YC"][:, j]
    y[c] = np.log1p(np.expm1(y[c]) / 2.0); return y

def baseline_matrix(S, idx, prep, Xmiss_cols):
    Z = prep.tf_median(S["X"][idx]); M = np.isnan(S["X"][idx])[:, Xmiss_cols].astype(np.float32)
    parts = [Z, M, S["C"][idx]]
    if S["Xh"] is not None:
        j = [S["feats"].index(t) for t in TARGETS]
        lag = S["Xh"][idx][:, 0, :][:, j]; lagz = np.clip((lag - prep.mean[j]) / prep.std[j], -CFG["Z_CLIP"], CFG["Z_CLIP"])
        parts += [np.nan_to_num(lagz), np.isnan(lag).astype(np.float32), S["ctx"][idx], S["dt"][idx][:, :1] / 7.0]
    return np.concatenate(parts, 1).astype(np.float32)

def climatology(S, tr, te, j):
    m = S["meta"]; y = y_sub(S, j); ok = S["YO"][tr, j]
    d = pd.DataFrame({"site": m.site.values[tr][ok], "week": m.week.values[tr][ok], "y": y[tr][ok]})
    sw = d.groupby(["site", "week"]).y.mean(); w = d.groupby("week").y.mean(); g = d.y.mean()
    out = np.empty(len(te), np.float32)
    for i, (s, wk) in enumerate(zip(m.site.values[te], m.week.values[te])):
        out[i] = sw.get((s, wk), w.get(wk, g)) if (s, wk) in sw.index else w.get(wk, g)
    return out

def run_baseline(name, S, tr_in, va, te, seed):
    prep = fit_prep(S, tr_in); miss_cols = np.where(np.isnan(S["X"][tr_in]).any(0))[0]
    out = {}
    Xtr, Xva, Xte = (baseline_matrix(S, i, prep, miss_cols) for i in (tr_in, va, te))
    for j, t in enumerate(TARGETS):
        y = y_sub(S, j); ok_tr = S["YO"][tr_in, j]; ok_va = S["YO"][va, j] & ~S["YC"][va, j]
        if name == "Climatology":
            pv, pt = climatology(S, tr_in, va, j), climatology(S, tr_in, te, j)
        elif name == "Persistence":
            pc = S["persist"][:, j].copy(); cl_va, cl_te = climatology(S, tr_in, va, j), climatology(S, tr_in, te, j)
            pv = np.where(np.isnan(pc[va]), cl_va, pc[va]); pt = np.where(np.isnan(pc[te]), cl_te, pc[te])
        else:
            if name == "Ridge": mdl = Ridge(alpha=1.0)
            elif name == "RF": mdl = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)
            elif name == "MLP": mdl = MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=600, early_stopping=True, random_state=seed)
            elif name == "XGBoost":
                mdl = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                       min_child_weight=2, random_state=seed, early_stopping_rounds=50, tree_method="hist", verbosity=0)
            if name == "XGBoost" and ok_va.sum() > 5:
                mdl.fit(Xtr[ok_tr], y[tr_in][ok_tr], eval_set=[(Xva[ok_va], y[va][ok_va])], verbose=False)
            else:
                if name == "XGBoost": mdl.set_params(early_stopping_rounds=None, n_estimators=300)
                mdl.fit(Xtr[ok_tr], y[tr_in][ok_tr])
            pv, pt = mdl.predict(Xva), mdl.predict(Xte)
        res = (y[va] - pv)[ok_va]; sig = float(np.std(res)) if len(res) > 3 else 1.0
        out[t] = (pt.astype(np.float32), np.full(len(te), max(sig, 1e-3), np.float32))
    return out

PRED_DIR = os.path.join(RESULTS_DIR, "preds"); INFO_PATH = os.path.join(RESULTS_DIR, "tide_info.jsonl")
BASELINES_DET = {"Climatology", "Persistence", "Ridge"}

def run(task, protocol, model, seed, variant="full"):
    tag = f"{task}__{protocol}__{model}{'' if variant=='full' else variant}__s{seed}"
    path = os.path.join(PRED_DIR, tag + ".csv")
    if os.path.exists(path): return pd.read_csv(path)
    S = DATASETS[task]; rows = []; t0 = time.time()
    for fold, (tr, te) in enumerate(outer_splits(S, protocol, seed=0)):   # outer folds fixed across seeds/models
        if len(te) == 0 or len(tr) < 30: continue
        tr_in, va = inner_split(S, tr, protocol, seed)
        if model == "TIDE-Net":
            raise RuntimeError("TIDE-Net not available in harness")
            with open(INFO_PATH, "a") as f: f.write(json.dumps(dict(tag=tag, fold=fold, **info)) + "\n")
        else:
            res = run_baseline(model, S, tr_in, va, te, seed)
        clim = {t: climatology(S, tr_in, te, j) for j, t in enumerate(TARGETS)}
        for j, t in enumerate(TARGETS):
            mu, sg = res[t][0], res[t][1]; mu_lat = res[t][2] if len(res[t]) > 2 else mu
            rows.append(pd.DataFrame(dict(task=task, protocol=protocol, model=model + ("" if variant == "full" else variant), seed=seed, fold=fold,
                                          row=te, site=S["meta"].site.values[te], year=S["meta"].year.values[te], target=t,
                                          y=S["Y"][te, j], ycens=S["YC"][te, j], yobs=S["YO"][te, j], mu=mu, sigma=sg, mu_lat=mu_lat,
                                          p_exc=norm.cdf((mu_lat - TAU[t]) / sg), clim=clim[t])))
    out = pd.concat(rows, ignore_index=True); out.to_csv(path, index=False)
    print(f"  done {tag:55s} {time.time()-t0:6.1f}s"); return out

def run_grid(tasks, protocols, models, seeds=None, variants=("full",), ensembles=True):
    seeds = seeds or CFG["SEEDS"]; outs = []
    for task, proto, model in itertools.product(tasks, protocols, models):
        if model == "Persistence" and DATASETS[task]["persist"] is None: continue
        for v in (variants if model == "TIDE-Net" else ("full",)):
            for s in (seeds if model not in BASELINES_DET else [seeds[0]]):
                outs.append(run(task, proto, model, s, v))
    P = pd.concat(outs, ignore_index=True)
    return add_ensembles(P) if ensembles else P

def add_ensembles(P, members=("TIDE-Net", "MLP")):
    """(7) Deep ensemble = equal-weight Gaussian mixture over seeds (seed = -1). Applied identically to MLP (fair comparator)."""
    P = P[~P.model.str.contains("-E")] if "model" in P else P      # idempotent: rebuild ensembles from members
    out = [P]
    for base in sorted(set(P.model)):
        if not (base == "MLP" or base.startswith("TIDE-Net")): continue
        g = P[(P.model == base) & (P.seed >= 0)]
        if g.seed.nunique() < 2: continue
        k = ["task", "protocol", "fold", "row", "target"]
        g = g.assign(m2=g.sigma ** 2 + g.mu_lat ** 2)
        a = g.groupby(k).agg(site=("site", "first"), year=("year", "first"), y=("y", "first"), ycens=("ycens", "first"), yobs=("yobs", "first"),
                              clim=("clim", "first"), mu=("mu", "mean"), mu_lat=("mu_lat", "mean"), m2=("m2", "mean"), p_exc=("p_exc", "mean")).reset_index()
        a["sigma"] = np.sqrt(np.maximum(a.m2 - a.mu_lat ** 2, 1e-6)); a = a.drop(columns="m2")
        name = "TIDE-Net-E" + base[len("TIDE-Net"):] if base.startswith("TIDE-Net") else base + "-E"
        out.append(a.assign(model=name, seed=-1))
    return pd.concat(out, ignore_index=True)

def metrics(g, target):
    g = g.reset_index(drop=True); g["yobs"] = g.yobs.astype(bool); g["ycens"] = g.ycens.astype(bool)
    ok = g.yobs & ~g.ycens; y, p = g.y[ok], g.mu[ok]
    r = dict(n=int(ok.sum()))
    # censoring-consistent RMSE over ALL observed rows: a '<DL' row only counts as an error if the prediction exceeds DL
    ob = g.yobs; e = np.where(g.ycens[ob], np.maximum(0, g.mu[ob] - g.y[ob]), g.mu[ob] - g.y[ob])
    if ob.sum() > 5: r.update(cRMSE=float(np.sqrt(np.mean(e ** 2))), bias_unc=float(np.mean((p - y))) if ok.sum() else np.nan)
    if ok.sum() > 5:   # CRPS of the (latent) Gaussian predictive distribution on uncensored rows — proper scoring rule
        ml = (g.mu_lat if "mu_lat" in g else g.mu)[ok]; sg = g.sigma[ok]; z = (y - ml) / sg
        r["CRPS"] = float(np.mean(sg * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    if ok.sum() > 5:
        r.update(RMSE=np.sqrt(mean_squared_error(y, p)), MAE=mean_absolute_error(y, p), R2=r2_score(y, p),
                 Skill_vs_clim=1 - np.sqrt(mean_squared_error(y, p)) / max(1e-9, np.sqrt(mean_squared_error(y, g.clim[ok]))))
    if target == "pmc":
        tau = TAU["pmc"]; known = g.yobs & (~g.ycens | (g.y <= tau)); lab = ((g.y > tau) & ~g.ycens)[known].astype(int)
        prob = (g.p_exc[known] if "p_exc" in g else norm.cdf((g.mu[known] - tau) / g.sigma[known])).clip(1e-6, 1 - 1e-6)
        if lab.nunique() == 2:
            r.update(AUROC=roc_auc_score(lab, prob), AUPRC=average_precision_score(lab, prob), Brier=brier_score_loss(lab, prob),
                     Recall50=float(((prob >= .5) & (lab == 1)).sum() / max(1, lab.sum())), prevalence=float(lab.mean()))
    return pd.Series(r)

def boot_ci(g, stat="R2", B=300, seed=0):
    ok = (g.yobs.astype(bool) & ~g.ycens.astype(bool)).values; y, p = g.y.values[ok], g.mu.values[ok]
    if len(y) < 10: return np.nan, np.nan
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); v.append(r2_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])

def summarise(P):
    keys = ["task", "protocol", "model", "target"]
    rows = []
    for k, g in P.groupby(keys + ["seed"], sort=True):
        rows.append(dict(zip(keys + ["seed"], k), **metrics(g, k[3]).to_dict()))
    per_seed = pd.DataFrame(rows)
    num = [c for c in per_seed.columns if c not in keys + ["seed"]]
    agg = per_seed.groupby(keys)[num].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    ci_rows = []
    for k, g in P.groupby(keys, sort=True):
        lo, hi = boot_ci(g[g.seed == g.seed.min()]); ci_rows.append(dict(zip(keys, k), R2_lo=lo, R2_hi=hi))
    ci = pd.DataFrame(ci_rows).set_index(keys)
    return agg.join(ci).reset_index(), per_seed

def leakage_gap(summ, ref="P0", metric="R2_mean"):
    piv = summ.pivot_table(index=["task", "model", "target"], columns="protocol", values=metric)
    for p in [c for c in piv.columns if c != ref]: piv[f"gap_{ref}-{p}"] = piv[ref] - piv[p]
    return piv.round(3)