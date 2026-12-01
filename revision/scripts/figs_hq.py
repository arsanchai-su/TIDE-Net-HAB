"""Regenerate every manuscript figure at print resolution (600 dpi) in one consistent style.
Usage: TIDE_RESULTS=... TIDE_CLEAN=... python figs_hq.py OUTDIR
Writes Figure1..Figure8, FigureA1, FigureA2 as PNG (600 dpi) and TIFF (600 dpi, LZW)."""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
from matplotlib.lines import Line2D
from matplotlib import font_manager

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
R = os.environ.get('TIDE_RESULTS', '/home/claude/w/res')
DPI = 600
W_FULL = 7.0          # printed width of a full-width figure (inches)
plt.rcParams.update({
    'font.family': 'Inter', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'lines.linewidth': 1.0, 'savefig.dpi': DPI, 'figure.dpi': 150, 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})
BLUE = '#1f5fbf'; GREY = '#8a8a8a'


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', dpi=DPI, bbox_inches='tight', pad_inches=0.04, facecolor='white')
    fig.savefig(f'{OUT}/{name}.tif', dpi=DPI, bbox_inches='tight', pad_inches=0.04, facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig); print('saved', name)


def panel(ax, s, x=-0.0, y=1.02):
    ax.set_title(s, loc='left', fontsize=8, pad=4)


# ====================================================================== diagrams (Figures 1 and 4)
def box(ax, x, y, w, h, text='', ls='-', lw=1.0, title=None, fs=7.2, tfs=8.5, bold=False):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ls={'-': '-', '--': (0, (4, 2.5)), ':': (0, (1, 1.6))}[ls], lw=lw * (1.9 if bold else 1), ec='k'))
    if title:
        ax.text(x + w / 2, y + h - 0.022, title, ha='center', va='top', fontsize=tfs)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.9, color='k', mutation_scale=7, shrinkA=0, shrinkB=0))


def legend_lines(ax, items, y, xs):
    for (lab, ls), x in zip(items, xs):
        ax.add_line(Line2D([x, x + 0.06], [y, y], ls={'-': '-', '--': (0, (4, 2.5)), ':': (0, (1, 1.6))}[ls], lw=1.2, color='k'))
        ax.text(x + 0.075, y, lab, va='center', fontsize=7.2)


def fig1():
    fig = plt.figure(figsize=(W_FULL, 4.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1.6); ax.set_ylim(0, 1); ax.axis('off')
    # left column
    box(ax, 0.02, 0.555, 0.44, 0.415, title='Input data')
    box(ax, 0.05, 0.72, 0.38, 0.165, 'NOAA GLERL/CIGLR weekly\nmonitoring, western Lake Erie\n2012–2021, 10 stations', ls='--')
    box(ax, 0.05, 0.575, 0.38, 0.13, '1781 surface/bottom samples\n3 NCEI releases merged;\n39% of pMC below detection', ls='--')
    arrow(ax, 0.24, 0.555, 0.24, 0.525)
    box(ax, 0.02, 0.07, 0.44, 0.45, title='Tasks and protocols')
    box(ax, 0.05, 0.285, 0.38, 0.16, 'NOW-LC: soft sensor,\nin-situ inputs only\nFC-1: next visit (≤21 d), K = 6', ls='--')
    arrow(ax, 0.24, 0.285, 0.24, 0.262)
    box(ax, 0.05, 0.095, 0.38, 0.165, 'Leakage-free protocols\nP0 random · P1 event\nP2 forward · P3 station\nP4 year · P5 2019–2021', ls=':')
    # connector to models
    ax.add_line(Line2D([0.46, 0.54, 0.54], [0.18, 0.18, 0.76], lw=0.9, color='k')); arrow(ax, 0.54, 0.76, 0.585, 0.76)
    # models
    box(ax, 0.59, 0.475, 0.99, 0.495, title='Models trained on identical splits')
    box(ax, 0.62, 0.715, 0.455, 0.175, 'A. Reference baselines\nclimatology (station × week),\npersistence, ridge regression')
    box(ax, 1.095, 0.715, 0.455, 0.175, 'B. Tree ensembles\nrandom forest, XGBoost;\nDL/2 targets, residual σ')
    box(ax, 0.62, 0.505, 0.455, 0.19, 'C. Neural baseline\nMLP; MLP-E = 5-seed\nGaussian mixture')
    box(ax, 1.095, 0.505, 0.455, 0.19, 'D. TIDE-Net (proposed)\nmissingness tokens, token dropout,\ntime-decay attention, Tobit head;\nTIDE-Net-E = 5-seed ensemble', bold=True)
    arrow(ax, 0.8475, 0.475, 0.8475, 0.44); arrow(ax, 1.3225, 0.475, 1.3225, 0.44)
    box(ax, 0.59, 0.07, 0.99, 0.365, title='Shared inference')
    box(ax, 0.62, 0.095, 0.455, 0.24, 'Primary endpoints (P4, P5)\nBrier, AUPRC for P(pMC > 1 µg/L);\nCRPS; secondary R², cRMSE', ls=':')
    box(ax, 1.095, 0.095, 0.455, 0.24, 'Statistics and diagnostics\npaired and block bootstrap (2000);\nablation; leakage mechanisms;\nhalf-lives, reliability, rules', ls=':')
    legend_lines(ax, [('Data', '--'), ('Model', '-'), ('Analysis', ':')], 0.025, [0.03, 0.33, 0.63])
    save(fig, 'Figure1')


def fig4():
    fig = plt.figure(figsize=(W_FULL, 3.25)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 2.15); ax.set_ylim(0, 1); ax.axis('off')
    yT, yB, h = 0.60, 0.17, 0.33
    box(ax, 0.02, yT, 0.33, h, 'Event t\nvariables +\nmissing / <DL\nflags', ls='--')
    box(ax, 0.02, yB, 0.33, h, 'Past events\nt−1 … t−6\nelapsed Δt (days)', ls='--')
    box(ax, 0.43, yT, 0.38, h, '(1) Feature tokenizer\nmissing token,\ncensored embedding,\ntoken dropout 0.10')
    box(ax, 0.43, yB, 0.38, h, '(1) Tokenizer\n(shared weights)')
    box(ax, 0.89, yT, 0.34, h, '(2) Event encoder\nTransformer\n2 layers, 4 heads,\nd = 64')
    box(ax, 0.89, yB, 0.34, h, '(2) Event encoder\n(shared)')
    for y in (yT, yB):
        arrow(ax, 0.35, y + h / 2, 0.43, y + h / 2); arrow(ax, 0.81, y + h / 2, 0.89, y + h / 2)
    box(ax, 1.31, 0.32, 0.36, 0.44, '(3) Time-decay\nattention\nscore − λₕ·Δt\nhalf-lives learned\n1.0 / 2.1 / 4.6 / 13.5 wk', bold=True)
    arrow(ax, 1.23, yT + h / 2, 1.31, 0.68); arrow(ax, 1.23, yB + h / 2, 1.31, 0.40)
    box(ax, 1.31, 0.04, 0.36, 0.2, '(4) Station / year\nadversary (GRL)')
    arrow(ax, 1.49, 0.32, 1.49, 0.24)
    box(ax, 1.75, 0.68, 0.38, 0.29, '(5) Tobit head\nμ, σ for\nChl-a, pMC')
    arrow(ax, 1.67, 0.66, 1.75, 0.76)
    box(ax, 1.75, 0.33, 0.38, 0.27, '(6) P(pMC > τ)\n= Φ((μ − τ)/σ)\ncensored mean', ls=':')
    arrow(ax, 1.94, 0.68, 1.94, 0.60)
    box(ax, 1.75, 0.04, 0.38, 0.21, '(7) TIDE-Net-E\n5-seed mixture', ls=':')
    arrow(ax, 1.94, 0.33, 1.94, 0.25)
    legend_lines(ax, [('Input', '--'), ('Learned component', '-'), ('Output', ':')], 0.075, [0.03, 0.43, 0.89])
    save(fig, 'Figure4')


# ====================================================================== data
order = ['WE2', 'WE4', 'WE6', 'WE8', 'WE9', 'WE12', 'WE13', 'WE14', 'WE15', 'WE16']
d = pd.read_csv(f'{R}/data/clean.csv', parse_dates=['date'])
names = {'temp': 'Water temperature', 'ctd_cond': 'Specific conductivity', 'turbidity': 'Turbidity', 'ctd_do': 'Dissolved oxygen', 'ctd_par': 'PAR',
         'ctd_beam': 'Beam attenuation', 'ctd_trans': 'Beam transmission', 'secchi': 'Secchi depth', 'station_depth': 'Station depth',
         'sample_depth_m': 'Sample depth', 'wind': 'Wind speed', 'wave': 'Wave height', 'chl': 'Chl-a (target)', 'pmc': 'pMC (target)'}


def fig2():
    gj = json.load(open('/home/claude/w/geo/lakes.geojson')); erie = [f for f in gj['features'] if 'Erie' in str(f['properties'].get('name', ''))]
    g = d.groupby('site').agg(lat=('lat', 'median'), lon=('lon', 'median'), n=('site', 'size')).reset_index()
    fig, ax = plt.subplots(figsize=(4.4, 4.0)); ax.set_facecolor('#ece8dc')
    for f in erie:
        geom = f['geometry']; polys = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
        for poly in polys:
            for k, ring in enumerate(poly):
                ax.add_patch(Polygon(ring, closed=True, fc='#d3e6f4' if k == 0 else '#ece8dc', ec='#5b7f99', lw=.6))
    off = {'WE9': (-5, 7, 'right'), 'WE6': (4, -13, 'left')}
    for _, r in g.iterrows():
        held = r.n >= 60
        ax.scatter(r.lon, r.lat, s=12 + r.n / 5, c=BLUE if held else 'white', edgecolors=BLUE, lw=.9, zorder=3)
        dx, dy, ha = off.get(r.site, (5, 3, 'left'))
        ax.annotate(f"{r.site} (n={r.n})", (r.lon, r.lat), xytext=(dx, dy), textcoords='offset points', fontsize=6.5, ha=ha, zorder=4)
    ax.plot(-83.555, 41.654, 'k*', ms=6); ax.annotate('Toledo', (-83.555, 41.654), xytext=(4, -10), textcoords='offset points', fontsize=7)
    ax.annotate('Maumee River\nmouth', (-83.46, 41.69), xytext=(-83.585, 41.575), fontsize=6.5, style='italic', color='#3a5a73',
                arrowprops=dict(arrowstyle='-', color='#3a5a73', lw=.5))
    ax.annotate('Detroit\nRiver', (-83.17, 42.03), fontsize=6.5, style='italic', color='#3a5a73')
    ax.annotate('Western basin,\nLake Erie', (-82.98, 41.83), fontsize=7, color='#3a5a73')
    ax.set_xlim(-83.6, -82.75); ax.set_ylim(41.45, 42.1); ax.set_aspect(1 / 0.745); ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
    for s in ('top', 'right'): ax.spines[s].set_visible(True)
    ax.scatter([], [], s=30, c=BLUE, edgecolors=BLUE, label='held out in P3 (n ≥ 60)'); ax.scatter([], [], s=30, c='white', edgecolors=BLUE, label='training only (n < 60)')
    ax.legend(loc='lower right', frameon=True, framealpha=.95, edgecolor='#999999')
    save(fig, 'Figure2')


def fig3():
    cols = plt.cm.tab10(np.arange(10))
    fig = plt.figure(figsize=(W_FULL, 5.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1, 1.75], hspace=0.55, wspace=0.62)
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, :])
    ct = pd.crosstab(d.year, d.site)[order]; bottom = np.zeros(len(ct))
    for i, s in enumerate(order):
        a0.bar(ct.index, ct[s], bottom=bottom, color=cols[i], label=s, width=.8, lw=0); bottom += ct[s].values
    a0.set_xticks(ct.index); a0.set_xticklabels(ct.index, rotation=90); a0.set_ylabel('Samples'); panel(a0, '(a) Samples per year and station')
    a0.set_ylim(0, 345); a0.legend(ncol=4, frameon=False, loc='upper left', handlelength=.8, handletextpad=.3, columnspacing=.6, labelspacing=.2, borderaxespad=0, fontsize=6.5)
    mf = d.groupby('year')[list(names)].apply(lambda g: g.isna().mean()).T
    im = a1.imshow(mf.values, aspect='auto', cmap='Greys', vmin=0, vmax=1)
    a1.set_yticks(range(len(names))); a1.set_yticklabels([names[k] for k in mf.index])
    a1.set_xticks(range(mf.shape[1])); a1.set_xticklabels(mf.columns, rotation=90)
    panel(a1, '(b) Fraction missing, in-situ inputs and targets'); cb = fig.colorbar(im, ax=a1, fraction=.05, pad=.03); cb.set_label('Fraction missing'); cb.outline.set_linewidth(.5)
    for s in a1.spines.values(): s.set_visible(False)
    a1.tick_params(length=0)
    obs = d.pmc.notna() & (d.pmc_cens == 0); cen = d.pmc.notna() & (d.pmc_cens == 1)
    a = a2
    a.scatter(d.doy, np.expm1(d.chl), s=2.2, alpha=.35, color='#2f6b9a', label='Chl-a', lw=0)
    a.scatter(d.doy[obs], np.expm1(d.pmc[obs]), s=2.2, alpha=.5, color='#c4572a', label='pMC, measured', lw=0)
    a.scatter(d.doy[cen], np.expm1(d.pmc[cen]), s=6, marker='v', facecolors='none', edgecolors='#c4572a', lw=.4, alpha=.7, label='pMC, below detection')
    a.axhline(1, color='k', lw=.6, ls='--'); a.text(70, 1.3, '1 µg/L', fontsize=6.8)
    a.set_yscale('log'); a.set_ylim(0.05, 3e4); a.set_xlim(65, 320)
    a.set_xlabel('Day of year'); a.set_ylabel('Concentration (µg/L)'); panel(a, '(c) Seasonality of the targets')
    a.legend(frameon=False, markerscale=2.2, loc='upper left', borderaxespad=0, handletextpad=.2, ncol=3)
    save(fig, 'Figure3')


T2 = pd.read_csv(f'{R}/tables/table2_main.csv')
P6 = ['P0', 'P1', 'P2', 'P3', 'P4', 'P5']


def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 3.0), sharex=True, gridspec_kw=dict(wspace=0.18))
    mk = {'MLP-E': 's', 'RF': '^', 'XGBoost': 'D'}
    for a, task in zip(axs, ['NOW-LC', 'FC-1']):
        s = T2[(T2.task == task) & (T2.target == 'pmc')].pivot_table(index='protocol', columns='model', values='Brier_mean').reindex(P6)
        for i, p in enumerate(P6):
            y = len(P6) - 1 - i; vals = s.loc[p, ['TIDE-Net-E', 'MLP-E', 'RF', 'XGBoost']]
            a.plot([vals.min(), vals.max()], [y, y], color='#dddddd', lw=3.2, solid_capstyle='round', zorder=1)
            for m in ['MLP-E', 'RF', 'XGBoost']:
                a.scatter(vals[m], y, marker=mk[m], s=24, color=GREY, edgecolors='#6d6d6d', lw=.5, zorder=2, label=m if i == 0 else None)
            a.scatter(vals['TIDE-Net-E'], y, s=42, color=BLUE, zorder=3, label='TIDE-Net-E' if i == 0 else None, edgecolors='white', lw=.4)
            a.annotate(f"{vals['TIDE-Net-E']:.3f}", (vals['TIDE-Net-E'], y), xytext=(0, 6.5), textcoords='offset points', ha='center', fontsize=6.3, color=BLUE)
        a.set_yticks(range(len(P6))); a.set_yticklabels(P6[::-1]); a.set_ylim(-0.6, len(P6) - 0.3)
        a.set_xlim(0.088, 0.222); a.grid(axis='x', color='#eeeeee', lw=.6); a.set_axisbelow(True)
        a.set_xlabel('Brier score, P(pMC > 1 µg/L)'); panel(a, task)
    h, l = axs[0].get_legend_handles_labels(); o = [l.index(k) for k in ['TIDE-Net-E', 'MLP-E', 'RF', 'XGBoost']]
    axs[0].legend([h[k] for k in o], [l[k] for k in o], loc='lower right', frameon=False)
    save(fig, 'Figure5')


def fig6():
    info = pd.read_json(f'{R}/tide_info.jsonl', lines=True)
    sel = info[info.tag.str.contains('FC-1__P4__TIDE-Net__') & info['lambda'].notna()]
    lam = np.array(sel['lambda'].tolist()); hl = np.log(2) / lam; att = np.array(sel['att_mean'].tolist())
    fig, ax = plt.subplots(1, 3, figsize=(W_FULL, 2.25), gridspec_kw=dict(wspace=0.38))
    bp = ax[0].boxplot(hl, widths=.55, patch_artist=True, flierprops=dict(marker='o', ms=2.5, mfc='white', mec='#555555', mew=.5),
                       medianprops=dict(color=BLUE, lw=1.2), boxprops=dict(fc='#e8eef8', ec='#333333', lw=.6), whiskerprops=dict(lw=.6), capprops=dict(lw=.6))
    ax[0].set_xticks(range(1, hl.shape[1] + 1)); ax[0].set_xticklabels([f'head {i + 1}' for i in range(hl.shape[1])])
    ax[0].set_ylabel('Memory half-life (weeks)'); panel(ax[0], '(a) Learned time decay (FC-1, P4)')
    ax[1].bar(['t'] + [f't−{k}' for k in range(1, att.shape[1])], att.mean(0), yerr=att.std(0), color=BLUE, width=.65,
              error_kw=dict(lw=.7, capsize=1.8, capthick=.7))
    ax[1].set_ylabel('Attention weight'); ax[1].set_xlabel('Event'); panel(ax[1], '(b) Mean attention by lag')
    # reliability, NOW-LC / P5 (as in the main run: first seed of XGBoost, mixtures for the ensembles)
    tau = np.log1p(1.0)
    def load(m):
        if m.endswith('-E'):
            fs = [f'{R}/preds/NOW-LC__P5__{m[:-2]}__s{s}.csv' for s in range(5)]
            g = pd.concat([pd.read_csv(f) for f in fs]); g = g[g.target == 'pmc']
            return g.groupby(['fold', 'row']).agg(y=('y', 'first'), ycens=('ycens', 'first'), yobs=('yobs', 'first'), p_exc=('p_exc', 'mean')).reset_index()
        g = pd.read_csv(f'{R}/preds/NOW-LC__P5__{m}__s0.csv'); return g[g.target == 'pmc']
    cc = {'XGBoost': '#8a8a8a', 'MLP-E': '#e08a2c', 'TIDE-Net-E': BLUE}
    for m in ['XGBoost', 'MLP-E', 'TIDE-Net-E']:
        g = load(m); yo, yc = g.yobs.astype(bool), g.ycens.astype(bool)
        known = yo & (~yc | (g.y <= tau)); lab = ((g.y > tau) & ~yc)[known].values; pr = g.p_exc[known].values
        bins = np.linspace(0, 1, 11); bi = np.clip(np.digitize(pr, bins) - 1, 0, 9)
        fr = [lab[bi == k].mean() if (bi == k).sum() > 5 else np.nan for k in range(10)]
        ax[2].plot((bins[:-1] + bins[1:]) / 2, fr, 'o-', ms=3, lw=1.1 if m == 'TIDE-Net-E' else .9, color=cc[m], label=m, zorder=3 if m == 'TIDE-Net-E' else 2)
    ax[2].plot([0, 1], [0, 1], 'k--', lw=.6); ax[2].set_xlim(0, 1); ax[2].set_ylim(-0.02, 1.02)
    ax[2].set_xlabel('Predicted P(pMC > 1 µg/L)'); ax[2].set_ylabel('Observed frequency'); panel(ax[2], '(c) Reliability, NOW-LC, P5')
    ax[2].legend(frameon=False, loc='upper left', handlelength=1.4)
    save(fig, 'Figure6')


def fig7():
    sys.path.insert(0, '/home/claude/w/rev/scripts'); os.environ.setdefault('TIDE_CLEAN', f'{R}/data/clean.csv')
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        import tide_lib as TL
    S = TL.DATASETS['NOW-LC']; temp = np.asarray(S['X'][:, S['feats'].index('temp')], float); doy = S['meta'].doy.values.astype(float)
    fs = [f'{R}/preds/NOW-LC__P4__TIDE-Net__s{s}.csv' for s in range(5)]
    g = pd.concat([pd.read_csv(f) for f in fs]); g = g[g.target == 'pmc']
    g = g.groupby('row').agg(y=('y', 'first'), ycens=('ycens', 'first'), yobs=('yobs', 'first'), p=('p_exc', 'mean')).reset_index()
    g['T'] = temp[g.row]; g['D'] = doy[g.row]; g = g.dropna(subset=['T'])
    tau = np.log1p(1.0); yo, yc = g.yobs.astype(bool), g.ycens.astype(bool)
    g['known'] = yo & (~yc | (g.y <= tau)); g['lab'] = ((g.y > tau) & ~yc).astype(float)
    tg = np.linspace(12, 28.5, 70); dg = np.linspace(140, 300, 70); TT, DD = np.meshgrid(tg, dg)
    w = np.exp(-0.5 * (((TT[..., None] - g['T'].values) / 1.5) ** 2 + ((DD[..., None] - g['D'].values) / 12) ** 2))
    sw = w.sum(-1); Z = (w * g.p.values).sum(-1) / np.maximum(sw, 1e-9); Z[sw < 3] = np.nan
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(5.6, 4.3)); ax = fig.add_axes([0.0, 0.02, 0.86, 0.96], projection='3d')
    Zm = np.ma.masked_invalid(Z)
    surf = ax.plot_surface(TT, DD, Zm, cmap='Blues', vmin=0, vmax=0.9, rstride=1, cstride=1, lw=0, antialiased=True, alpha=.92)
    ax.contour(TT, DD, Zm, levels=[0.10, 0.25, 0.50], zdir='z', offset=0, cmap='Blues', vmin=-0.3, vmax=0.7, linewidths=.8)
    k = g[g.known]; tb = np.arange(12, 30, 2); db = np.arange(135, 315, 15)
    k = k.assign(tb=np.digitize(k['T'], tb), db=np.digitize(k['D'], db))
    obs = k.groupby(['tb', 'db']).agg(n=('lab', 'size'), f=('lab', 'mean'), T=('T', 'mean'), D=('D', 'mean')).reset_index(); obs = obs[obs.n >= 8]
    ax.scatter(obs['T'], obs['D'], obs['f'], color='k', s=7, depthshade=False, label='Observed exceedance frequency (bins, n ≥ 8)')
    ax.set_xlabel('Water temperature (°C)', labelpad=2); ax.set_ylabel('Day of year', labelpad=2); ax.zaxis.set_rotate_label(False); ax.set_zlabel('P(pMC > 1 µg/L)', labelpad=4, rotation=90)
    ax.set_zlim(0, 1); ax.view_init(elev=24, azim=-128); ax.tick_params(pad=0, labelsize=6.5)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis): a_.pane.set_facecolor('#f6f6f6'); a_._axinfo['grid']['linewidth'] = .4
    cax = fig.add_axes([0.86, 0.25, 0.022, 0.5]); cb = fig.colorbar(surf, cax=cax); cb.set_label('TIDE-Net-E predicted probability'); cb.outline.set_linewidth(.5)
    ax.legend(loc='upper left', frameon=False, bbox_to_anchor=(0.02, 0.98))
    save(fig, 'Figure7')


def fig8():
    ps = ['P0', 'P1', 'P3', 'P4', 'P5']; lab = ['P0\nrandom', 'P1\nevent', 'P3\nstation', 'P4\nyear', 'P5\n2019–21']
    sty = {'TIDE-Net-E': dict(color=BLUE, marker='o', ls='-', lw=1.8, ms=3.5), 'XGBoost': dict(color='#444444', marker='D', ls='--', lw=1, ms=3.2),
           'RF': dict(color='#7a7a7a', marker='^', ls='-', lw=1, ms=3.5), 'MLP-E': dict(color='#a8a8a8', marker='s', ls=':', lw=1.2, ms=3.2),
           'Ridge': dict(color='#c4c4c4', marker='v', ls='-.', lw=1, ms=3.5)}
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.75), gridspec_kw=dict(wspace=0.28))
    for a, tg, ttl in zip(axs, ['chl', 'pmc'], ['(a) Chl-a soft sensor (NOW-LC)', '(b) pMC soft sensor (NOW-LC)']):
        s = T2[(T2.task == 'NOW-LC') & (T2.target == tg)].pivot_table(index='protocol', columns='model', values='R2_mean').reindex(ps)
        for m in ['XGBoost', 'RF', 'MLP-E', 'Ridge', 'TIDE-Net-E']:
            a.plot(range(len(ps)), s[m].values, label=m, zorder=3 if m == 'TIDE-Net-E' else 2, **sty[m])
        a.set_xticks(range(len(ps))); a.set_xticklabels(lab); a.set_ylabel('R² (log1p scale)'); a.grid(axis='y', color='#eeeeee', lw=.6); a.set_axisbelow(True)
        panel(a, ttl); a.set_xlim(-0.25, len(ps) - 0.75)
    h, l = axs[1].get_legend_handles_labels(); o = [l.index(k) for k in ['TIDE-Net-E', 'XGBoost', 'RF', 'MLP-E', 'Ridge']]
    axs[1].legend([h[k] for k in o], [l[k] for k in o], frameon=False, loc='lower left', handlelength=2.6)
    save(fig, 'Figure8')


def figA1():
    models = ['Climatology', 'Persistence', 'Ridge', 'RF', 'XGBoost', 'MLP-E', 'TIDE-Net-E']; mc = ['#bbbbbb', '#888888', '#8c6d31', '#31a354', '#756bb1', '#e6550d', BLUE]
    fig, axs = plt.subplots(2, 2, figsize=(W_FULL, 4.3), sharex=True, gridspec_kw=dict(hspace=0.32, wspace=0.22))
    for i, task in enumerate(['NOW-LC', 'FC-1']):
        for j, tg in enumerate(['chl', 'pmc']):
            a = axs[i, j]
            for k, m in enumerate(models):
                s = T2[(T2.task == task) & (T2.target == tg) & (T2.model == m)].set_index('protocol').reindex(P6).CRPS_mean
                if s.isna().all(): continue
                a.plot(np.arange(6) + (k - 3) * 0.07, s.values, 's' if m == 'TIDE-Net-E' else 'o', ms=4 if m == 'TIDE-Net-E' else 3.2, color=mc[k], label=m, ls='none',
                       mec='white' if m == 'TIDE-Net-E' else mc[k], mew=.3)
            panel(a, f"({'abcd'[2 * i + j]}) {task}, {'Chl-a' if tg == 'chl' else 'pMC'}"); a.set_xticks(range(6)); a.set_xticklabels(P6)
            a.grid(axis='y', color='#eeeeee', lw=.6); a.set_axisbelow(True)
            if j == 0: a.set_ylabel('CRPS (log1p scale)')
    h, l = [], []
    for a in axs.flat:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01), handletextpad=.2, columnspacing=1.2)
    fig.subplots_adjust(bottom=0.11)
    save(fig, 'FigureA1')


def figA2():
    imp = pd.read_csv(f'{R}/tables/table6_perm_importance.csv', header=[0, 1], index_col=0)
    imp.columns = ['XGBoost, random split', 'TIDE-Net, random split', 'XGBoost, last-year hold-out', 'TIDE-Net, last-year hold-out']
    lab = {**names, 'is_bottom': 'Bottom sample', 'doy_sin': 'Day of year (sin)', 'doy_cos': 'Day of year (cos)'}
    imp = imp.loc[imp.iloc[:, 1].sort_values().index]
    fig, ax = plt.subplots(figsize=(5.0, 4.2)); y = np.arange(len(imp)); h = .2; cc = ['#9ecae1', '#3182bd', '#fdae6b', '#e6550d']
    for k, c in enumerate(imp.columns): ax.barh(y + (1.5 - k) * h, imp[c], h, color=cc[k], label=c, lw=0)
    ax.set_yticks(y); ax.set_yticklabels([lab.get(i, i) for i in imp.index]); ax.axvline(0, color='k', lw=.5)
    ax.set_ylim(-0.6, len(imp) - 0.4)
    ax.set_xlabel('Permutation importance (decrease in Chl-a R²)'); ax.legend(frameon=False, loc='lower right')
    save(fig, 'FigureA2')


for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, figA1, figA2]:
    f()
