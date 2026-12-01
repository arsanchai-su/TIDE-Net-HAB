"""Station map (manuscript Figure 2). Usage: python station_map.py RESULTS_DIR OUT_DIR [ne_10m_lakes.geojson]"""
import sys, os, urllib.request, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
R, O = sys.argv[1], sys.argv[2]; CFG = {"MIN_SITE_SAMPLES": 60}
GEO = sys.argv[3] if len(sys.argv) > 3 else os.path.join(R, "data", "ne_10m_lakes.geojson")
if not os.path.exists(GEO):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_lakes.geojson", GEO)
# station map
import json as _json
from matplotlib.patches import Polygon
gj = _json.load(open(GEO)); erie = [f for f in gj['features'] if 'Erie' in str(f['properties'].get('name', ''))]
dd = pd.read_csv(f'{R}/data/clean.csv')
g = dd.groupby('site').agg(lat=('lat', 'median'), lon=('lon', 'median'), n=('site', 'size')).reset_index()
fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=300); ax.set_facecolor('#e8e4d8')
for f in erie:
    geom = f['geometry']; polys = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
    for poly in polys:
        for k, ring in enumerate(poly):
            ax.add_patch(Polygon(ring, closed=True, fc='#cfe3f2' if k == 0 else '#e8e4d8', ec='#5b7f99', lw=.7))
off = {'WE9': (-6, 8, 'right'), 'WE6': (4, -16, 'left')}
for _, r in g.iterrows():
    h = r.n >= CFG["MIN_SITE_SAMPLES"]
    ax.scatter(r.lon, r.lat, s=20 + r.n / 4, c='#1f4e79' if h else 'white', edgecolors='#1f4e79', lw=1, zorder=3)
    dx, dy, ha = off.get(r.site, (5, 4, 'left'))
    ax.annotate(f"{r.site} (n={r.n})", (r.lon, r.lat), xytext=(dx, dy), textcoords='offset points', fontsize=7, ha=ha, zorder=4)
ax.plot(-83.555, 41.654, 'k*', ms=8); ax.annotate('Toledo', (-83.555, 41.654), xytext=(4, -11), textcoords='offset points', fontsize=8)
ax.annotate('Maumee River\nmouth', (-83.46, 41.69), xytext=(-83.58, 41.58), fontsize=7, style='italic', color='#3a5a73', arrowprops=dict(arrowstyle='-', color='#3a5a73', lw=.6))
ax.annotate('Detroit\nRiver', (-83.17, 42.03), fontsize=7, style='italic', color='#3a5a73')
ax.annotate('Western basin,\nLake Erie', (-82.98, 41.83), fontsize=8, color='#3a5a73')
ax.set_xlim(-83.6, -82.75); ax.set_ylim(41.45, 42.1); ax.set_aspect(1 / 0.745); ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
ax.scatter([], [], s=40, c='#1f4e79', label='held out in P3 (n ≥ 60)'); ax.scatter([], [], s=40, c='white', edgecolors='#1f4e79', label='training only (n < 60)')
ax.legend(loc='lower right', fontsize=7, frameon=True); plt.tight_layout(); plt.savefig(f'{O}/fig_stations.png', dpi=300, bbox_inches='tight')
