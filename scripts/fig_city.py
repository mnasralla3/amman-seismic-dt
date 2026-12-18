"""Figure: Amman inventory, archetype mix, fault rupture, median Sa field and NB-IoT sites."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dtwin import city, fragility
from dtwin.hazard import rupture_segment, rjb_km, gmpe_lnsa, to_xy, DST_TRACE
from dtwin.netsim import hex_sites
raw = pd.read_csv('data/amman_buildings.csv', low_memory=False)
df, gxy = city.finalize(raw, np.random.default_rng(7))
T1 = json.load(open('data/archetype_T1.json'))
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(1, 3, figsize=(13, 5.0), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.15, 0.9, 1.2]))
cols = ['#fdae6b', '#e6550d', '#6baed6', '#08519c']
lab = ['A1 2-st pre-code', 'A2 4-st pre-code', 'A3 4-st code', 'A4 8-st code']
A = ax[0]
for k in range(4):
    m = df.k == k
    A.scatter(df.x[m], df.y[m], s=0.15, color=cols[k], label=f'{lab[k]} (n={m.sum():,})', rasterized=True)
A.set_aspect('equal'); A.set_xlabel('East (km)'); A.set_ylabel('North (km)')
A.set_title('(a) OpenStreetMap inventory, 72,768 buildings', fontsize=9)
lg = A.legend(markerscale=25, fontsize=7, loc='lower left')
B = ax[1]
tx, ty = to_xy(DST_TRACE[:, 0], DST_TRACE[:, 1])
B.plot(tx, ty, color='0.5', lw=1, ls='--', label='Dead Sea Transform (simplified)')
for M, c, lw in zip([7.0, 6.5, 6.0], ['#d73027', '#fc8d59', '#fee08b'], [9, 6, 3]):
    r = rupture_segment(M); B.plot(r[:, 0], r[:, 1], color=c, lw=lw, label=f'Rupture M{M} ({np.hypot(*np.diff(r, axis=0).T).sum():.0f} km)', solid_capstyle='butt')
B.scatter(df.x[::20], df.y[::20], s=0.1, color='0.3', rasterized=True)
B.set_aspect('equal'); B.set_xlabel('East (km)'); B.set_title('(b) Scenario ruptures relative to Amman', fontsize=9)
B.set_ylim(-35, 35); B.set_xlim(-45, 12)
B.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
rj = rjb_km(gxy[:, 0], gxy[:, 1], rupture_segment(7.0))
print('Rjb to grid cells, M7.0: %.1f-%.1f km' % (rj.min(), rj.max()))
C = ax[2]
mu, tau, phi = gmpe_lnsa(7.0, rj, np.array([T1['A2-4S-pre']]))
sc = C.scatter(gxy[:, 0], gxy[:, 1], c=np.exp(mu[:, 0]), s=9, marker='s', cmap='YlOrRd')
fig.colorbar(sc, ax=C, shrink=0.8, label='Median $S_a$(0.47 s), M7.0 (g)')
bs = hex_sites(gxy[:, 0].min(), gxy[:, 0].max(), gxy[:, 1].min(), gxy[:, 1].max(), 1.2)
C.scatter(bs[:, 0], bs[:, 1], s=3, color='k', marker='^', label=f'NB-IoT sites (n={len(bs)})')
C.set_aspect('equal'); C.set_xlabel('East (km)'); C.set_title('(c) Median shaking (BSSA14) and network sites', fontsize=9)
C.legend(fontsize=7, loc='lower left')
print('median Sa(0.47s) range %.3f-%.3f g' % (np.exp(mu).min(), np.exp(mu).max()))
fig.savefig('figures/fig_city_scenario.png', dpi=220)
