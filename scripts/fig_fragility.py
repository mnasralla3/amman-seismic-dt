"""Figure: probabilistic seismic demand models (cloud analysis) and fragility curves."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from dtwin import city
nl = pd.read_csv('data/nlth_results.csv'); meta = pd.read_csv('data/records_meta.csv')
tab = pd.read_csv('results/fragility_table.csv')
names = {'A1-2S-pre': 'A1: 2-storey, pre-code', 'A2-4S-pre': 'A2: 4-storey, pre-code',
         'A3-4S-code': 'A3: 4-storey, code', 'A4-8S-code': 'A4: 8-storey, code'}
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(2, 4, figsize=(11, 5.2), constrained_layout=True)
ds_col = ['#9ecae1', '#4292c6', '#ef6548', '#990000']
ds_name = ['Slight', 'Moderate', 'Extensive', 'Complete']
for j, a in enumerate(city.ARCH_IDS):
    r = tab[tab.arch == a].iloc[0]
    d = nl[nl.arch == a].merge(meta[['rec', f'Sa_{a}']], on='rec')
    sa = d[f'Sa_{a}'].values; idr = np.clip(d.max_idr.fillna(0.1).values, 1e-5, 0.1)
    bad = d.status.ne('ok').values | (d.max_idr.fillna(1).values >= 0.1)
    idr[bad] = 0.1
    A = ax[0, j]
    A.loglog(sa[~bad], idr[~bad], 'o', ms=3, color='0.35', alpha=0.7, label='NLTHA')
    if bad.any(): A.loglog(sa[bad], idr[bad], 'x', ms=5, color='k', label='collapse / non-conv.\n(excluded from fit)')
    xs = np.geomspace(sa.min(), sa.max(), 50)
    A.loglog(xs, np.exp(r.a + r.b * np.log(xs)), color='#08519c', lw=1.5, label='ln IDR = a + b ln Sa')
    for th, c in zip([r.th_slight, r.th_mod, r.th_ext, r.th_com], ds_col):
        A.axhline(th, color=c, lw=0.8, ls='--')
    A.set_title(names[a] + f'\n$T_1$={d.T1.iloc[0]:.2f} s, $R^2$={r.r2:.2f}, $\\sigma$={r.s:.2f}', fontsize=8.5)
    A.set_xlabel('$S_a(T_1)$ (g)')
    if j == 0: A.set_ylabel('Peak inter-storey drift ratio'); A.legend(fontsize=6.5, loc='upper left')
    B = ax[1, j]
    xs = np.linspace(0.01, 3.0, 300)
    for k, (m, c, n) in enumerate(zip([r.Sa50_slight, r.Sa50_mod, r.Sa50_ext, r.Sa50_com], ds_col, ds_name)):
        pnc = norm.cdf(np.log(xs / m) / r.beta)
        pc = norm.cdf(np.log(xs / r.Sa50_collapse) / r.beta_collapse) if np.isfinite(r.Sa50_collapse) else 0 * xs
        B.plot(xs, pc + (1 - pc) * pnc, color=c, lw=1.6, label=f'{n} ({m:.2f} g)')
    if np.isfinite(r.Sa50_collapse):
        B.plot(xs, norm.cdf(np.log(xs / r.Sa50_collapse) / r.beta_collapse), color='k', lw=1, ls=':',
               label=f'Collapse ({r.Sa50_collapse:.2f} g)')
    B.set_xlabel('$S_a(T_1)$ (g)'); B.set_ylim(0, 1); B.set_xlim(0, 3)
    if j == 0: B.set_ylabel('P(DS $\\geq$ ds | $S_a$)')
    B.legend(fontsize=6.5, title=f'non-collapse median, $\\beta$={r.beta:.2f}', title_fontsize=6.5, loc='lower right')
fig.savefig('figures/fig_demand_fragility.png', dpi=220)
print('saved')
