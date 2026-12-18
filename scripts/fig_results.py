"""Figures: tagging performance over time by policy (normal vs blackout networks, by magnitude),
and the sensitivity results."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyse import load, POL, PLAB, PCOL

plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
df = load('main_*_osm.jsonl')
mags = sorted(df.mag.unique())
fig, ax = plt.subplots(2, len(mags), figsize=(4.0 * len(mags), 6.6), sharex=True, constrained_layout=True)
ax = np.atleast_2d(ax)
for i, suite in enumerate(['main_normal', 'main_stress']):
    for j, M in enumerate(mags):
        A = ax[i, j]
        g = df[(df.suite == suite) & (df.mag == M)]
        if g.empty:
            continue
        nrep = g.rep.nunique()
        pr = g[g.policy == 'prior'].false_green_occ.mean()
        orc = g[g.policy == 'oracle'].false_green_occ.mean()
        for p in POL:
            s = g[g.policy == p].groupby('t').false_green_occ
            m, se = s.mean(), s.std() / np.sqrt(s.count())
            t = m.index.values / 60
            A.plot(t, m.values, 'o-', color=PCOL[p], ms=3.5, lw=1.5, label=PLAB[p])
            A.fill_between(t, (m - se).values, (m + se).values, color=PCOL[p], alpha=0.15, lw=0)
        top = max(g[g.policy.isin(POL)].groupby(['policy', 't']).false_green_occ.mean().max(), orc) * 1.15
        if pr <= top:
            A.axhline(pr, color='k', ls=':', lw=1, label='No monitoring data (prior)')
            A.set_ylim(0, max(top, pr * 1.05))
        else:
            A.axhline(top * 0.985, color='k', ls=':', lw=1, label='No monitoring data (prior)')
            A.text(120, top * 0.95, f'prior = {pr:,.0f} (off scale)', ha='right', va='top', fontsize=7.5)
            A.set_ylim(0, top)
        A.axhline(orc, color='k', ls='--', lw=1, label='All reports at t=0 (oracle)')
        A.set_xscale('log'); A.set_xticks([5, 10, 30, 60, 120]); A.set_xticklabels(['5', '10', '30', '60', '120'])
        net = 'normal network' if suite == 'main_normal' else 'regional blackout'
        A.set_title(f'Mw {M}, {net} (n={nrep})', fontsize=9)
        if j == 0:
            A.set_ylabel('Occupants in unsafe buildings\ntagged safe (mean)')
        if i == 1:
            A.set_xlabel('Time after earthquake (min)')
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.09))
fig.savefig(os.path.join(ROOT, 'figures', 'fig_tagging_over_time.png'), dpi=220, bbox_inches='tight')
print('saved')
