"""Figure 1: framework of the coupled seismic-communication digital twin."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 110); ax.set_ylim(0, 45); ax.axis('off')
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='0.25', lw=1))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontweight='bold', fontsize=9)
    ax.text(x + w / 2, y + h - 6.0, body, ha='center', va='top', fontsize=7.6, linespacing=1.35)
def arrow(x0, y0, x1, y1, txt=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=12, lw=1.2, color='0.25', connectionstyle=f'arc3,rad={rad}'))
    if txt: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.2, txt, ha='center', va='bottom', fontsize=7, color='0.25', style='italic')
cH, cS, cN, cI = '#fde0c5', '#e3eef9', '#e2f0d9', '#efe3f6'
box(1, 26, 20, 18, '1 Scenario hazard', 'Dead Sea Transform rupture\nBSSA14 medians\nCorrelated residuals\n(JB09 x BJ08)', cH)
box(27, 26, 22, 18, '2 Building damage', 'OpenSeesPy RC archetypes\n600 NLTHA, cloud models\nHazus drift states\n72,768 OSM buildings', cS)
box(27, 2, 22, 18, '3 Network failure', 'Rooftop sites on host bldg\nSubstation power + battery\nTR 38.901 coupling loss\nAccess-grant budget', cN)
box(55, 2, 22, 18, '4 Report delivery', 'SimPy discrete events\nEdge features (2 kbit)\nor raw waveforms (1 Mbit)\nFIFO / prior / VoI order', cN)
box(55, 26, 22, 18, '5 Bayesian inference', 'Risk-model prior\n+ delivered drift reports\nExact Gaussian posterior\non a 600 m grid', cI)
box(83, 26, 25, 18, '6 Tagging and scoring', 'Bayes-optimal green/\nyellow/red tags\nscored against simulated\ntrue damage, 5-120 min', cI)
arrow(21.6, 35, 26.4, 35, 'Sa field')
arrow(11, 25.4, 26.4, 11, 'PGA field', rad=0.25)
arrow(38, 25.4, 38, 20.6)
ax.text(39.2, 23, 'red hosts,\nsensor loss', fontsize=7, style='italic', color='0.25', ha='left', va='center')
arrow(49.6, 11, 54.4, 11)
ax.text(52, 13.0, 'alive\nsites', fontsize=7, style='italic', color='0.25', ha='center', va='bottom')
arrow(68, 20.6, 68, 25.4)
ax.text(69.2, 23, 'reports\nby time t', fontsize=7, style='italic', color='0.25', ha='left', va='center')
arrow(77.6, 35, 82.4, 35)
ax.add_patch(FancyArrowPatch((63, 25.4), (63, 20.6), arrowstyle='-|>', mutation_scale=12, lw=1.2, color='#7b3294', ls='--'))
ax.text(61.8, 23, 'VoI priority\n(every 60 s)', fontsize=6.8, color='#7b3294', ha='right', va='center')
ax.text(38, 22.8, '', fontsize=7)
fig.savefig('figures/fig_framework.png', dpi=220, bbox_inches='tight')
print('saved')
