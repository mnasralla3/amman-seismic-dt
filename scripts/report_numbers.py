"""All numbers quoted in the revised manuscript, from results/*.jsonl.
Writes results/report_numbers.txt and the paired-test tables."""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import numpy as np, pandas as pd
from analyse import load, paired, holm, POL, KEYS

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
out = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

main = load('main_*_osm.jsonl')
main.to_csv(os.path.join(ROOT, 'results', 'tidy_main.csv'), index=False)
sens = load('sens_*_osm.jsonl')
sens.to_csv(os.path.join(ROOT, 'results', 'tidy_sens.csv'), index=False)

# ---------- scenario and network statistics
pr = main[main.policy == 'prior']
say('== scenario statistics (per suite x magnitude): mean/median n_red, n_yel; bs_off; collapses')
g = pr.groupby(['suite', 'mag'])
say(g[['n_red', 'n_yel', 'n_collapse']].agg(['mean', 'median']).round(1).to_string())
say(g[['bs_off_t0', 'bs_off_2h', 'dev_alive', 'n_inst']].agg(['mean', 'min', 'max']).round(4).to_string())
say('reps:', g.rep.nunique().to_dict())

# ---------- value of monitoring data (normal network): prior vs oracle
say('\n== prior vs oracle (normal network)')
for M in sorted(main.mag.unique()):
    s = main[(main.suite == 'main_normal') & (main.mag == M)]
    p, o = s[s.policy == 'prior'], s[s.policy == 'oracle']
    say(f'M{M}: FG prior {p.false_green_occ.mean():,.0f} oracle {o.false_green_occ.mean():,.0f} '
        f'red {100*(1-o.false_green_occ.mean()/p.false_green_occ.mean()):.0f}%  red_flagged prior {100*p.red_flagged.mean():.0f}% oracle {100*o.red_flagged.mean():.0f}% '
        f'red_recall oracle {100*o.red_recall.mean():.0f}%')
for M in sorted(main.mag.unique()):
    s = main[(main.suite == 'main_stress') & (main.mag == M)]
    p, o = s[s.policy == 'prior'], s[s.policy == 'oracle']
    say(f'stress M{M}: FG prior {p.false_green_occ.mean():,.0f} oracle {o.false_green_occ.mean():,.0f} red_flagged oracle {100*o.red_flagged.mean():.0f}%')

# ---------- delivery / overload
say('\n== reports delivered by 120 min, FEAT-FIFO, fraction of instrumented alive')
for (su, M), s in main[(main.policy == 'FEAT-FIFO') & (main.t == 7200)].groupby(['suite', 'mag']):
    say(su, M, 'n_rep/n_inst mean', round((s.n_rep / (s.n_inst * s.dev_alive)).mean(), 3),
        'undelivered', round(1 - (s.n_rep / (s.n_inst * s.dev_alive)).mean(), 3))
lost = main[(main.policy == 'FEAT-FIFO') & (main.t == 7200)].groupby('suite')[['lost_g', 'lost_y', 'lost_r']].mean()
say('lost by tag (FEAT-FIFO, 2h):\n' + lost.round(3).to_string())

# ---------- paired tests, main
tests = []
for t in (300, 600, 1800, 3600, 7200):
    for m in ('false_green_occ', 'red_flagged', 'real_cost'):
        for a, b in (('FEAT-VoI', 'FEAT-FIFO'), ('FEAT-VoI', 'FEAT-SPATIAL'), ('FEAT-VoI', 'FEAT-PRIOR'),
                     ('FEAT-SPATIAL', 'FEAT-FIFO'), ('FEAT-FIFO', 'RAW-FIFO'), ('FEAT-VoI', 'RAW-FIFO'),
                     ('FEAT-SPATIAL', 'RAW-FIFO'), ('FEAT-PRIOR', 'FEAT-FIFO')):
            tests.append(paired(main, a, b, m, t))
T = pd.concat(tests, ignore_index=True)
T.to_csv(os.path.join(ROOT, 'results', 'paired_tests_main.csv'), index=False)
cols = ['suite', 'mag', 't', 'a', 'b', 'metric', 'mean_a', 'mean_b', 'diff', 'rel', 'ci_lo', 'ci_hi', 'p_wilcoxon']
for (a, b) in (('FEAT-FIFO', 'RAW-FIFO'), ('FEAT-VoI', 'FEAT-FIFO'), ('FEAT-VoI', 'FEAT-SPATIAL'), ('FEAT-SPATIAL', 'FEAT-FIFO'), ('FEAT-VoI', 'FEAT-PRIOR')):
    say(f'\n== {a} vs {b}')
    say(T[(T.a == a) & (T.b == b)][cols].round(4).to_string())

# ---------- primary endpoints with Holm (M7 blackout, VoI vs random, red_flagged & real_cost at 30/60)
P = T[(T.suite == 'main_stress') & (T.mag == 7.0) & (T.a == 'FEAT-VoI') & (T.b == 'FEAT-FIFO') &
      (T.metric.isin(['red_flagged', 'real_cost'])) & (T.t.isin([1800, 3600]))].copy()
P['p_holm'] = holm(P.p_wilcoxon.values)
say('\n== primary endpoints (Holm)'); say(P[['metric', 't', 'diff', 'rel', 'p_wilcoxon', 'p_holm']].round(4).to_string())
P2 = T[(T.suite == 'main_stress') & (T.mag == 7.0) & (T.a == 'FEAT-VoI') & (T.b == 'FEAT-SPATIAL') &
       (T.metric.isin(['red_flagged', 'real_cost'])) & (T.t.isin([1800, 3600]))].copy()
P2['p_holm'] = holm(P2.p_wilcoxon.values)
say('\n== VoI vs spatial, same family (Holm)'); say(P2[['metric', 't', 'diff', 'rel', 'p_wilcoxon', 'p_holm']].round(4).to_string())

# ---------- people: false-green occupants avoided per event
say('\n== false-green occupants avoided per event (VoI vs random / spatial), blackout')
for b in ('FEAT-FIFO', 'FEAT-SPATIAL'):
    x = T[(T.suite == 'main_stress') & (T.a == 'FEAT-VoI') & (T.b == b) & (T.metric == 'false_green_occ')]
    say(b + '\n' + x[['mag', 't', 'mean_a', 'mean_b', 'diff', 'ci_lo', 'ci_hi', 'p_wilcoxon']].round(1).to_string())
x = T[(T.a == 'FEAT-FIFO') & (T.b == 'RAW-FIFO') & (T.metric == 'false_green_occ')]
say('features vs raw occupants:\n' + x[['suite', 'mag', 't', 'mean_a', 'mean_b', 'diff', 'rel', 'p_wilcoxon']].round(3).to_string())

# ---------- VoI computing time
v = pd.concat([main, sens])
v = v[v.policy == 'prior'][['suite', 'mag', 'voi_ms', 'voi_ms_max']]
say('\n== VoI update time (ms): mean of per-realisation means', round(v.voi_ms.mean(), 1), 'max', round(v.voi_ms_max.max(), 1))

# ---------- sensitivity
say('\n== sensitivity (M7 blackout, 60 min unless noted)')
ST = []
for t in (600, 1800, 3600, 7200):
    for m in ('false_green_occ', 'red_flagged', 'real_cost'):
        for a, b in (('FEAT-VoI', 'FEAT-FIFO'), ('FEAT-VoI', 'FEAT-SPATIAL'), ('FEAT-FIFO', 'RAW-FIFO'), ('FEAT-SPATIAL', 'FEAT-FIFO')):
            ST.append(paired(sens, a, b, m, t))
ST = pd.concat(ST, ignore_index=True)
ST.to_csv(os.path.join(ROOT, 'results', 'paired_tests_sens.csv'), index=False)
c2 = ['grants', 'p_inst_mid', 'vs30', 'p_code_mid', 's_m', 'p_backhaul', 'cost_rg', 't', 'a', 'b', 'metric', 'mean_b', 'diff', 'rel', 'p_wilcoxon']
for a, b in (('FEAT-VoI', 'FEAT-FIFO'), ('FEAT-VoI', 'FEAT-SPATIAL'), ('FEAT-FIFO', 'RAW-FIFO')):
    say(f'\n-- {a} vs {b}')
    say(ST[(ST.a == a) & (ST.b == b)][c2].round(4).to_string())
sp = sens[sens.policy == 'prior'].groupby(['grants', 'p_inst_mid', 'vs30', 'p_code_mid', 's_m', 'p_backhaul', 'cost_rg'])
say('\nsens scenario stats:\n' + sp[['n_red', 'bs_off_t0', 'n_inst']].mean().round(3).to_string())
oo = sens[sens.policy == 'oracle'].groupby(['grants', 'p_inst_mid', 'vs30', 'p_code_mid', 's_m', 'p_backhaul', 'cost_rg'])
say('\nsens oracle red_flagged / prior FG / oracle FG:\n' + pd.concat([oo.red_flagged.mean(), sp.false_green_occ.mean(), oo.false_green_occ.mean()], axis=1).round(3).to_string())
open(os.path.join(ROOT, 'results', 'report_numbers.txt'), 'w').write('\n'.join(out))
