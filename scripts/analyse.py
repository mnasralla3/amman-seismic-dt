"""Tables and figures from the Monte Carlo results (paired comparisons across policies)."""
import sys, os, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

POL = ['RAW-FIFO', 'FEAT-FIFO', 'FEAT-SPATIAL', 'FEAT-PRIOR', 'FEAT-VoI']
PLAB = {'RAW-FIFO': 'Raw waveforms, FIFO', 'FEAT-FIFO': 'Edge features, random order',
        'FEAT-SPATIAL': 'Edge features, spatially balanced',
        'FEAT-PRIOR': 'Edge features, damage-prior priority', 'FEAT-VoI': 'Edge features, VoI scheduler (proposed)'}
PCOL = {'RAW-FIFO': '#969696', 'FEAT-FIFO': '#4292c6', 'FEAT-SPATIAL': '#41ab5d', 'FEAT-PRIOR': '#fd8d3c', 'FEAT-VoI': '#cb181d'}
METRICS = ['false_green_occ', 'false_green_n', 'red_flagged', 'red_recall', 'real_cost', 'acc']
TIMES = [300, 600, 1800, 3600, 7200]


def load(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'results', pattern))):
        suite = os.path.basename(f).replace('_osm.jsonl', '').replace('sens_a', 'sens').replace('sens_b', 'sens')
        for line in open(f):
            r = json.loads(line)
            c = r['cfg']
            base = dict(suite=suite, mag=c['mag'], grants=c['grants'], blackout=c['blackout'],
                        p_backup=c['p_backup'], vs30=c['vs30'], p_inst_mid=c['p_inst_mid'], rep=r['rep'],
                        n_red=r['n_red'], n_yel=r['n_yel'], n_inst=r['n_inst'], bs_off_t0=r['bs_off_t0'],
                        bs_off_2h=r['bs_off_2h'], dev_alive=r['dev_alive'], p_code_mid=c.get('p_code_mid', 0.45),
                        s_m=c.get('s_m', 0.15), p_backhaul=c.get('p_backhaul', 0.0), cost_rg=c.get('cost_rg', 10.0),
                        cfg_index=r.get('cfg_index'), n_collapse=r.get('n_collapse'), voi_ms=r.get('voi_ms'),
                        voi_ms_max=r.get('voi_ms_max'))
            for p in ('prior', 'oracle'):
                rows.append(dict(base, policy=p, t=0, **{m: r[p].get(m) for m in METRICS}))
            for p in POL:
                if p not in r:
                    continue
                for t in TIMES:
                    d = r[p][str(t)]
                    rows.append(dict(base, policy=p, t=t, n_rep=d['n_rep'], **{m: d.get(m) for m in METRICS},
                                     lost_g=r[p]['lost_by_tag'][0], lost_y=r[p]['lost_by_tag'][1], lost_r=r[p]['lost_by_tag'][2]))
    return pd.DataFrame(rows)


KEYS = ('suite', 'mag', 'grants', 'blackout', 'vs30', 'p_inst_mid', 'p_code_mid', 's_m', 'p_backhaul', 'cost_rg')


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def paired(df, a, b, metric, t, keys=KEYS):
    """Paired difference a - b over realisations: mean, bootstrap 95% CI, Wilcoxon p."""
    out = []
    for k, g in df[df.t == t].groupby(list(keys)):
        w = g.pivot_table(index='rep', columns='policy', values=metric)
        if a not in w or b not in w:
            continue
        d = (w[a] - w[b]).dropna().values
        rng = np.random.default_rng(0)
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        try:
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            p = np.nan
        base = w[b].mean()
        out.append(dict(zip(keys, k), t=t, metric=metric, a=a, b=b, n=len(d), mean_a=w[a].mean(), mean_b=base,
                        diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        rel=d.mean() / base if base else np.nan, wins=int((d < 0).sum()) if metric != 'red_flagged' else int((d > 0).sum()),
                        p_wilcoxon=p))
    return pd.DataFrame(out)


if __name__ == '__main__':
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    df = load('main_*_osm.jsonl')
    df.to_csv(os.path.join(ROOT, 'results', 'tidy_main.csv'), index=False)
    # --- summary table: mean metrics by suite x magnitude x policy x time
    summ = df.groupby(['suite', 'mag', 'policy', 't'])[METRICS + ['n_rep']].mean().reset_index()
    summ.to_csv(os.path.join(ROOT, 'results', 'summary_main.csv'), index=False)
    # --- scenario / network statistics
    scen = df[df.policy == 'prior'].groupby(['suite', 'mag'])[['n_red', 'n_yel', 'n_inst', 'bs_off_t0', 'bs_off_2h', 'dev_alive']].agg(['mean', 'median'])
    scen.to_csv(os.path.join(ROOT, 'results', 'scenario_stats.csv'))
    print(scen.round(3).to_string())
    # --- paired tests
    tests = []
    for t in (600, 1800, 3600):
        for m in ('false_green_occ', 'red_flagged', 'real_cost'):
            for b in ('FEAT-FIFO', 'FEAT-PRIOR'):
                tests.append(paired(df, 'FEAT-VoI', b, m, t))
            tests.append(paired(df, 'FEAT-FIFO', 'RAW-FIFO', m, t))
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(os.path.join(ROOT, 'results', 'paired_tests_main.csv'), index=False)
    pd.set_option('display.width', 220)
    print(tests[(tests.metric == 'false_green_occ')][['suite', 'mag', 't', 'a', 'b', 'n', 'mean_a', 'mean_b', 'rel', 'ci_lo', 'ci_hi', 'wins', 'p_wilcoxon']].round(3).to_string())
    print(tests[(tests.metric == 'red_flagged')][['suite', 'mag', 't', 'a', 'b', 'n', 'mean_a', 'mean_b', 'diff', 'ci_lo', 'ci_hi', 'wins', 'p_wilcoxon']].round(3).to_string())
