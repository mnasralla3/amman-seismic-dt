"""Monte Carlo experiments: scenarios x network conditions x policies.

Usage: python scripts/run_experiments.py --city osm|synthetic --suite main|sens --reps N
Writes results/<suite>_<city>.jsonl (one line per realisation and configuration)."""
import sys, os, json, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from dtwin import city, fragility
from dtwin.experiment import Setup, realise, TIMES_S
from dtwin.inference import set_cost

POLICIES = ['RAW-FIFO', 'FEAT-FIFO', 'FEAT-SPATIAL', 'FEAT-PRIOR', 'FEAT-VoI']

BASE = dict(mag=7.0, vs30=560.0, p_inst_mid=0.15, p_inst_low=0.02, grants=1.0, blackout=False,
            p_backup=0.5, share=0.1, p_code_mid=0.45, s_m=0.15, p_backhaul=0.0, cost_rg=10.0)
NORMAL = dict(BASE)                                            # local substation fragility, 50% backup
STRESS = dict(BASE, grants=0.5, blackout=True, p_backup=0.2)   # regional blackout, 20% backup


def suites(name):
    if name == 'main_normal':
        return [dict(NORMAL, mag=m) for m in (6.0, 6.5, 7.0)]
    if name == 'main_stress':
        return [dict(STRESS, mag=m) for m in (6.0, 6.5, 7.0)]
    if name == 'sens':
        out = [dict(STRESS, grants=g) for g in (0.2, 2.0, 5.0)]
        out += [dict(STRESS, p_inst_mid=0.5, p_inst_low=0.10)]
        out += [dict(STRESS, vs30=v) for v in (360.0, 760.0)]
        out += [dict(STRESS, p_code_mid=q) for q in (0.25, 0.65)]
        out += [dict(STRESS, s_m=0.30)]
        out += [dict(STRESS, p_backhaul=0.30)]
        out += [dict(STRESS, cost_rg=c) for c in (5.0, 20.0)]
        return out
    raise ValueError(name)


_CITY = {}


def load_city(kind, seed=7, p_code_mid=0.45):
    key = (kind, seed, p_code_mid)
    if key in _CITY:
        return _CITY[key]
    rng = np.random.default_rng(seed)
    if kind == 'osm':
        f = os.path.join(ROOT, 'data', 'amman_buildings.csv')
        if not os.path.exists(f):
            city.from_osm_csv(os.path.join(ROOT, 'data', 'amman_buildings_raw.csv'), rng).to_csv(f, index=False)
        raw = pd.read_csv(f, low_memory=False)
    else:
        raw = city.synthetic(20000, rng)
    _CITY[key] = city.finalize(raw, rng, p_code_mid=p_code_mid)
    return _CITY[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--city', default='synthetic')
    ap.add_argument('--suite', default='main')
    ap.add_argument('--reps', type=int, default=30)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--cfgs', default='')          # e.g. "0,1,2" to run a subset
    ap.add_argument('--tag', default='')
    ap.add_argument('--resume', action='store_true')   # skip (cfg, rep) already in the output file
    args = ap.parse_args()
    nl = pd.read_csv(os.path.join(ROOT, 'data', 'nlth_results.csv'))
    meta = pd.read_csv(os.path.join(ROOT, 'data', 'records_meta.csv'))
    T1 = json.load(open(os.path.join(ROOT, 'data', 'archetype_T1.json')))
    tab = fragility.fit(nl, meta, city.ARCH_IDS, system='C3', method='nc')
    tab.to_csv(os.path.join(ROOT, 'results', 'fragility_table.csv'), index=False)
    frag = fragility.as_arrays(tab)
    out_f = os.path.join(ROOT, 'results', f'{args.suite}{args.tag}_{args.city}.jsonl')
    sel = [int(c) for c in args.cfgs.split(',')] if args.cfgs else None
    done = set()
    if args.resume and os.path.exists(out_f):
        for line in open(out_f):
            r = json.loads(line)
            done.add((r.get('cfg_index'), r['rep']))
    for ci, cfg in enumerate(suites(args.suite)):
        if sel is not None and ci not in sel:
            continue
        df, gxy = load_city(args.city, p_code_mid=cfg['p_code_mid'])
        print(f'cfg {ci} {cfg} buildings={len(df)} nodes={len(gxy)} -> {out_f}', flush=True)
        set_cost(cfg['cost_rg'])
        rng = np.random.default_rng(args.seed + 1000 * ci)
        t0 = time.time()
        S = Setup(df, gxy, frag, [T1[a] for a in city.ARCH_IDS], mag=cfg['mag'], vs30=cfg['vs30'],
                  p_inst_mid=cfg['p_inst_mid'], p_inst_low=cfg['p_inst_low'], rng=rng)
        for r in range(args.reps):
            if (ci, r) in done:
                continue
            if args.resume:
                # resumed realisations: independent stream per (cfg, rep); same Setup
                rng = np.random.default_rng([args.seed, ci, r])
            o = realise(S, rng, POLICIES, share=cfg['share'], p_backup=cfg['p_backup'],
                        grants_per_min=cfg['grants'], blackout=cfg['blackout'], s_m=cfg['s_m'],
                        p_backhaul=cfg['p_backhaul'])
            inst_tag = o['inst_tag']
            rec = dict(cfg={k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in cfg.items()},
                       rep=r, n_bld=len(df), n_inst=int(len(S.inst)), n_bs=int(len(S.bs_host)),
                       n_red=o['n_red'], n_yel=o['n_yel'], bs_off_t0=o['bs_off_t0'], bs_off_2h=o['bs_off_2h'],
                       dev_alive=o['dev_alive'], prior=o['prior'], oracle=o['oracle'],
                       n_collapse=o['n_collapse'], voi_ms=o['voi_ms'], voi_ms_max=o['voi_ms_max'], cfg_index=ci)
            for p in POLICIES:
                rec[p] = {str(t): v for t, v in o[p].items()}
                d = o[p + '_deliv']
                # blind-spot statistics: delivery failure by true tag of instrumented buildings
                lost = ~np.isfinite(d)
                rec[p]['lost_by_tag'] = [float(lost[inst_tag == g].mean()) if (inst_tag == g).any() else None for g in (0, 1, 2)]
                rec[p]['t_by_tag'] = [float(np.median(d[(inst_tag == g) & ~lost])) if ((inst_tag == g) & ~lost).any() else None for g in (0, 1, 2)]
            with open(out_f, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
            print(f'cfg {ci} rep {r} done ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
