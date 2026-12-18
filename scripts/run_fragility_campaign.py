"""Cloud-analysis campaign: stochastic records x RC archetypes (OpenSeesPy NLTHA).
Writes data/records.npz and data/nlth_results.csv (one row per record x archetype)."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from multiprocessing import Pool
from dtwin.gm import simulate, response_spectrum
from dtwin.archetypes import ARCHETYPES, build, periods, run_record

N_REC, SEED, DT = 150, 20261218, 0.01
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def make_records():
    rng = np.random.default_rng(SEED)
    recs, meta = [], []
    for k in range(N_REC):
        M = rng.uniform(5.5, 7.5)
        R = np.exp(rng.uniform(np.log(5), np.log(70)))
        stress = 70 * np.exp(0.5 * rng.standard_normal())
        kappa = rng.uniform(0.025, 0.05)
        sf = np.exp(rng.uniform(0, np.log(3.0)))        # modest scaling to populate high-damage tail
        a = simulate(M, np.hypot(R, 10.0), dt=DT, rng=rng, stress=stress, kappa=kappa) * sf
        recs.append(a.astype(np.float32))
        meta.append(dict(rec=k, M=M, Rjb=R, stress=stress, kappa=kappa, scale=sf, pga=float(np.abs(a).max())))
    return recs, pd.DataFrame(meta)


def work(args):
    arch, k, acc = args
    t = time.time()
    try:
        r = run_record(arch, acc, DT)
    except Exception as ex:
        r = dict(T1=np.nan, T1_post=np.nan, idr=np.array([np.nan]), max_idr=np.nan, resid_idr=np.nan, status='error:' + str(ex)[:60])
    return dict(arch=arch, rec=k, T1=r['T1'], T1_post=r['T1_post'], max_idr=r['max_idr'],
                resid_idr=r['resid_idr'], status=r['status'], idr_profile=json.dumps([float(x) for x in r['idr']]),
                secs=time.time() - t)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    recs, meta = make_records()
    np.savez_compressed(os.path.join(OUT, 'records.npz'), *recs)
    # elastic periods of archetypes and Sa(T1) of each record
    T1 = {}
    for a in ARCHETYPES:
        build(a); T1[a] = float(periods(1)[0])
    for a, T in T1.items():
        meta[f'Sa_{a}'] = [float(response_spectrum(r, DT, [T])[0]) for r in recs]
    meta.to_csv(os.path.join(OUT, 'records_meta.csv'), index=False)
    json.dump(T1, open(os.path.join(OUT, 'archetype_T1.json'), 'w'), indent=1)
    jobs = [(a, k, recs[k]) for k in range(N_REC) for a in ARCHETYPES]
    rows, t0 = [], time.time()
    with Pool(2) as pool:
        for i, row in enumerate(pool.imap_unordered(work, jobs, chunksize=2)):
            rows.append(row)
            if (i + 1) % 20 == 0:
                pd.DataFrame(rows).to_csv(os.path.join(OUT, 'nlth_results.csv'), index=False)
                print(f'{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'nlth_results.csv'), index=False)
    print('finished', time.time() - t0, flush=True)
