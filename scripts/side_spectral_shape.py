"""Reviewer check: effect of the stochastic records' short-period spectral shape on the
demand models. For each archetype, regress the residual of the non-collapse cloud model
on the record's spectral shape SS = ln[Sa(0.2 s)/Sa(T1)], and compare the records' mean
SS with BSSA14's for the M 7.0 scenario at 22-43 km. Bias in median ln IDR = slope x dSS."""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from scipy import stats
from dtwin.gm import response_spectrum
from dtwin.hazard import gmpe_lnsa
from dtwin import city, fragility

rec = np.load(os.path.join(ROOT, 'data', 'records.npz'))
meta = pd.read_csv(os.path.join(ROOT, 'data', 'records_meta.csv'))
nl = pd.read_csv(os.path.join(ROOT, 'data', 'nlth_results.csv'))
T1 = json.load(open(os.path.join(ROOT, 'data', 'archetype_T1.json')))
tab = fragility.fit(nl, meta, city.ARCH_IDS, 'C3', 'nc').set_index('arch')
sa02 = np.array([response_spectrum(rec[f'arr_{i}'], 0.01, np.array([0.2]))[0] for i in range(len(meta))])
rows = []
for a in city.ARCH_IDS:
    d = nl[nl.arch == a].merge(meta, on='rec')
    ok = d.status.eq('ok').values & (d.max_idr.values < 0.10)
    lnsa = np.log(d[f'Sa_{a}'].values)
    ss = np.log(sa02[d.rec.values] / d[f'Sa_{a}'].values)
    res = np.log(d.max_idr.values) - (tab.loc[a, 'a'] + tab.loc[a, 'b'] * lnsa)
    lr = stats.linregress(ss[ok], res[ok])
    # BSSA14 shape for M7.0, Rjb 22-43 km, Vs30 560
    sh_gm = []
    for r in (22.0, 30.0, 43.0):
        mu, _, _ = gmpe_lnsa(7.0, np.array([r]), np.array([0.2, T1[a]]), 560.0)
        sh_gm.append(mu[0, 0] - mu[0, 1])
    sel = (meta.M.values[d.rec.values] > 6.5) & (meta.Rjb.values[d.rec.values] > 15) & (meta.Rjb.values[d.rec.values] < 50)
    dss = ss[ok & sel].mean() - np.mean(sh_gm)
    rows.append(dict(arch=a, T1=T1[a], slope=lr.slope, slope_p=lr.pvalue, r2=lr.rvalue ** 2,
                     ss_records_M65_R15_50=ss[ok & sel].mean(), n_sel=int((ok & sel).sum()),
                     ss_bssa14=np.mean(sh_gm), dSS=dss, bias_lnIDR=lr.slope * dss,
                     bias_frag_median_pct=100 * (np.exp(-lr.slope * dss / tab.loc[a, 'b']) - 1)))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, 'results', 'side', 'spectral_shape_check.csv'), index=False)
print(out.round(3).to_string())
