"""Cloud-analysis probabilistic seismic demand models and fragilities from the
OpenSeesPy campaign:  ln IDR = a + b ln Sa(T1) + e,  e ~ N(0, s^2)  (Cornell et al. 2002).

method='nc' (default, used for results): the regression uses non-collapse runs only, and
collapse (IDR > 10% or non-convergence) gets its own lognormal fragility fitted by maximum
likelihood on the collapse indicator ("modified cloud", Jalayer et al. 2017):
    P(DS >= ds | Sa) = P(C | Sa) + [1 - P(C | Sa)] * P(IDR > th_ds | Sa, NC).
method='cap': collapsed / non-converged runs are assigned the cap IDR = 0.10 and kept
in the regression (the earlier approach, kept for comparison)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize

from .archetypes import ARCHETYPES, drift_thresholds

IDR_CAP = 0.10


def _collapse_mle(lnsa, c, beta_bounds=(0.2, 1.0)):
    if c.sum() == 0:
        return np.inf, np.nan
    def nll(p):
        th, be = p
        z = (lnsa - th) / be
        return -(np.sum(c * norm.logcdf(z)) + np.sum((1 - c) * norm.logsf(z)))
    best = None
    for th0 in np.quantile(lnsa, [0.8, 0.9, 0.97]):
        r = minimize(nll, [th0, 0.4], bounds=[(lnsa.min() - 1, lnsa.max() + 3), beta_bounds], method='L-BFGS-B')
        if best is None or r.fun < best.fun:
            best = r
    return float(np.exp(best.x[0])), float(best.x[1])


def fit(nlth: pd.DataFrame, meta: pd.DataFrame, arch_ids, system='C3', method='nc'):
    rows = []
    for k, a in enumerate(arch_ids):
        d = nlth[nlth.arch == a].merge(meta[['rec', f'Sa_{a}']], on='rec')
        idr = d.max_idr.values.copy()
        bad = d.status.ne('ok').values | ~np.isfinite(idr) | (np.nan_to_num(idr, nan=1) >= IDR_CAP)
        lnsa_all = np.log(d[f'Sa_{a}'].values)
        if method == 'cap':
            idr[bad] = IDR_CAP
            idr = np.clip(idr, 1e-5, IDR_CAP)
            x, y = lnsa_all, np.log(idr)
        else:
            x, y = lnsa_all[~bad], np.log(np.clip(idr[~bad], 1e-5, None))
        A = np.c_[np.ones_like(x), x]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        s = np.sqrt(res @ res / (len(y) - 2))
        th = drift_thresholds(a, system)
        med = np.exp((np.log(th) - coef[0]) / coef[1])
        thc, bec = _collapse_mle(lnsa_all, bad.astype(float)) if method == 'nc' else (np.inf, np.nan)
        rows.append(dict(arch=a, system=system, method=method, n=len(d), n_fit=len(y),
                         n_collapse_or_nc=int(bad.sum()), a=coef[0], b=coef[1], s=s,
                         r2=1 - res.var() / y.var(), th_slight=th[0], th_mod=th[1], th_ext=th[2], th_com=th[3],
                         Sa50_slight=med[0], Sa50_mod=med[1], Sa50_ext=med[2], Sa50_com=med[3], beta=s / coef[1],
                         Sa50_collapse=thc, beta_collapse=bec))
    return pd.DataFrame(rows)


def as_arrays(tab: pd.DataFrame):
    return dict(a=tab.a.values, b=tab.b.values, s=tab.s.values,
                th_mod=tab.th_mod.values, th_ext=tab.th_ext.values,
                th_c=tab.Sa50_collapse.values if 'Sa50_collapse' in tab else np.full(len(tab), np.inf),
                be_c=np.nan_to_num(tab.beta_collapse.values, nan=0.5) if 'beta_collapse' in tab else np.full(len(tab), 0.5))
