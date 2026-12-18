"""Scenario seismic hazard for Amman: Dead Sea Transform ruptures, BSSA14 GMPE,
spatially and cross-period correlated ground-motion fields.

References
- Boore, Stewart, Seyhan & Atkinson (2014), Earthquake Spectra 30(3) -- GMPE (via pygmm).
- Wells & Coppersmith (1994), BSSA 84(4) -- rupture length scaling (strike-slip).
- Jayaram & Baker (2009), EESD 38(15) -- spatial correlation of within-event residuals.
- Baker & Jayaram (2008), Earthquake Spectra 24(1) -- correlation across periods.
"""
from __future__ import annotations
import numpy as np
import pygmm

KM_PER_DEG_LAT = 110.574


def km_per_deg_lon(lat):
    return 111.320 * np.cos(np.radians(lat))


# ---- Fault model -----------------------------------------------------------
# Jordan Valley segment of the Dead Sea Transform, simplified as a vertical,
# left-lateral strike-slip trace running roughly N-S along the east side of
# the Jordan Valley. Coordinates (lon, lat) of the simplified trace.
DST_TRACE = np.array([[35.555, 31.50],
                      [35.560, 31.80],
                      [35.570, 32.10],
                      [35.585, 32.40],
                      [35.600, 32.70]])

REF_LAT = 31.95  # projection reference (Amman)
REF_LON = 35.93


def to_xy(lon, lat):
    """Equirectangular projection to km around Amman."""
    x = (np.asarray(lon) - REF_LON) * km_per_deg_lon(REF_LAT)
    y = (np.asarray(lat) - REF_LAT) * KM_PER_DEG_LAT
    return x, y


def rupture_length_km(mag):
    """Wells & Coppersmith (1994) surface rupture length, strike-slip."""
    return 10 ** (-3.55 + 0.74 * mag)


def _densify_trace(trace_xy, step=0.25):
    pts = [trace_xy[0]]
    for a, b in zip(trace_xy[:-1], trace_xy[1:]):
        n = max(int(np.hypot(*(b - a)) / step), 1)
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
    pts = np.array(pts)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return pts, s


def rupture_segment(mag, center_lat=REF_LAT):
    """Rupture of W&C length centred on the trace point nearest to center_lat."""
    tx, ty = to_xy(DST_TRACE[:, 0], DST_TRACE[:, 1])
    pts, s = _densify_trace(np.c_[tx, ty])
    yc = (center_lat - REF_LAT) * KM_PER_DEG_LAT
    i0 = np.argmin(np.abs(pts[:, 1] - yc))
    L = rupture_length_km(mag)
    s0, s1 = s[i0] - L / 2, s[i0] + L / 2
    keep = (s >= s0) & (s <= s1)
    return pts[keep]


def rjb_km(x, y, rup_pts):
    """Joyner-Boore distance to a vertical rupture (distance to trace)."""
    d = np.full(np.shape(x), np.inf)
    for a, b in zip(rup_pts[:-1], rup_pts[1:]):
        ab = b - a
        t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / (ab @ ab), 0, 1)
        px, py = a[0] + t * ab[0], a[1] + t * ab[1]
        d = np.minimum(d, np.hypot(x - px, y - py))
    return d


# ---- GMPE ------------------------------------------------------------------
def gmpe_lnsa(mag, rjb, periods, vs30=560.0):
    """Median ln Sa (g), tau and phi at given periods for each distance.

    Returns arrays (n_sites, n_periods) for mu, and (n_periods,) tau, phi
    (BSSA14 tau/phi depend on M only in this formulation; phi weakly on R, Vs30,
    evaluated per site and averaged for the field simulation).
    """
    rjb = np.atleast_1d(rjb)
    # evaluate on a distance grid and interpolate (fast for many sites)
    rg = np.unique(np.r_[0.0, np.geomspace(0.5, max(rjb.max(), 1.0) * 1.05, 120)])
    mu_g = np.empty((len(rg), len(periods)))
    tau_g = np.empty_like(mu_g)
    phi_g = np.empty_like(mu_g)
    for k, r in enumerate(rg):
        sc = pygmm.Scenario(mag=mag, dist_jb=r, dist_rup=np.hypot(r, 0.0),
                            dist_x=r, v_s30=vs30, mechanism='SS',
                            depth_tor=0.0, dip=90.0)
        m = pygmm.BooreStewartSeyhanAtkinson2014(sc)
        idx = m.INDICES_PSA
        mu_g[k] = np.interp(np.log(periods), np.log(m.periods), np.log(m.spec_accels))
        tau_g[k] = np.interp(np.log(periods), np.log(m.periods), m._tau[idx])
        phi_g[k] = np.interp(np.log(periods), np.log(m.periods), m._phi[idx])
    mu = np.column_stack([np.interp(rjb, rg, mu_g[:, j]) for j in range(len(periods))])
    tau = tau_g.mean(axis=0)
    phi = np.column_stack([np.interp(rjb, rg, phi_g[:, j]) for j in range(len(periods))]).mean(axis=0)
    return mu, tau, phi


# ---- Correlation models ----------------------------------------------------
def jb09_range_km(T):
    """Jayaram & Baker (2009) correlation range b (km), case 1 (no Vs30 clustering)."""
    T = np.asarray(T, float)
    return np.where(T < 1.0, 8.5 + 17.2 * T, 22.0 + 3.7 * T)


def bj08_rho(T1, T2):
    """Baker & Jayaram (2008) correlation of epsilons between two periods."""
    Tmin, Tmax = min(T1, T2), max(T1, T2)
    C1 = 1 - np.cos(np.pi / 2 - 0.366 * np.log(Tmax / max(Tmin, 0.109)))
    C2 = (1 - 0.105 * (1 - 1 / (1 + np.exp(100 * Tmax - 5))) * (Tmax - Tmin) / (Tmax - 0.0099)) if Tmax < 0.2 else 0.0
    C3 = C2 if Tmax < 0.109 else C1
    C4 = C1 + 0.5 * (np.sqrt(C3) - C3) * (1 + np.cos(np.pi * Tmin / 0.109))
    if Tmax < 0.109:
        return C2
    if Tmin > 0.109:
        return C1
    if Tmax < 0.2:
        return min(C2, C4)
    return C4


def cross_period_corr(periods):
    n = len(periods)
    R = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            R[i, j] = R[j, i] = bj08_rho(periods[i], periods[j])
    return R


class FieldSampler:
    """Samples correlated ln Sa fields at sites for several periods.

    Within-event residuals: separable model, spatial exponential correlation
    with JB09 range at the geometric-mean period, times BJ08 cross-period
    correlation (a common simplification for regional simulation).
    Between-event residuals: perfectly spatially correlated, BJ08 across periods.
    """

    def __init__(self, x, y, periods, tau, phi, jitter=1e-6):
        self.periods = np.asarray(periods, float)
        self.tau, self.phi = np.asarray(tau), np.asarray(phi)
        self.n = len(x)
        b = float(jb09_range_km(np.exp(np.mean(np.log(self.periods)))))
        D = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        Rs = np.exp(-3.0 * D / b)
        self.Ls = np.linalg.cholesky(Rs + jitter * np.eye(self.n))
        self.Rp = cross_period_corr(self.periods)
        self.Lp = np.linalg.cholesky(self.Rp + 1e-9 * np.eye(len(self.periods)))
        self.range_km = b

    def sample(self, rng, n_real=1):
        """Return eta (n_real, n_per) and eps (n_real, n_sites, n_per) in ln units."""
        npr = len(self.periods)
        z_be = rng.standard_normal((n_real, npr)) @ self.Lp.T
        eta = z_be * self.tau
        z = rng.standard_normal((n_real, self.n, npr))
        z = np.einsum('ij,rjk->rik', self.Ls, z)       # spatial
        z = z @ self.Lp.T                               # cross-period
        eps = z * self.phi
        return eta, eps
