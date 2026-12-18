"""Stochastic ground-motion simulation (Boore 2003 point-source method) and
response-spectrum utilities.

References
- Boore (2003), Pure Appl. Geophys. 160 -- stochastic method (SMSIM).
- Boore & Joyner (1997), BSSA 87(2) -- generic rock site amplification.
- Atkinson & Silva (2000), BSSA 90(2) -- source/path parameters for active crust.
"""
from __future__ import annotations
import numpy as np

BETA = 3.5    # km/s shear-wave velocity at source
RHO = 2.8     # g/cm^3


def _corner_freq(M0_dyncm, stress_bar):
    return 4.906e6 * BETA * (stress_bar / M0_dyncm) ** (1 / 3)


def _site_amp(f):
    # Boore & Joyner (1997) generic rock amplification (Vs30 ~ 620 m/s), tabulated
    fa = np.array([0.01, 0.09, 0.16, 0.51, 0.84, 1.25, 2.26, 3.17, 6.05, 16.6, 61.2, 100])
    aa = np.array([1.00, 1.10, 1.18, 1.42, 1.58, 1.74, 2.06, 2.25, 2.58, 3.13, 4.00, 4.40])
    return np.interp(np.log(np.clip(f, fa[0], fa[-1])), np.log(fa), aa)


def fourier_amp(f, M, R, stress=70.0, kappa=0.04):
    M0 = 10 ** (1.5 * M + 16.05)
    fc = _corner_freq(M0, stress)
    C = 0.55 * 2.0 * 0.707 / (4 * np.pi * RHO * BETA ** 3) * 1e-20
    src = C * M0 * (2 * np.pi * f) ** 2 / (1 + (f / fc) ** 2)
    G = np.where(R <= 40.0, 1.0 / R, (1 / 40.0) * (40.0 / R) ** 0.5)
    Q = 180.0 * f ** 0.45
    path = G * np.exp(-np.pi * f * R / (Q * BETA))
    site = _site_amp(f) * np.exp(-np.pi * kappa * f)
    return src * path * site * 1e-2  # cm/s -> m/s scaling to acceleration in m/s


def simulate(M, Rhyp, dt=0.01, rng=None, stress=70.0, kappa=0.04):
    """One acceleration time history (in g) by Boore (2003) windowed noise."""
    rng = np.random.default_rng() if rng is None else rng
    M0 = 10 ** (1.5 * M + 16.05)
    fc = _corner_freq(M0, stress)
    Td = 1.0 / fc + 0.05 * Rhyp                     # source + path duration
    Ttot = Td * 2.5 + 10.0
    n = int(2 ** np.ceil(np.log2(Ttot / dt)))
    t = np.arange(n) * dt
    # Saragoni-Hart window
    eps, eta, tn = 0.2, 0.05, 2.0
    b = -eps * np.log(eta) / (1 + eps * (np.log(eps) - 1))
    c = b / (eps * tn * Td)
    a = (np.e / (eps * tn * Td)) ** b
    w = a * t ** b * np.exp(-c * t)
    w[t > tn * Td] = w[t > tn * Td] * np.exp(-((t[t > tn * Td] - tn * Td) / (0.5 * Td)))
    noise = rng.standard_normal(n) * w
    # normalise so the (continuous) Fourier spectrum has unit mean-square amplitude
    noise /= np.sqrt(np.sum(noise ** 2) * dt)
    noise /= np.sqrt(dt)
    X = np.fft.rfft(noise) * dt
    f = np.fft.rfftfreq(n, dt)
    f[0] = f[1]
    A = fourier_amp(f, M, Rhyp, stress, kappa)    # m/s
    acc = np.fft.irfft(X * A, n) / dt / 9.81       # g
    # trim to significant duration window
    keep = int(min(n, (tn * Td * 2.2 + 5.0) / dt))
    return acc[:keep]


def response_spectrum(acc_g, dt, periods, zeta=0.05):
    """Pseudo-spectral acceleration (g), exact piecewise-linear (Nigam-Jennings)
    recurrence evaluated with IIR filters (scipy.signal.lfilter)."""
    from scipy.signal import lfilter, ss2tf
    periods = np.atleast_1d(periods)
    p = -np.asarray(acc_g, float) * 9.81
    out = np.empty(len(periods))
    for k, T in enumerate(periods):
        wn = 2 * np.pi / T
        sq = np.sqrt(1 - zeta ** 2)
        wd = wn * sq
        E = np.exp(-zeta * wn * dt)
        S, C = np.sin(wd * dt), np.cos(wd * dt)
        A = np.array([[E * (zeta / sq * S + C), E * S / wd],
                      [-wn / sq * E * S, E * (C - zeta / sq * S)]])
        t1 = (2 * zeta ** 2 - 1) / (wn ** 2 * dt)
        t2 = 2 * zeta / (wn ** 3 * dt)
        b11 = E * ((t1 + zeta / wn) * S / wd + (t2 + 1 / wn ** 2) * C) - t2
        b12 = -E * (t1 * S / wd + t2 * C) - 1 / wn ** 2 + t2
        b21 = E * ((t1 + zeta / wn) * (C - zeta / sq * S) - (t2 + 1 / wn ** 2) * (wd * S + zeta * wn * C)) + 1 / (wn ** 2 * dt)
        b22 = -E * (t1 * (C - zeta / sq * S) - t2 * (wd * S + zeta * wn * C)) - 1 / (wn ** 2 * dt)
        # x_{k+1} = A x_k + B1 p_k + B2 p_{k+1};  u_k = [1 0] x_k
        Cm = np.array([[1.0, 0.0]]); Dm = np.array([[0.0]])
        n1, d1 = ss2tf(A, np.array([[b11], [b21]]), Cm, Dm)
        n2, d2 = ss2tf(A, np.array([[b12], [b22]]), Cm, Dm)
        u = lfilter(n1[0], d1, p) + lfilter(n2[0], d2, np.r_[p[1:], 0.0])
        out[k] = np.max(np.abs(u)) * wn ** 2 / 9.81
    return out
