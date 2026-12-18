"""Regional Bayesian (Gaussian-process) damage inference from delivered SHM reports,
and the value-of-information (VoI) score used to schedule uplink capacity.

Model (per building i of archetype k, on grid node g(i)):
    z_i = ln IDR_i = a_k + b_k * (mu_ik + u_{g(i),k}) + e_i,   e_i ~ N(0, s_k^2)
    u_{.,k} = ln Sa residual field (between + spatially correlated within-event),
              cross-correlated over archetype periods (separable JB09 x BJ08 model).
An SHM report from building j gives y_j = z_j + v_j, v_j ~ N(0, s_m^2)
(peak drift estimated at the edge from floor accelerations).
All terms are jointly Gaussian, so the posterior is exact given the grid.

Safety tags (ATC-20 style) from Hazus drift states:
    green  = none/slight   (IDR <  th_moderate)
    yellow = moderate      (th_moderate <= IDR < th_extensive)
    red    = extensive/complete (IDR >= th_extensive)

References
- Bodenmann, Reuland & Stojadinovic (2023) RESS 234:109201 -- GP fusion of a prior risk
  model with post-earthquake data.
- Krause, Singh & Guestrin (2008) JMLR 9 -- near-optimal sensor selection in GPs.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from scipy.linalg import cho_factor, cho_solve

from .hazard import jb09_range_km, cross_period_corr


class RegionalGP:
    def __init__(self, grid_xy, periods, tau, phi):
        """grid_xy (M,2) km; periods (K,) archetype periods; tau, phi (K,) at those periods."""
        self.gxy = np.asarray(grid_xy)
        self.M, self.K = len(self.gxy), len(periods)
        b = float(jb09_range_km(np.exp(np.mean(np.log(periods)))))
        D = np.hypot(*(self.gxy[:, None, :] - self.gxy[None, :, :]).transpose(2, 0, 1))
        self.Rs = np.exp(-3.0 * D / b)
        self.Rp = cross_period_corr(periods)
        self.tau, self.phi = np.asarray(tau), np.asarray(phi)
        self.periods_ = np.asarray(periods)
        self._last = None

    def explained_fraction(self, b, s, s_m):
        """C[k, g, m]: share of prior field variance at node m (own period) explained by
        one report from a building of archetype k at node g (single-report pre-posterior),
        using archetype-mean demand-model coefficients. Cached."""
        if getattr(self, '_C', None) is not None:
            return self._C
        K, M = self.K, self.M
        C = np.zeros((K, M, M))
        for kk in range(K):
            bk = np.mean(b) if np.ndim(b) == 0 else float(np.mean(b))
            var_k = self.tau[kk] ** 2 + self.phi[kk] ** 2
            cov = self.tau[kk] ** 2 + self.phi[kk] ** 2 * self.Rs        # same-period approx
            denom = bk ** 2 * var_k + float(np.mean(s)) ** 2 + s_m ** 2
            C[kk] = np.clip(bk ** 2 * cov ** 2 / denom / var_k, 0, 1)
        self._C = C
        return C

    def node_post_cov(self, kr):
        """Posterior covariance of the field at all grid nodes for period index kr,
        given the reports used in the last posterior() call."""
        allg = np.arange(self.M)
        kk = np.full(self.M, kr)
        C0 = self.field_cov(allg, kk, allg, kk)
        if self._last is None:
            return C0
        gq, kq, cf = self._last
        Kfq = self.field_cov(allg, kk, gq, kq)
        return C0 - Kfq @ cho_solve(cf, Kfq.T)

    def field_cov(self, idx_a, k_a, idx_b, k_b):
        """Covariance of u at (node, period) pairs."""
        rp = self.Rp[np.ix_(k_a, k_b)]
        return rp * (np.outer(self.tau[k_a], self.tau[k_b])
                     + np.outer(self.phi[k_a], self.phi[k_b]) * self.Rs[np.ix_(idx_a, idx_b)])

    def posterior(self, bld, obs_ids, y, s_m):
        """Posterior mean/sd of z for all buildings.

        bld: dict of arrays: node, k, a, b, s, mu (prior median ln Sa at building, own period)
        obs_ids: indices of buildings with delivered reports; y: observed ln IDR.
        """
        node, k, a, b, s, mu = (bld[c] for c in ('node', 'k', 'a', 'b', 's', 'mu'))
        m0 = a + b * mu
        # prior variance of z
        var_u = self.tau[k] ** 2 + self.phi[k] ** 2
        v0 = b ** 2 * var_u + s ** 2
        if len(obs_ids) == 0:
            self._last = None
            return m0, np.sqrt(v0)
        o = np.asarray(obs_ids)
        y = np.asarray(y)
        # Exact aggregation: reports of the same archetype on the same grid node observe
        # the same field value u_{g,k} with independent errors (e + v), so their mean
        # residual is a sufficient statistic: ybar = mean((y - m0)/b), var (s^2+s_m^2)/(n b^2)
        pair_o = node[o] * self.K + k[o]
        up_o, inv_o, cnt = np.unique(pair_o, return_inverse=True, return_counts=True)
        res = (y - m0[o]) / b[o]
        ybar = np.bincount(inv_o, weights=res) / cnt
        kq = up_o % self.K
        gq = up_o // self.K
        bq = np.bincount(inv_o, weights=b[o]) / cnt
        sq = np.bincount(inv_o, weights=s[o]) / cnt
        nvar = (sq ** 2 + s_m ** 2) / (cnt * bq ** 2)
        Kqq = self.field_cov(gq, kq, gq, kq) + np.diag(nvar)
        cf = cho_factor(Kqq + 1e-9 * np.eye(len(up_o)), lower=True)
        alpha = cho_solve(cf, ybar)
        self._last = (gq, kq, cf)
        # field posterior at the (node, period) pairs that occur in the inventory
        pair = node * self.K + k
        up, inv = np.unique(pair, return_inverse=True)
        pn, pk = up // self.K, up % self.K
        Kfo = self.field_cov(pn, pk, gq, kq)
        mf = Kfo @ alpha
        vf = (self.tau[pk] ** 2 + self.phi[pk] ** 2) - np.einsum('ij,ij->i', Kfo, cho_solve(cf, Kfo.T).T)
        mean = m0 + b * mf[inv]
        var = b ** 2 * np.clip(vf[inv], 0, None) + s ** 2
        # reporting buildings: combine their own measurement (noise s_m) with the
        # field-based predictive (approximation: the field already includes this report)
        prec = 1.0 / var[o] + 1.0 / s_m ** 2
        mean[o] = (mean[o] / var[o] + y / s_m ** 2) / prec
        var[o] = 1.0 / prec
        return mean, np.sqrt(np.clip(var, 1e-10, None))


def tag_probs(mean, sd, th_mod, th_ext):
    """P(green), P(yellow), P(red) from Gaussian posterior of ln IDR."""
    p_red = 1 - norm.cdf((np.log(th_ext) - mean) / sd)
    p_g = norm.cdf((np.log(th_mod) - mean) / sd)
    p_y = np.clip(1 - p_red - p_g, 0, 1)
    return np.c_[p_g, p_y, p_red]


# asymmetric decision cost: calling an unsafe (red) building green is worst
COST = np.array([[0.0, 1, 4],     # true green  -> predicted g/y/r
                 [1, 0, 2],     # true yellow
                 [10, 4, 0]])   # true red


def set_cost(red_as_green=10.0):
    """Set the penalty for tagging a red building green (in place, so every user of
    COST sees it)."""
    COST[2, 0] = red_as_green


def bayes_tags(P):
    """Minimum expected-cost tag given class probabilities P (N,3)."""
    return np.argmin(P @ COST, axis=1)


def expected_cost(P):
    return np.min(P @ COST, axis=1)


def voi_scores(gp, bld, mean, sd, cand, s_m, occ, th_mod, th_ext):
    """Approximate value of information of receiving one report from each candidate.

    VoI_j = occupancy-weighted expected decision-cost reduction at building j itself
            (its tag is revealed up to sensor noise) + regional term: expected-cost
            reduction at nearby uninstrumented buildings through the spatial field.
    Both terms use a one-step pre-posterior Gaussian variance reduction (closed form),
    with expected cost evaluated by Gauss-Hermite quadrature over the predictive value.
    """
    node, k, b, s = bld['node'], bld['k'], bld['b'], bld['s']
    cand = np.asarray(cand)
    if len(cand) == 0:
        return np.zeros(0)
    P_now = tag_probs(mean, sd, th_mod, th_ext)
    ec_now = expected_cost(P_now)
    # --- local term: variance of z_j shrinks to posterior with noise s_m
    v_j = sd[cand] ** 2
    v_post = v_j * s_m ** 2 / (v_j + s_m ** 2)
    ec_after = _preposterior_cost(mean[cand], v_j, v_post, th_mod[cand], th_ext[cand])
    local = occ[cand] * np.clip(ec_now[cand] - ec_after, 0, None)
    # --- regional term (posterior-aware): one report from node g_j reduces the current
    # field variance at node m by Cpost[m,g]^2 / (Cpost[g,g] + noise); the expected cost
    # at node m is reduced in proportion to the share of its variance explained.
    node_cost = np.bincount(node, weights=occ * ec_now, minlength=gp.M)
    kr = int(np.argsort(gp.periods_)[len(gp.periods_) // 2])
    Cp = gp.node_post_cov(kr)
    dg = np.clip(np.diag(Cp), 1e-8, None)
    bj, sj = b[cand], s[cand]
    gj = node[cand]
    noise = (sj ** 2 + s_m ** 2) / bj ** 2
    frac = (Cp[:, gj] ** 2) / (dg[:, None] * (dg[gj][None, :] + noise[None, :]))   # (M, n_cand)
    reg = node_cost @ np.clip(frac, 0, 1)
    return local + reg


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(15)
_GH_W = _GH_W / _GH_W.sum()


def _preposterior_cost(m, v_prior, v_post, th_mod, th_ext):
    """E_y[ min-expected-cost after observing ] for Gaussian prior N(m, v_prior)
    and posterior variance v_post (posterior mean ~ N(m, v_prior - v_post))."""
    sd_mean = np.sqrt(np.clip(v_prior - v_post, 0, None))
    out = np.zeros(len(m))
    for x, w in zip(_GH_X, _GH_W):
        mm = m + sd_mean * x
        P = tag_probs(mm, np.sqrt(v_post), th_mod, th_ext)
        out += w * expected_cost(P)
    return out
