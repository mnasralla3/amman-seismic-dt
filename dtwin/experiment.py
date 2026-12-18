"""One Monte Carlo realisation of the coupled seismic-communication digital twin."""
from __future__ import annotations
import time
import numpy as np
import pygmm
from scipy.stats import norm

from .hazard import rupture_segment, rjb_km, gmpe_lnsa, FieldSampler
from .inference import RegionalGP, tag_probs, bayes_tags, expected_cost, voi_scores
from .netsim import Network, hex_sites, simulate_delivery

TIMES_S = np.array([300, 600, 1800, 3600, 7200])


def pga_median(mag, rjb, vs30):
    out = np.empty(len(rjb))
    for i, r in enumerate(rjb):
        sc = pygmm.Scenario(mag=mag, dist_jb=r, dist_rup=r, dist_x=r, v_s30=vs30, mechanism='SS',
                            depth_tor=0.0, dip=90.0)
        m = pygmm.BooreStewartSeyhanAtkinson2014(sc)
        out[i] = (m.ln_pga, m._tau[m.INDEX_PGA], m._phi[m.INDEX_PGA])[0]
    return out


class Setup:
    """Things fixed across realisations of a scenario: city, network geometry,
    GMPE medians, field sampler, GP prior."""

    def __init__(self, df, gxy, frag, T1, mag, vs30=560.0, isd_km=1.2, sub_km=3.0,
                 p_inst_mid=0.15, p_inst_low=0.02, rng=None):
        rng = np.random.default_rng(0) if rng is None else rng
        self.df, self.gxy, self.mag = df, gxy, mag
        K = len(T1)
        self.periods = np.array(T1)
        rup = rupture_segment(mag)
        rj_b = rjb_km(df.x.values, df.y.values, rup)
        mu_all, tau, phi = gmpe_lnsa(mag, rj_b, self.periods, vs30)
        k = df.k.values
        self.bld = dict(node=df.node.values, k=k, a=frag['a'][k], b=frag['b'][k], s=frag['s'][k],
                        mu=mu_all[np.arange(len(df)), k])
        self.th_c = frag.get('th_c', np.full(K, np.inf))[k]
        self.be_c = frag.get('be_c', np.full(K, 0.5))[k]
        self.th_mod = frag['th_mod'][k]
        self.th_ext = frag['th_ext'][k]
        self.occ = df.occ.values
        # field sampler on grid nodes: archetype periods + PGA proxy (0.01 s)
        per5 = np.r_[self.periods, 0.01]
        rj_g = rjb_km(gxy[:, 0], gxy[:, 1], rup)
        _, tau5, phi5 = gmpe_lnsa(mag, rj_g, per5, vs30)
        self.sampler = FieldSampler(gxy[:, 0], gxy[:, 1], per5, tau5, phi5)
        self.gp = RegionalGP(gxy, self.periods, tau, phi)
        # instrumentation
        lv = df.levels.values
        p = np.where(lv >= 4, p_inst_mid, p_inst_low)
        self.inst = np.where(rng.random(len(df)) < p)[0]
        # network geometry
        xmin, xmax, ymin, ymax = gxy[:, 0].min(), gxy[:, 0].max(), gxy[:, 1].min(), gxy[:, 1].max()
        bs = hex_sites(xmin, xmax, ymin, ymax, isd_km)
        tall = np.where(lv >= 4)[0]
        host = tall[np.argmin(np.hypot(*(df[['x', 'y']].values[tall][:, None, :] - bs[None]).transpose(2, 0, 1)), axis=0)]
        self.bs_host = host
        bs = df[['x', 'y']].values[host]             # BS sits on the host roof
        subs = hex_sites(xmin, xmax, ymin, ymax, sub_km)
        self.net = Network(bs, subs, df[['x', 'y']].values[self.inst], rng, bs_host=host)
        self.sub_xy = subs
        self.sub_node = np.argmin(np.hypot(*(subs[:, None, :] - gxy[None]).transpose(2, 0, 1)), axis=1)
        self.mu_pga_sub = pga_median(mag, rjb_km(subs[:, 0], subs[:, 1], rup), vs30)


def realise(S: Setup, rng, policies, share=0.1, feat_bits=2.0e3, raw_bits=1.0e6,
            ready_feat=60.0, p_sensor_red=0.7, p_backup=0.5, s_m=0.15, replan_s=60.0,
            grants_per_min=np.inf, blackout=False, p_backhaul=0.0):
    """Run one ground-motion realisation for all policies; return metrics dict."""
    b = S.bld
    eta, eps = S.sampler.sample(rng, 1)
    eta, eps = eta[0], eps[0]                         # (K+1,), (M, K+1)
    k = b['k']
    u_true = eta[k] + eps[b['node'], k]
    z = b['a'] + b['b'] * (b['mu'] + u_true) + rng.normal(0, b['s'])
    # collapse (modified cloud): P(C | Sa) from the collapse fragility; collapsed -> IDR cap
    lnsa = b['mu'] + u_true
    with np.errstate(divide='ignore', invalid='ignore'):
        pc = np.where(np.isfinite(S.th_c), norm.cdf((lnsa - np.log(S.th_c)) / S.be_c), 0.0)
    collapsed = rng.random(len(z)) < pc
    z = np.where(collapsed, np.log(0.10), z)
    true_tag = np.where(z >= np.log(S.th_ext), 2, np.where(z >= np.log(S.th_mod), 1, 0))
    # substation PGA (period index K = PGA proxy)
    K = len(S.periods)
    sub_pga = np.exp(S.mu_pga_sub + eta[K] + eps[S.sub_node, K])
    host_red = true_tag[S.bs_host] == 2
    off, power_lost = S.net.realise(rng, host_red, sub_pga, p_backup, blackout, p_backhaul)
    inst = S.inst
    dev_alive = ~((true_tag[inst] == 2) & (rng.random(len(inst)) > p_sensor_red))
    y_meas = z[inst] + rng.normal(0, s_m, len(inst))

    out = dict(true_tag=true_tag, n_red=int((true_tag == 2).sum()), n_yel=int((true_tag == 1).sum()),
               bs_off_t0=float(np.mean(off <= 0)), bs_off_2h=float(np.mean(off <= 7200)),
               dev_alive=float(dev_alive.mean()), n_collapse=int(collapsed.sum()))
    # prior (no data) and oracle (all alive reports at t=0)
    m0, s0 = S.gp.posterior(b, [], [], s_m)
    P0 = tag_probs(m0, s0, S.th_mod, S.th_ext)
    out['prior'] = _score(P0, true_tag, S.occ)
    o_all = np.where(dev_alive)[0]
    mo, so = S.gp.posterior(b, inst[o_all], y_meas[o_all], s_m)
    out['oracle'] = _score(tag_probs(mo, so, S.th_mod, S.th_ext), true_tag, S.occ)

    prior_pred = P0[inst, 2]
    inst_node = b['node'][inst]
    voi_ms = []
    for name in policies:
        raw = name.startswith('RAW')
        size = np.full(len(inst), raw_bits if raw else feat_bits)
        ready = np.full(len(inst), 0.0 if raw else ready_feat)
        cache = {'t': -1e9, 'score': None}

        def make_policy(name):
            perm = rng.permutation(len(inst))
            rank_rand = np.empty(len(inst)); rank_rand[perm] = np.arange(len(inst))

            def pol(t, pending, delivered):
                if name in ('RAW-FIFO', 'FEAT-FIFO'):
                    return np.argsort(rank_rand[pending])
                if name == 'FEAT-PRIOR':
                    return np.argsort(-prior_pred[pending])
                if name == 'FEAT-SPATIAL':
                    # spatially balanced: report from the grid cell with fewest reports so far
                    cnt = np.bincount(inst_node[delivered <= t], minlength=S.gp.M)
                    key = cnt[inst_node[pending]] + rank_rand[pending] / (len(inst) + 1.0)
                    return np.argsort(key)
                # FEAT-VoI: refresh posterior & scores every replan_s with reports delivered so far
                if t - cache['t'] >= replan_s:
                    t_wall = time.perf_counter()
                    got = np.where(delivered <= t)[0]
                    m, s = S.gp.posterior(b, inst[got], y_meas[got], s_m)
                    sc = voi_scores(S.gp, b, m, s, inst, s_m, S.occ, S.th_mod, S.th_ext)
                    voi_ms.append(1e3 * (time.perf_counter() - t_wall))
                    cache['t'], cache['score'] = t, sc
                return np.argsort(-cache['score'][pending])
            return pol

        deliv = simulate_delivery(S.net, off, dev_alive, ready, size, make_policy(name), share,
                                  replan_s=replan_s, rng=rng, grants_per_min=grants_per_min)
        res = {}
        for t in TIMES_S:
            got = np.where(deliv <= t)[0]
            m, s = S.gp.posterior(b, inst[got], y_meas[got], s_m)
            res[int(t)] = _score(tag_probs(m, s, S.th_mod, S.th_ext), true_tag, S.occ)
            res[int(t)]['n_rep'] = int(len(got))
        out[name] = res
        out[name + '_deliv'] = deliv
    out['inst_tag'] = true_tag[inst]
    out['voi_ms'] = float(np.mean(voi_ms)) if voi_ms else None
    out['voi_ms_max'] = float(np.max(voi_ms)) if voi_ms else None
    out['dev_alive_vec'] = dev_alive
    return out


def _score(P, true_tag, occ):
    pred = bayes_tags(P)
    red = true_tag == 2
    return dict(acc=float(np.mean(pred == true_tag)),
                red_recall=float(np.mean(pred[red] == 2)) if red.any() else np.nan,
                red_flagged=float(np.mean(pred[red] >= 1)) if red.any() else np.nan,
                false_green_occ=float(np.sum(occ[red & (pred == 0)])),
                false_green_n=int(np.sum(red & (pred == 0))),
                exp_cost=float(np.sum(expected_cost(P))),
                real_cost=float(np.sum(_realised_cost(pred, true_tag))))


def _realised_cost(pred, true_tag):
    from .inference import COST
    return COST[true_tag, pred]
