"""Post-earthquake NB-IoT uplink for SHM reports: damage-coupled cell failures and a
discrete-event (SimPy) simulation of report delivery under different schedulers.

Physical coupling to the earthquake (same ground-motion realisation as the buildings):
  * a base station (BS) on a rooftop fails if its host building is red-tagged;
  * a BS loses mains power if its serving substation fails (Hazus substation fragility
    on PGA); with probability p_backup it has battery backup of U(1,4) h, otherwise it
    goes off-air immediately;
  * sensors in red-tagged buildings survive with probability p_sensor_red (edge node
    and its own battery may be lost with the building).
Radio: 3GPP TR 38.901 UMa NLOS path loss at 0.9 GHz + 6 dB log-normal shadowing +
indoor penetration loss; a device attaches to the alive BS with least coupling loss if
below the NB-IoT maximum coupling loss (164 dB). The achievable uplink rate decreases
with coupling loss (coverage-enhancement repetitions).
Capacity: each cell gives SHM traffic a share of its uplink after the post-event
signalling/traffic surge.

References
- 3GPP TR 38.901 v17 -- channel model (UMa NLOS path loss, shadow fading).
- 3GPP TR 45.820 -- NB-IoT coverage target (MCL 164 dB) and capacity.
- FEMA Hazus Earthquake Model Technical Manual -- substation fragility.
"""
from __future__ import annotations
import numpy as np
import simpy
from scipy.stats import norm

FC_GHZ = 0.9
MCL_DB = 164.0
TX_DBM = 23.0
H_BS, H_UT = 25.0, 1.5

# coupling loss (dB) -> effective NB-IoT uplink rate (bit/s) at the PHY, monotone,
# after repetitions; anchored at ~60 kbit/s near cell centre and ~0.3 kbit/s at MCL
_CL_TAB = np.array([120, 130, 140, 144, 150, 154, 160, 164])
_RATE_TAB = np.array([62e3, 45e3, 18e3, 10e3, 4e3, 2e3, 0.6e3, 0.3e3])


def pathloss_uma_nlos(d2d_m, fc_ghz=FC_GHZ, h_bs=H_BS, h_ut=H_UT):
    d3 = np.sqrt(d2d_m ** 2 + (h_bs - h_ut) ** 2)
    pl_los = 28.0 + 22 * np.log10(d3) + 20 * np.log10(fc_ghz)
    pl_nlos = 13.54 + 39.08 * np.log10(d3) + 20 * np.log10(fc_ghz) - 0.6 * (h_ut - 1.5)
    return np.maximum(pl_los, pl_nlos)


def rate_from_cl(cl_db):
    return np.exp(np.interp(cl_db, _CL_TAB, np.log(_RATE_TAB)))


def hex_sites(xmin, xmax, ymin, ymax, isd_km):
    pts = []
    dy = isd_km * np.sqrt(3) / 2
    row = 0
    y = ymin
    while y <= ymax + 1e-9:
        x0 = xmin + (isd_km / 2 if row % 2 else 0)
        x = x0
        while x <= xmax + 1e-9:
            pts.append((x, y))
            x += isd_km
        y += dy
        row += 1
    return np.array(pts)


# Substation fragility (PGA medians g, betas): Hazus 6.1 Technical Manual Table 8-29,
# low-voltage substations with unanchored/standard components -- the class whose
# damage functions Hazus uses by default. (Anchored/seismic: 0.15/0.29/0.45/0.90 g.)
SUBST_MED = np.array([0.13, 0.26, 0.34, 0.74])
SUBST_BETA = np.array([0.65, 0.50, 0.40, 0.40])


def substation_failed(pga_g, rng):
    """Substation loses function at 'extensive' or worse."""
    p = norm.cdf(np.log(pga_g / SUBST_MED[2]) / SUBST_BETA[2])
    return rng.random(len(pga_g)) < p


class Network:
    """Static radio geometry for one city: BS sites, substations, shadowing."""

    def __init__(self, bs_xy, sub_xy, dev_xy, rng, shadow_db=6.0, pen_db=12.0, bs_host=None):
        self.bs_xy, self.sub_xy, self.dev_xy = bs_xy, sub_xy, dev_xy
        d = np.hypot(*(dev_xy[:, None, :] - bs_xy[None, :, :]).transpose(2, 0, 1)) * 1e3
        self.cl = pathloss_uma_nlos(np.maximum(d, 10.0)) + rng.normal(0, shadow_db, d.shape) + pen_db
        self.bs_sub = np.argmin(np.hypot(*(bs_xy[:, None, :] - sub_xy[None, :, :]).transpose(2, 0, 1)), axis=1)
        self.bs_host = bs_host            # building index hosting each BS (rooftop)

    def realise(self, rng, host_red, sub_pga, p_backup=0.5, blackout=False, p_backhaul=0.0):
        """Per-BS off-air time (s after the event); inf = stays on air within horizon.
        blackout=True: regional grid loss, every site depends on its backup battery."""
        nb = len(self.bs_xy)
        sub_fail = np.ones(len(sub_pga), bool) if blackout else substation_failed(sub_pga, rng)
        power_lost = sub_fail[self.bs_sub]
        has_batt = rng.random(nb) < p_backup
        batt_s = rng.uniform(1, 4, nb) * 3600
        off = np.full(nb, np.inf)
        off[power_lost & ~has_batt] = 0.0
        off[power_lost & has_batt] = batt_s[power_lost & has_batt]
        if host_red is not None:
            off[host_red] = 0.0
        if p_backhaul > 0:                 # backhaul / transport link lost at the event
            off[rng.random(nb) < p_backhaul] = 0.0
        return off, power_lost

    def attach(self, alive):
        """Serving BS (or -1) and coupling loss for each device given alive BS mask."""
        cl = np.where(alive[None, :], self.cl, np.inf)
        best = np.argmin(cl, axis=1)
        clb = cl[np.arange(len(cl)), best]
        best[clb > MCL_DB] = -1
        return best, clb


def simulate_delivery(net, off_time, dev_alive, ready_s, size_bits, policy_fn,
                      share, horizon_s=7200.0, replan_s=60.0, rng=None, grants_per_min=np.inf):
    """Discrete-event simulation of SHM report uplink.

    Each alive cell serves one report at a time (time = access + size / (rate * share)),
    where 'access' = 60 / grants_per_min models the per-cell budget of uplink access grants
    that the network gives barred machine-type devices under overload (3GPP extended
    access barring with network-triggered paging); it chooses
    among reports pending at its attached devices by policy_fn(t, pending_ids) -> order.
    Devices re-attach when their cell goes off-air. Returns delivery time per device
    (np.inf if not delivered within horizon).
    """
    env = simpy.Environment()
    nd = len(dev_alive)
    delivered = np.full(nd, np.inf)
    nbs = len(off_time)

    def alive_mask(t):
        return off_time > t

    state = {'serving': None, 'cl': None}

    def reattach(t):
        s, c = net.attach(alive_mask(t))
        state['serving'], state['cl'] = s, c

    reattach(0.0)
    change_times = sorted(set(off_time[np.isfinite(off_time) & (off_time > 0) & (off_time < horizon_s)]))

    def topology_watcher():
        for tc in change_times:
            yield env.timeout(tc - env.now)
            reattach(env.now)

    def cell(b):
        while env.now < horizon_s:
            if off_time[b] <= env.now:
                return
            t = env.now
            mine = np.where((state['serving'] == b) & dev_alive & (ready_s <= t) & ~np.isfinite(delivered))[0]
            if len(mine) == 0:
                nxt = ready_s[(state['serving'] == b) & dev_alive & (ready_s > t) & ~np.isfinite(delivered)]
                wait = (nxt.min() - t) if len(nxt) else replan_s
                yield env.timeout(max(min(wait, replan_s), 1e-3))
                continue
            j = mine[policy_fn(t, mine, delivered)[0]]
            dur = 60.0 / grants_per_min + size_bits[j] / (rate_from_cl(state['cl'][j]) * share)
            if t + dur > off_time[b]:               # cell dies mid-transfer
                yield env.timeout(max(off_time[b] - t, 1e-3))
                return
            yield env.timeout(dur)
            if state['serving'][j] == b or True:
                delivered[j] = env.now

    env.process(topology_watcher())
    for b in range(nbs):
        env.process(cell(b))
    env.run(until=horizon_s)
    return delivered
