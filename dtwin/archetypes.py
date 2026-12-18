"""2-D nonlinear RC moment-frame archetypes for Amman's building stock (OpenSeesPy).

Fibre-section force-based beam-columns, Concrete02 (confined core / unconfined cover)
and Steel02 reinforcement, P-Delta column transformation, 5% Rayleigh damping.
Two design levels: 'pre' (gravity-designed, low confinement, small columns) and
'code' (seismically detailed, larger confined columns).

References
- McKenna et al. (2010) OpenSees; Zhu, McKenna & Scott (2018) OpenSeesPy, SoftwareX 7.
- Mander, Priestley & Park (1988) J. Struct. Eng. 114(8) -- confinement (via factor K).
- FEMA (2020) Hazus Earthquake Model Technical Manual -- C1 drift thresholds.
- Mainstone (1971) Proc. ICE 49 -- equivalent diagonal strut width for masonry infill.
"""
from __future__ import annotations
import numpy as np
import openseespy.opensees as ops

# archetype definitions ---------------------------------------------------------
ARCHETYPES = {
    #  id      stories  design  col (b,h) m [lower, upper]   beam (b,h)  rho_col  rho_beam  K_conf
    'A1-2S-pre':  dict(ns=2, design='pre',  col=[(0.35, 0.35)] * 2, beam=(0.25, 0.45), rc=0.010, rb=0.008, K=1.05),
    'A2-4S-pre':  dict(ns=4, design='pre',  col=[(0.35, 0.35)] * 2 + [(0.30, 0.30)] * 2, beam=(0.25, 0.50), rc=0.010, rb=0.008, K=1.05),
    'A3-4S-code': dict(ns=4, design='code', col=[(0.45, 0.45)] * 2 + [(0.40, 0.40)] * 2, beam=(0.30, 0.55), rc=0.014, rb=0.010, K=1.30),
    'A4-8S-code': dict(ns=8, design='code', col=[(0.55, 0.55)] * 3 + [(0.50, 0.50)] * 3 + [(0.45, 0.45)] * 2,
                       beam=(0.30, 0.60), rc=0.014, rb=0.010, K=1.30),
}

# Hazus C1 inter-storey drift thresholds (slight, moderate, extensive, complete)
# low-rise (1-3 st), mid-rise (4-7 st), high-rise (8+); pre-code -> 'low code', code -> 'moderate code'
# Hazus 6.1 drift-ratio thresholds (slight, moderate, extensive, complete).
# C1 = bare RC moment frame (kept for comparison); C3 = RC frame with unreinforced
# masonry infill, the class that matches Amman's infilled frames (used for results).
# Low-rise values: Hazus 6.1 Technical Manual Table 5-16; mid- and high-rise values are
# back-calculated from the spectral-displacement medians of Tables 5-21 (Low-Code) and
# 5-22 (Pre-Code) with Equation 5-4 (S_d = drift x alpha_2 x h). Hazus does not permit
# C3 above Low-Code, so code-designed infilled frames take the Low-Code values.
HAZUS_IDR_C1 = {
    ('L', 'pre'):  [0.0040, 0.0064, 0.0160, 0.0400],
    ('M', 'pre'):  [0.0027, 0.0043, 0.0107, 0.0267],
    ('M', 'code'): [0.0033, 0.0053, 0.0133, 0.0333],
    ('H', 'code'): [0.0025, 0.0040, 0.0100, 0.0250],
}
HAZUS_IDR_C3 = {
    ('L', 'pre'):  [0.0024, 0.0048, 0.0120, 0.0280],
    ('M', 'pre'):  [0.0016, 0.0032, 0.0080, 0.0187],
    ('M', 'code'): [0.0020, 0.0040, 0.0100, 0.0233],
    ('H', 'code'): [0.0015, 0.0030, 0.0075, 0.0175],
}
HAZUS_IDR = HAZUS_IDR_C1          # backward compatibility


def height_class(ns):
    return 'L' if ns <= 3 else ('M' if ns <= 7 else 'H')


def drift_thresholds(arch_id, system='C3'):
    a = ARCHETYPES[arch_id]
    tab = HAZUS_IDR_C3 if system == 'C3' else HAZUS_IDR_C1
    return np.array(tab[(height_class(a['ns']), a['design'])])


# model -------------------------------------------------------------------------
NBAY, LBAY, H1, HS = 3, 5.0, 3.5, 3.2
FC, FY, ES = 25.0e3, 400.0e3, 200.0e6       # kPa
W_FLOOR = 7.5 * 5.0                          # kN/m on beams (7.5 kPa x 5 m tributary)
# masonry infill (hollow concrete block, typical of Amman): prism strength, modulus, thickness
FM, EM, TINF = 4.0e3, 3.0e6, 0.15             # kPa, kPa, m
G = 9.81


def _rect_fiber_section(tag, b, h, rho, K, nf=10):
    cover = 0.04
    fc = FC
    Ec = 4700 * np.sqrt(fc / 1e3) * 1e3
    eps0 = 2 * fc / Ec
    # unconfined cover
    ops.uniaxialMaterial('Concrete02', tag * 10 + 1, -fc, -eps0, -0.2 * fc, -0.0035, 0.1, 0.1 * fc * 0.1, 0.1 * Ec)
    # confined core (strength K*fc, crushing strain scaled with K)
    fcc = K * fc
    ecu = 0.004 + 0.06 * (K - 1.0)
    ops.uniaxialMaterial('Concrete02', tag * 10 + 2, -fcc, -2 * fcc / Ec * (1 + 5 * (K - 1)), -0.2 * fcc, -ecu, 0.1, 0.1 * fc * 0.1, 0.1 * Ec)
    ops.uniaxialMaterial('Steel02', tag * 10 + 3, FY, ES, 0.01, 18.0, 0.925, 0.15)
    y1, z1 = h / 2, b / 2
    As_tot = rho * b * h
    nbar = 3
    Abar = As_tot / (2 * nbar)
    ops.section('Fiber', tag)
    ops.patch('rect', tag * 10 + 2, nf, 1, -y1 + cover, -z1 + cover, y1 - cover, z1 - cover)
    ops.patch('rect', tag * 10 + 1, nf, 1, -y1, -z1, y1, -z1 + cover)
    ops.patch('rect', tag * 10 + 1, nf, 1, -y1, z1 - cover, y1, z1)
    ops.patch('rect', tag * 10 + 1, 2, 1, -y1, -z1 + cover, -y1 + cover, z1 - cover)
    ops.patch('rect', tag * 10 + 1, 2, 1, y1 - cover, -z1 + cover, y1, z1 - cover)
    ops.layer('straight', tag * 10 + 3, nbar, Abar, y1 - cover, z1 - cover, y1 - cover, -z1 + cover)
    ops.layer('straight', tag * 10 + 3, nbar, Abar, -y1 + cover, z1 - cover, -y1 + cover, -z1 + cover)


def build(arch_id):
    a = ARCHETYPES[arch_id]
    ns = a['ns']
    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 3)
    elev = np.r_[0.0, H1 + HS * np.arange(ns)]
    nid = lambda i, j: 100 * j + i + 1
    for j, z in enumerate(elev):
        for i in range(NBAY + 1):
            ops.node(nid(i, j), i * LBAY, z)
            if j == 0:
                ops.fix(nid(i, j), 1, 1, 1)
    # floor masses (2-D frame share), lumped at nodes
    m_floor = W_FLOOR * NBAY * LBAY / G
    for j in range(1, ns + 1):
        for i in range(NBAY + 1):
            share = 0.5 if i in (0, NBAY) else 1.0
            ops.mass(nid(i, j), m_floor * share / NBAY, m_floor * share / NBAY, 0.0)
    ops.geomTransf('PDelta', 1)
    ops.geomTransf('Linear', 2)
    sec = {}
    tag = 1
    for j in range(ns):
        bh = a['col'][j]
        if bh not in sec:
            _rect_fiber_section(tag, bh[0], bh[1], a['rc'], a['K'])
            sec[bh] = tag
            tag += 1
    _rect_fiber_section(tag, a['beam'][0], a['beam'][1], 2 * a['rb'], a['K'])  # rb = ratio per face
    beam_sec = tag
    ops.beamIntegration('Lobatto', 1000, beam_sec, 4)
    e = 1
    for s_tag in set(sec.values()):
        ops.beamIntegration('Lobatto', 1000 + s_tag, s_tag, 4)
    for j in range(ns):
        it = 1000 + sec[a['col'][j]]
        for i in range(NBAY + 1):
            ops.element('forceBeamColumn', e, nid(i, j), nid(i, j + 1), 1, it); e += 1
    beams = []
    for j in range(1, ns + 1):
        for i in range(NBAY):
            ops.element('forceBeamColumn', e, nid(i, j), nid(i + 1, j), 2, 1000); beams.append(e); e += 1
    # masonry infill: two compression-only diagonal struts per bay (Mainstone width)
    if a.get('infill', True):
        Ec = 4700 * np.sqrt(FC / 1e3) * 1e3
        ops.uniaxialMaterial('Concrete01', 900, -FM, -0.002, -0.2 * FM, -0.006)
        for j in range(ns):
            h = elev[j + 1] - elev[j]
            bc, hc = a['col'][j]
            Ic = bc * hc ** 3 / 12
            hw = h - a['beam'][1]
            Lw = LBAY - hc
            th = np.arctan2(hw, Lw)
            lam = (EM * TINF * np.sin(2 * th) / (4 * Ec * Ic * hw)) ** 0.25
            d = np.hypot(hw, Lw)
            w = 0.175 * d * (lam * h) ** -0.4
            for i in range(NBAY):
                ops.element('truss', e, nid(i, j), nid(i + 1, j + 1), w * TINF, 900); e += 1
                ops.element('truss', e, nid(i + 1, j), nid(i, j + 1), w * TINF, 900); e += 1
    # gravity
    ops.timeSeries('Linear', 1)
    ops.pattern('Plain', 1, 1)
    for b in beams:
        ops.eleLoad('-ele', b, '-type', '-beamUniform', -W_FLOOR)
    ops.constraints('Plain'); ops.numberer('RCM'); ops.system('BandGeneral')
    ops.test('NormDispIncr', 1e-8, 50); ops.algorithm('Newton')
    ops.integrator('LoadControl', 0.1); ops.analysis('Static')
    ok = ops.analyze(10)
    ops.loadConst('-time', 0.0)
    ops.wipeAnalysis()
    return dict(ns=ns, elev=elev, nid=nid, ok=ok)


def periods(n=3):
    lam = np.array(ops.eigen(n))
    return 2 * np.pi / np.sqrt(lam)


def run_record(arch_id, acc_g, dt, zeta=0.05, collapse_idr=0.10):
    """Nonlinear time-history analysis. Returns dict with T1 pre/post, peak IDR per
    storey, peak roof drift ratio, residual max IDR, and a status flag."""
    info = build(arch_id)
    ns, nid, elev = info['ns'], info['nid'], info['elev']
    T = periods(3)
    w1, w3 = 2 * np.pi / T[0], 2 * np.pi / T[min(2, len(T) - 1)]
    a0 = zeta * 2 * w1 * w3 / (w1 + w3)
    a1 = zeta * 2 / (w1 + w3)
    ops.rayleigh(a0, 0.0, a1, 0.0)
    ops.timeSeries('Path', 2, '-dt', dt, '-values', *(np.asarray(acc_g) * G).tolist())
    ops.pattern('UniformExcitation', 2, 1, '-accel', 2)
    ops.constraints('Plain'); ops.numberer('RCM'); ops.system('BandGeneral')
    ops.test('NormDispIncr', 1e-6, 30)
    ops.algorithm('Newton')
    ops.integrator('Newmark', 0.5, 0.25)
    ops.analysis('Transient')
    hs = np.diff(elev)
    cols = [nid(0, j) for j in range(ns + 1)]
    peak = np.zeros(ns)
    tfinal = len(acc_g) * dt + 2.0
    t, status = 0.0, 'ok'
    step = dt
    while t < tfinal - 1e-9:
        ok = ops.analyze(1, step)
        if ok != 0:
            for alg in (('ModifiedNewton', '-initial'), ('KrylovNewton',), ('NewtonLineSearch', 0.8)):
                ops.algorithm(*alg)
                ok = 0
                for _ in range(4):
                    ok = ops.analyze(1, step / 4)
                    if ok != 0:
                        break
                ops.algorithm('Newton')
                if ok == 0:
                    break
            if ok != 0:
                status = 'nonconv'
                break
        t = ops.getTime()
        u = np.array([ops.nodeDisp(c, 1) for c in cols])
        idr = np.abs(np.diff(u)) / hs
        peak = np.maximum(peak, idr)
        if peak.max() > collapse_idr:
            status = 'collapse'
            break
    u = np.array([ops.nodeDisp(c, 1) for c in cols])
    resid = float(np.max(np.abs(np.diff(u)) / hs))
    try:
        T1_post = float(periods(1)[0]) if status == 'ok' else np.nan
    except Exception:
        T1_post = np.nan
    roof = float(np.max(np.abs(u[-1]))) / elev[-1]
    return dict(T1=float(T[0]), T1_post=T1_post, idr=peak, max_idr=float(peak.max()),
                resid_idr=resid, status=status)
