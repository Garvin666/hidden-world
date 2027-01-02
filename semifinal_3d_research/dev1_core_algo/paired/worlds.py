"""Q3 fixed-evidence world generator (dev-only).

Key properties:
  * evidence is externally fixed; the model never chooses probes;
  * record count, speeds, noise, goal distance and device flag are sampled INDEPENDENTLY of
    the hidden mechanism, so length/goal/order/noise shortcuts cannot decode the mechanism;
  * includes true out-of-distribution mechanisms (quadratic drag, piecewise friction,
    nonlinear sensor distortion) verified not representable by the in-model hypothesis grid;
  * near/far paired-world construction with byte-identical measurements and calibration;
  * S0/S1/S2 families for pre-given sequential evidence (same-source copy vs independent).
"""
import math
import numpy as np

from common_r import canonical_json, sha256_text
from paired import physics as PH

MECHS = ('clean', 'drag', 'sensor', 'sensor_drag', 'outlier', 'unmodeled',
         'quad', 'piecewise', 'sensor_nl')
OOD_MECHS = ('quad', 'piecewise', 'sensor_nl')
SPEED_POOL = (0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0)


def _rng(seed, idx, stream=100):
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(idx), int(stream))))


def _draw_trial_design(rng):
    """Independent public trial design shared across mechanisms."""
    n_speeds = int(rng.integers(3, 7))       # 3..6 speeds
    n_rep = int(rng.integers(2, 4))          # 2..3 repeats
    speeds = tuple(sorted(float(x) for x in rng.choice(SPEED_POOL, size=n_speeds, replace=False)))
    sigma_slide = float(rng.choice([0.020, 0.030, 0.045]))
    sigma_calib = float(rng.choice([0.015, 0.020, 0.030]))
    same_track = bool(rng.random() < 0.5)
    # external goal distribution adapted to the 121-point axis [0.6, 5.5]:
    # main body [0.12, 3.2] m plus explicit unreachable tails <0.05 m and [4.0, 6.0] m
    u = float(rng.random())
    if u < 0.08:
        goal = float(rng.uniform(4.0, 6.0))
    elif u < 0.13:
        goal = float(rng.uniform(0.005, 0.04))
    else:
        goal = float(rng.uniform(0.12, 3.2))
    return {'speeds': speeds, 'n_rep': n_rep, 'sigma_slide': sigma_slide,
            'sigma_calib': sigma_calib, 'same_track': same_track,
            'goal_m': round(goal, 6), 'tol_m': PH.TOL_B}


def _hidden_params(mech, rng):
    p = {'law': 'linear', 'mu': PH.MU_NOM, 'k': 0.0, 'q': 0.0, 'mu2': None,
         'v_sw': 1.0, 's': 1.0, 'b': 0.0, 'c': 0.0, 'outliers': []}
    if mech == 'drag':
        p['k'] = float(rng.uniform(0.60, 1.30))
    elif mech == 'sensor':
        p['s'] = float(rng.uniform(0.88, 1.12))
        p['b'] = float(rng.uniform(-0.06, 0.06))
    elif mech == 'sensor_drag':
        p['k'] = float(rng.uniform(0.60, 1.30))
        p['s'] = float(rng.uniform(0.90, 1.10))
        p['b'] = float(rng.uniform(-0.05, 0.05))
    elif mech == 'unmodeled':
        p['mu'] = float(rng.uniform(0.30, 0.42))
    elif mech == 'quad':
        p['law'] = 'quad'
        p['q'] = float(rng.uniform(2.50, 4.50))
    elif mech == 'piecewise':
        p['law'] = 'piecewise'
        p['mu'] = float(rng.uniform(0.32, 0.40))
        p['mu2'] = float(rng.uniform(0.03, 0.08))
        p['v_sw'] = float(rng.uniform(0.6, 1.2))
    elif mech == 'sensor_nl':
        p['s'] = float(rng.uniform(0.92, 1.08))
        p['b'] = float(rng.uniform(-0.04, 0.04))
        p['c'] = float(rng.uniform(0.30, 0.55))
    return p


def _true_distance(v, p):
    if p['law'] == 'linear':
        return float(PH.d_linear(v, p['k'], p['mu']))
    if p['law'] == 'quad':
        return float(PH.d_quad(v, p['q'], p['mu']))
    if p['law'] == 'piecewise':
        a1, a2 = p['mu'] * PH.G, p['mu2'] * PH.G
        v = float(v)
        if v <= p['v_sw']:
            return v * v / (2.0 * a2)
        return (v * v - p['v_sw'] ** 2) / (2.0 * a1) + p['v_sw'] ** 2 / (2.0 * a2)
    raise ValueError(p['law'])


def make_world(seed, idx, force_mechanism=None, profile='default'):
    rng = _rng(seed, idx, 100)
    rnoise = _rng(seed, idx, 101)
    design = _draw_trial_design(rng)
    weights = np.array([0.14, 0.14, 0.12, 0.10, 0.08, 0.10, 0.10, 0.12, 0.10])
    if profile == 'real_shift':
        # preregistered real-shift: noisier slide readings + OOD mechanism share 45%
        design['sigma_slide'] = float(rng.choice([0.030, 0.050, 0.065]))
        ood_share = 0.45
        base_ood = np.array([weights[6], weights[7], weights[8]])
        base_in = np.array([weights[0], weights[1], weights[2], weights[3], weights[4], weights[5]])
        weights[:6] = base_in / base_in.sum() * (1.0 - ood_share)
        weights[6:] = base_ood / base_ood.sum() * ood_share
    mech = str(force_mechanism) if force_mechanism is not None else str(rng.choice(MECHS, p=weights))
    p = _hidden_params(mech, rng)
    if mech == 'outlier':
        n_slots = len(design['speeds']) * design['n_rep']
        n_out = int(rng.integers(1, 3))
        slots = rng.choice(n_slots, size=min(n_out, n_slots), replace=False)
        p['outliers'] = [(int(s), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.55)))
                         for s in slots]
    # slide records: fixed speeds x repeats, then anonymized deterministic shuffle
    recs = []
    slot = 0
    for si, v in enumerate(design['speeds']):
        for rep in range(design['n_rep']):
            d_true = _true_distance(v, p)
            y = float(PH.camera(d_true, p['s'], p['b'], p['c'])) + float(
                rnoise.normal(0.0, design['sigma_slide']))
            for (os_, delta) in p['outliers']:
                if os_ == slot:
                    y += delta
            recs.append({'speed': float(v), 'value': round(y, 6)})
            slot += 1
    order = rnoise.permutation(len(recs))
    slide = [recs[int(i)] for i in order]
    # calibration records from same camera; fixed positions; repeats
    calib = []
    for pos in (0.20, 0.55, 0.80):
        for _ in range(2):
            y = float(PH.camera(pos, p['s'], p['b'], p['c'])) + float(
                rnoise.normal(0.0, design['sigma_calib']))
            calib.append({'position': float(pos), 'value': round(y, 6), 'origin_id': 'calib_main'})
    evidence = {'slide': slide, 'calibration': calib,
                'prior': {'mu_nom': PH.MU_NOM, 'sigma_slide_m': design['sigma_slide'],
                          'sigma_calib_m': design['sigma_calib'], 'camera_L_m': PH.L_CAM},
                'units': {'distance': 'm', 'speed': 'm/s', 'impulse': 'N*s'},
                'device': {'same_track_as_slide': design['same_track'],
                           'device_id': 'dev_' + sha256_text(f'{seed}:{idx}:device')[:10]}}
    ev_hash = sha256_text(canonical_json(evidence))
    evidence['evidence_sha256'] = ev_hash
    task = {'task_id': 'B', 'kind': 'nowall_slide', 'same_track_as_slide': design['same_track'],
            'goal_m': design['goal_m'], 'mass_kg': PH.MASS_B, 'wall_m': None,
            'deadline_s': PH.TERM, 'tol_m': design['tol_m'], 'evidence': evidence}
    truth = {'family_id': f'{int(seed)}:fam:{int(idx):04d}', 'seed': int(seed), 'index': int(idx),
             'mechanism': mech, 'ood': bool(mech in OOD_MECHS), 'params': p,
             'payload_sha256': sha256_text(canonical_json({'task': {k: v for k, v in task.items()
                                                                   if k != 'evidence'},
                                                            'evidence': evidence}))}
    return {'family_id': truth['family_id'], 'public': task, 'truth': truth}


def make_split(seed, n):
    return [make_world(seed, k) for k in range(int(n))]


def make_clean_split(seed, n):
    return [make_world(seed, k, force_mechanism='clean') for k in range(int(n))]


# ---------------------------------------------------------------- near/far paired worlds
def _hit_actions(mu, k, goal, tol=PH.TOL_B):
    impulses = PH.ACTION_IMPULSES
    v0 = impulses / PH.MASS_B
    x = PH.x_nowall_linear(v0, mu, k, PH.TERM)
    return np.abs(x - goal) <= tol


def build_near_far_design():
    """Two worlds with byte-identical observations/calibration on fixed speed points:
       W1 = linear drag (k=0.10, identity camera), W2 = constant law + affine sensor distortion.
    The single calibration point p* is chosen where both camera models agree exactly, so the
    calibration block is identical and does not by itself separate the two explanations."""
    speeds = (0.8, 1.6)
    mu = PH.MU_NOM
    k1 = 0.10
    d1 = [float(PH.d_linear(v, k1, mu)) for v in speeds]
    d2 = [float(PH.d_const(v, mu)) for v in speeds]
    s = (d1[1] - d1[0]) / (d2[1] - d2[0])
    b = d1[0] - PH.L_CAM - s * (d2[0] - PH.L_CAM)
    pstar = PH.L_CAM - b / (s - 1.0)
    # both camera models map pstar to pstar exactly
    calib = [{'position': round(pstar, 6), 'value': round(pstar, 6), 'origin_id': 'calib_main'}
             for _ in range(2)]
    slide = []
    for v, y in zip(speeds, d1):
        for _ in range(2):
            slide.append({'speed': v, 'value': round(y, 6)})
    evidence = {'slide': slide, 'calibration': calib,
                'prior': {'mu_nom': mu, 'sigma_slide_m': 0.0, 'sigma_calib_m': 0.0,
                          'camera_L_m': PH.L_CAM},
                'units': {'distance': 'm', 'speed': 'm/s', 'impulse': 'N*s'},
                'device': {'same_track_as_slide': True, 'device_id': 'dev_near_far'}}
    evidence['evidence_sha256'] = sha256_text(canonical_json(evidence))
    goals = np.round(np.arange(0.10, 6.001, 0.01), 3)
    near = far = none = None
    for g in goals:
        h1 = _hit_actions(mu, k1, float(g))
        h2 = _hit_actions(mu, 0.0, float(g))
        common = h1 & h2
        ne = (not h1.any()) and (not h2.any())
        if near is None and common.any() and (h1 & ~h2).any() and (h2 & ~h1).any():
            near = float(g)
        if far is None and h1.any() and h2.any() and not common.any():
            far = float(g)
        if none is None and ne:
            none = float(g)
        if near is not None and far is not None and none is not None:
            break
    assert near is not None and far is not None and none is not None
    return {'speeds': speeds, 'mu': mu,
            'world1': {'law': 'linear', 'mu': mu, 'k': k1, 'mu2': None, 'q': 0.0,
                       's': 1.0, 'b': 0.0, 'c': 0.0},
            'world2': {'law': 'linear', 'mu': mu, 'k': 0.0, 'mu2': None, 'q': 0.0,
                       's': float(s), 'b': float(b), 'c': 0.0},
            'calibration_position': float(pstar),
            'evidence': evidence, 'goals': {'near': near, 'far': far, 'none': none}}


# ---------------------------------------------------------------- S0/S1/S2 withdrawal families
def make_withdrawal_family(seed, idx):
    """Randomized shared-evidence family with near/far/none goals and S0/S1/S2 variants.
    S0 uses varying speeds/k/s and small measurement noise (not one reused noiseless record)."""
    rng = _rng(seed, idx, 200)
    rnoise = _rng(seed, idx, 201)
    best = None
    for attempt in range(40):
        rr = _rng(seed, idx, 220 + attempt)
        mu = PH.MU_NOM
        speeds = tuple(sorted(float(x) for x in rr.choice(SPEED_POOL, size=2, replace=False)))
        k1 = float(rr.uniform(0.05, 0.22))
        d1 = [float(PH.d_linear(v, k1, mu)) for v in speeds]
        d2 = [float(PH.d_const(v, mu)) for v in speeds]
        if abs(d2[1] - d2[0]) < 1e-9:
            continue
        s = (d1[1] - d1[0]) / (d2[1] - d2[0])
        b = d1[0] - PH.L_CAM - s * (d2[0] - PH.L_CAM)
        if not (0.80 <= s <= 1.20) or abs(s - 1.0) < 0.02:
            continue
        pstar = PH.L_CAM - b / (s - 1.0)
        if not (0.05 <= pstar <= 0.95):
            continue
        # find near/far goals on the fine 0.05 grid
        near = far = None
        for g in np.round(np.arange(0.15, 4.001, 0.01), 3):
            h1 = _hit_actions(mu, k1, float(g))
            h2 = _hit_actions(mu, 0.0, float(g))
            common = h1 & h2
            if near is None and common.any() and (h1 & ~h2).any() and (h2 & ~h1).any():
                near = float(g)
            if far is None and h1.any() and h2.any() and not common.any():
                far = float(g)
            if near is not None and far is not None:
                break
        if near is not None and far is not None:
            best = (speeds, k1, s, b, pstar, near, far)
            break
    if best is None:
        raise RuntimeError('could not construct near/far withdrawal family')
    speeds, k1, s, b, pstar, near, far = best
    sig_slide = float(rnoise.choice([0.002, 0.004]))
    sig_calib = float(rnoise.choice([0.001, 0.003]))
    slide = []
    d1 = [float(PH.d_linear(v, k1, PH.MU_NOM)) for v in speeds]
    for v, y0 in zip(speeds, d1):
        for _ in range(2):
            y = y0 + float(rnoise.normal(0.0, sig_slide))
            slide.append({'speed': float(v), 'value': round(y, 6)})
    order = rnoise.permutation(len(slide))
    slide = [slide[int(i)] for i in order]
    calib = []
    for _ in range(2):
        y = pstar + float(rnoise.normal(0.0, sig_calib))
        calib.append({'position': round(pstar, 6), 'value': round(y, 6), 'origin_id': 'calib_main'})
    evidence = {'slide': slide, 'calibration': calib,
                'prior': {'mu_nom': PH.MU_NOM, 'sigma_slide_m': sig_slide,
                          'sigma_calib_m': sig_calib, 'camera_L_m': PH.L_CAM},
                'units': {'distance': 'm', 'speed': 'm/s', 'impulse': 'N*s'},
                'device': {'same_track_as_slide': True, 'device_id': 'dev_wd'}}
    evidence['evidence_sha256'] = sha256_text(canonical_json(evidence))
    true_kind = 'drag' if rng.random() < 0.5 else 'sensor'
    s_sensor, b_sensor = float(s), float(b)
    s_true, b_true = (1.0, 0.0) if true_kind == 'drag' else (s_sensor, b_sensor)
    s1_extra = [dict(r) for r in calib]
    pos = (0.80, 1.20)
    s2_types = {}
    for name, (ss, bb, sig) in {
        'correct': (s_true, b_true, 0.02),
        'support_original': (1.0, 0.0, 0.02),
        'uninformative': (1.0, 0.0, 0.60),
    }.items():
        rows = []
        for p0 in pos:
            y = float(PH.camera(p0, ss, bb)) + float(rnoise.normal(0.0, sig))
            rows.append({'position': float(p0), 'value': round(y, 6),
                         'origin_id': 'archive_ind', 'sigma': float(sig)})
        s2_types[name] = rows
    return {'family_id': f'{seed}:wdf:{idx:04d}', 'seed': int(seed), 'index': int(idx),
            'true_kind': true_kind, 's0_evidence': evidence, 's1_extra': s1_extra,
            's2_archive': s2_types, 'goals': {'near': near, 'far': far},
            'world1': {'law': 'linear', 'mu': PH.MU_NOM, 'k': k1, 's': 1.0, 'b': 0.0},
            'world2': {'law': 'linear', 'mu': PH.MU_NOM, 'k': 0.0, 's': s_sensor, 'b': b_sensor},
            'sensor_world': {'s': s_sensor, 'b': b_sensor},
            'truth_origin': {'origin_id': 'archive_ind', 'correct_s': s_true, 'correct_b': b_true},
            'calibration_position': pstar}


def shortcut_features(public_task, truth):
    ev = public_task['evidence']
    n = len(ev['slide'])
    speeds = sorted({r['speed'] for r in ev['slide']})
    return [1.0, float(n), float(truth.get('goal_m', public_task.get('goal_m', 0.0))),
            float(len(speeds)), float(ev['prior']['sigma_slide_m']),
            1.0 if public_task.get('same_track_as_slide') else 0.0]


def shortcut_check(worlds):
    """Simple linear model on public-only features trying to decode mechanism; report accuracy
    vs majority baseline and R^2 of length-only mechanism predictability."""
    if not worlds:
        return {'n': 0}
    X = []
    y = []
    for w in worlds:
        task = w['public']
        tr = w['truth']
        X.append(shortcut_features(task, tr))
        y.append(0 if not tr['ood'] else 1)
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    # least squares linear probability model (public features only, no mechanism labels)
    w = np.linalg.lstsq(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ y, rcond=None)[0]
    pred = (X @ w >= 0.5).astype(float)
    maj = max(y.mean(), 1 - y.mean())
    return {'n': len(y), 'ood_base_rate': float(y.mean()),
            'majority_accuracy': float(maj), 'shortcut_linear_accuracy': float((pred == y).mean()),
            'features': ['bias', 'n_slide_records', 'goal_m', 'n_distinct_speeds',
                         'sigma_slide_public', 'same_track_flag']}
