"""Dual-task fixed-evidence family generator.

One family = one public evidence record shared verbatim by two tasks:
  task A: walled independent rail task (slide record is a parasitic measurement)
  task B: wall-less stop-distance task on the same rail as the slide record.
Diagnosis depends only on `evidence`; task fields carry no anomaly label and no seed.
The generator returns public records (safe for the prediction stage) and a separate truth dict.
"""
import math
import numpy as np

from common_r import canonical_json, sha256_text
from paired import physics as PH

SCENARIOS = ('clean', 'drag', 'sensor', 'sensor_drag', 'outlier', 'unmodeled', 'ambiguous', 'locked')
PROBS = (0.20, 0.16, 0.10, 0.06, 0.10, 0.10, 0.22, 0.06)
N_REPEAT = 3


def _rng(seed, idx, stream):
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(idx), int(stream))))


def make_family(seed, idx, scenario=None):
    r = _rng(seed, idx, 100)
    rn = _rng(seed, idx, 101)
    sc = scenario if scenario is not None else str(r.choice(SCENARIOS, p=PROBS))
    mu_true, k_true, s_true, b_true = 0.25, 0.0, 1.0, 0.0
    outlier_slots = []
    speeds = PH.SPEEDS
    n_rep = N_REPEAT
    sigma_slide = PH.SIGMA_SLIDE
    if sc == 'ambiguous':
        # deliberately weak-evidence regime: low speeds + fewer repeats; true law may be
        # constant or mildly drag-affected, so evidence alone cannot fully separate them.
        speeds = (0.35, 0.55, 0.75, 0.95)
        n_rep = 2
        sigma_slide = 0.045
        if float(r.random()) < 0.5:
            k_true = float(r.uniform(0.35, 0.65))
    elif sc == 'drag':
        k_true = float(r.uniform(0.70, 1.30))
    elif sc == 'sensor':
        s_true = float(r.uniform(0.90, 1.10))
        b_true = float(r.uniform(-0.05, 0.05))
    elif sc == 'sensor_drag':
        k_true = float(r.uniform(0.70, 1.30))
        s_true = float(r.uniform(0.92, 1.08))
        b_true = float(r.uniform(-0.04, 0.04))
    elif sc == 'outlier':
        mu_true = 0.25
        n_out = int(r.integers(1, 3))
        for _ in range(n_out):
            outlier_slots.append((int(r.integers(0, len(PH.SPEEDS))), int(r.integers(0, N_REPEAT)),
                                  float(r.choice([-1.0, 1.0]) * r.uniform(0.25, 0.55))))
    elif sc == 'unmodeled':
        mu_true = float(r.uniform(0.32, 0.40))
    elif sc == 'locked':
        pass

    # ---------------- evidence: slide stop-distance records
    slide = []
    for si, v in enumerate(speeds):
        for rep in range(n_rep):
            d_true = float(PH.d_linear(v, k_true, mu_true)) if k_true > 0 else float(PH.d_const(v, mu_true))
            y = float(PH.camera(d_true, s_true, b_true)) + float(rn.normal(0.0, sigma_slide))
            for (osi, orep, delta) in outlier_slots:
                if (osi, orep) == (si, rep):
                    y += delta
            slide.append({'speed': float(v), 'value': round(y, 6), 'slot': f'v{si}r{rep}'})
    # ---------------- evidence: calibration readings
    calibration = []
    for pos in PH.CALIB_POS:
        for rep in range(N_REPEAT):
            y = float(PH.camera(pos, s_true, b_true)) + float(rn.normal(0.0, PH.SIGMA_CALIB))
            calibration.append({'position': float(pos), 'value': round(y, 6)})
    if sc == 'locked':
        # contradictory readings at the same known position -> mandatory lock alarm
        calibration[0]['value'] = round(PH.camera(PH.CALIB_POS[0], 1.0, 0.0) + 0.20, 6)
        calibration[1]['value'] = round(PH.camera(PH.CALIB_POS[0], 1.0, 0.0) - 0.20, 6)
        calibration[2]['value'] = round(PH.camera(PH.CALIB_POS[0], 1.0, 0.0) + 0.19, 6)

    evidence = {
        'slide': slide,
        'calibration': calibration,
        'prior': {'mu_nom': PH.MU_NOM, 'k_nom': 0.0, 'sigma_slide_m': sigma_slide,
                  'sigma_calib_m': PH.SIGMA_CALIB, 'camera_L_m': PH.L_CAM},
        'units': {'distance': 'm', 'speed': 'm/s', 'impulse': 'N*s'},
    }
    ev_hash = sha256_text(canonical_json(evidence))
    evidence['evidence_sha256'] = ev_hash

    # ---------------- task A: walled independent rail task
    m_a = float(r.uniform(0.90, 1.10))
    mu_a = float(r.uniform(0.22, 0.26))
    e_a = float(r.uniform(0.60, 0.70))
    # choose a reachable goal from a random wall-contact action on the common grid
    for _ in range(20):
        j_pick = float(r.choice(PH.ACTION_IMPULSES))
        hit0, x0, contact0 = PH.task_a_hit(np.array([j_pick]), m_a, mu_a, e_a, 0.0, tol=100.0)
        if bool(contact0[0]) and 0.30 <= float(x0[0]) <= 0.60:
            break
    goal_a = float(x0[0])

    # ---------------- task B: wall-less stop task on the slide rail
    v_goal = float(r.uniform(1.0, 2.4))
    goal_b = float(PH.x_nowall_scalar(v_goal, mu_true, k_true)) + float(rn.normal(0.0, 0.02))
    goal_b = max(0.06, goal_b)
    alt_cands = [0.12, 0.85]
    goal_b_alt = max(alt_cands, key=lambda g: abs(g - goal_b))

    pub_a = {
        'task_id': 'A', 'kind': 'walled_independent', 'same_track_as_slide': False,
        'task_m': round(m_a, 6), 'task_mu': round(mu_a, 6), 'e_fixed': round(e_a, 6),
        'goal_m': round(goal_a, 6), 'wall_m': PH.WALL_A, 'deadline_s': PH.TERM, 'tol_m': PH.TOL_A,
        'mass_kg': round(m_a, 6), 'evidence': evidence,
    }
    pub_b = {
        'task_id': 'B', 'kind': 'nowall_slide', 'same_track_as_slide': True,
        'goal_m': round(goal_b, 6), 'mass_kg': PH.MASS_B, 'wall_m': None,
        'deadline_s': PH.TERM, 'tol_m': PH.TOL_B, 'evidence': evidence,
    }
    truth = {
        'family_id': f'{int(seed)}:fam:{int(idx):04d}', 'seed': int(seed), 'index': int(idx),
        'scenario': sc, 'mu_true': mu_true, 'k_true': k_true, 's_true': s_true, 'b_true': b_true,
        'outlier_slots': outlier_slots, 'locked': bool(sc == 'locked'),
        'task_a': {'task_m': pub_a['task_m'], 'task_mu': pub_a['task_mu'], 'e_fixed': pub_a['e_fixed'],
                   'goal_m': pub_a['goal_m']},
        'task_b': {'goal_m': pub_b['goal_m'], 'goal_alt_m': round(goal_b_alt, 6),
                   'mass_kg': pub_b['mass_kg'], 'tol_m': pub_b['tol_m']},
        'evidence_sha256': ev_hash,
    }
    return {'family_id': truth['family_id'], 'public_A': pub_a, 'public_B': pub_b, 'truth': truth}


def make_split(seed, n_families):
    return [make_family(seed, k) for k in range(int(n_families))]


def make_alt_task_b(fam):
    pub = dict(fam['public_B'])
    pub['goal_m'] = fam['truth']['task_b']['goal_alt_m']
    return pub
