"""HW-05 / 04 policy layer: posterior-to-repair decisions, model versions and planning.

No truth simulator and no scoring here. Inputs are public parameters, the online belief
filter posterior and at most one probe reading. The harness (evaluate.py) simulates the
hidden world and scores the resulting actions.
"""
import numpy as np

from .config import (CFG, SIGMA, E0, L0, M0, MU0, J0, IMPULSES, TERM_WALL, TERM_TIME,
                     TOL, PROBES, PROBE_NAMES)
from . import belief as B
from . import kinematics as K

CAUSES = B.CAUSES
RULES = B.RULES
UNDECIDED = float(CFG['design']['undecided'])
WRITE_P = float(CFG['detect']['write_p'])
COMMIT_MARGIN = float(CFG['evaluate']['commit_margin'])

ONLINE_SPACE = B.StateSpace(M0, MU0, E0, L0, B.delta_grid('online'))
ONLINE_HIT = B.default_hit_tables()
ONLINE_TABLES = B.LossTables(ONLINE_SPACE, ONLINE_HIT)


def default_model():
    return {'pW': 0.0, 'eW': float(E0), 'a': 0.0, 's': 1.0, 'rule': 'keep', 'version': 0}


def posterior_from_filter(filt):
    """Map the online HMM state (N, W_k, S_k) to the (W, S, O) x delta posterior."""
    Kk = filt.K
    p = np.zeros((3, Kk))
    p[0] = filt.p[1:1 + Kk]
    p[1] = filt.p[1 + Kk:1 + 2 * Kk]
    p[2, 0] = filt.p[0]
    return p


def pick_action(score):
    m = score.max()
    ids = np.flatnonzero(score >= m - 1e-12)
    return int(ids[len(ids) // 2])


def plan_action(model, goal, m, mu):
    """Terminal action for one new task under the current committed model."""
    x0, h0 = K.forward(m, mu, E0, IMPULSES, TERM_WALL, TERM_TIME)
    hit0 = (h0 & (np.abs(x0 - goal) <= TOL)).astype(float)
    if model['pW'] > 1e-12:
        xW, hW = K.forward(m, mu, model['eW'], IMPULSES, TERM_WALL, TERM_TIME)
        hitW = (hW & (np.abs(xW - goal) <= TOL)).astype(float)
    else:
        hitW = hit0
    score = (1.0 - model['pW']) * hit0 + model['pW'] * hitW
    j = pick_action(score)
    return j, float(score[j])


def predict_reading(model, wall, impulse):
    """Model prediction of the regular/probe terminal reading (normal sensor or drifted)."""
    x0, _ = K.stop_x(M0, MU0, E0, impulse, wall)
    x0 = float(x0)
    if model['pW'] > 1e-12:
        xW, _ = K.stop_x(M0, MU0, model['eW'], impulse, wall)
        x = (1.0 - model['pW']) * x0 + model['pW'] * float(xW)
    else:
        x = x0
    return float(model['a'] + model['s'] * x)


def predict_ruler(model, x):
    return float(model['a'] + model['s'] * x)


def predict_stop(model, wall, impulse):
    x0, _ = K.stop_x(M0, MU0, E0, impulse, wall)
    x0 = float(x0)
    if model['pW'] > 1e-12:
        xW, _ = K.stop_x(M0, MU0, model['eW'], impulse, wall)
        return float((1.0 - model['pW']) * x0 + model['pW'] * float(xW))
    return x0


def model_params(model):
    return {'pW': float(model['pW']), 'eW': float(model['eW']),
            'a': float(model['a']), 's': float(model['s'])}


def same_model(a, b, tol=0.01):
    pa, pb = model_params(a), model_params(b)
    return (abs(pa['pW'] - pb['pW']) <= max(tol, 0.05) and
            abs(pa['eW'] - pb['eW']) <= tol and
            abs(pa['a'] - pb['a']) <= tol and
            abs(pa['s'] - pb['s']) <= tol)


def expected_model_loss(p, tables, model, keys=('L_ctrl', 'L_cam', 'L_stop')):
    p = np.asarray(p, dtype=float)[None]
    lc, la, ls = tables.model_losses(np.array([model['pW']]), np.array([model['eW']]),
                                     np.array([model['a']]), np.array([model['s']]))
    L = lc + la + ls
    return float(np.einsum('zhk,zhk->', p, L))


def rule_losses(p, tables=None):
    tables = tables or ONLINE_TABLES
    L = tables.rule_losses(np.asarray(p)[None])
    exp = tables.expected(np.asarray(p)[None], L, lam=0.0)[0]
    return L, exp


def rule_decision(p, tables, lam, margin=COMMIT_MARGIN, probe_taken=False,
                  p_change=0.0, p_out=0.0, write_p=WRITE_P, probe_signal=False):
    """Posterior-optimal rule with error-write penalty and a commit/abandon gate."""
    p = np.asarray(p, dtype=float)
    L = tables.rule_losses(p[None])
    keys_all = ('L_ctrl', 'L_cam', 'L_stop')
    exp = tables.expected(p[None], L, lam=lam, keys=keys_all)[0]
    ph = p.sum(1)
    best = int(np.argmin(exp))
    improve = float(exp[0] - exp[best])
    conf = float(ph.max())
    undecided = bool(conf < UNDECIDED)
    change_conf = float(max(ph[0], ph[1]))
    evidence = bool((p_out < 0.3) and ((probe_taken and probe_signal) or
                                       (p_change >= write_p)))
    trigger = bool((not undecided) and (change_conf >= UNDECIDED) and evidence)
    return {
        'exp': [float(v) for v in exp],
        'best_rule': RULES[best],
        'best_idx': best,
        'improvement': improve,
        'conf': conf,
        'change_conf': change_conf,
        'undecided': undecided,
        'trigger': trigger,
        'probe_taken': bool(probe_taken),
        'probe_signal': bool(probe_signal),
        'p_change': float(p_change),
        'p_out': float(p_out),
        'ph': [float(v) for v in ph],
        'models': L['models'],
    }


def _extract(m, key):
    return float(np.asarray(m[key]).reshape(-1)[0])


def model_for_mapping(p, tables, mapping, old_model, version):
    """Build a new model dict for a repair mapping given posterior p (3,K)."""
    models, ph = B.rule_models(np.asarray(p)[None], tables.space)
    pW = float(ph[0, 0])
    pS = float(ph[0, 1])
    e_hat = _extract(models['physics'], 'eW')
    a_hat = _extract(models['camera'], 'a')
    s_hat = _extract(models['camera'], 's')
    if mapping == 'keep':
        return dict(old_model)
    if mapping == 'physics':
        return {'pW': 1.0, 'eW': e_hat, 'a': 0.0, 's': 1.0,
                'rule': 'physics', 'version': version}
    if mapping == 'camera':
        return {'pW': 0.0, 'eW': float(E0), 'a': a_hat, 's': s_hat,
                'rule': 'camera', 'version': version}
    if mapping == 'joint':
        return {'pW': 1.0, 'eW': e_hat, 'a': a_hat, 's': s_hat,
                'rule': 'joint', 'version': version}
    if mapping == 'mix':
        return {'pW': pW, 'eW': e_hat, 'a': pS * a_hat, 's': pS * s_hat + (1.0 - pS),
                'rule': 'mix', 'version': version}
    raise ValueError(mapping)


def reset_model_from_reading(old_model, y, wall=L0, impulse=J0, version=0):
    """Naive reset: treat the reading as the new normal stop point under a normal camera."""
    x = float(y)
    D = float(impulse) ** 2 / (2.0 * M0 * M0 * MU0 * CFG['physics']['g'])
    if D <= wall or x >= wall:
        return dict(old_model), False
    e2 = (wall - x) / (D - wall)
    if not np.isfinite(e2) or e2 <= 0:
        return dict(old_model), False
    e = float(np.sqrt(np.clip(e2, 0.40 ** 2, 0.80 ** 2)))
    new = {'pW': 1.0, 'eW': e, 'a': 0.0, 's': 1.0, 'rule': 'reset', 'version': version}
    return new, (not same_model(new, old_model))


def decide_repair(repair_method, p, tables, old_model, lam, probe_taken, p_change,
                  p_out, alarm, y_regular, version, margin=COMMIT_MARGIN, dec=None,
                  probe_signal=False):
    """Decide the repair action for one step.

    Returns dict(decision, model, committed, rule). ``version`` is the candidate version id.
    """
    p = np.asarray(p, dtype=float)
    if dec is None:
        dec = rule_decision(p, tables, lam, margin=margin, probe_taken=probe_taken,
                            p_change=p_change, p_out=p_out, probe_signal=probe_signal)
    out = {'decision': dec, 'model': dict(old_model), 'committed': False, 'rule': 'keep'}
    if repair_method == 'frozen':
        return out
    if repair_method == 'reset':
        if alarm:
            new, changed = reset_model_from_reading(old_model, y_regular, version=version)
            if changed:
                out.update(model=new, committed=True, rule='reset')
        return out
    if repair_method == 'targeted':
        # revert to the old model when the posterior returns to the stable state
        default = default_model()
        if not same_model(old_model, default, tol=1e-9):
            ph = p.sum(1)
            cur = expected_model_loss(p, tables, old_model)
            keep = expected_model_loss(p, tables, default)
            if keep + margin < cur and ph[2] >= 0.6 and not dec['undecided']:
                new = dict(default)
                new['version'] = version
                new['rule'] = 'keep'
                out.update(model=new, committed=True, rule='keep')
                return out
        if dec['trigger'] and dec['best_idx'] != 0:
            cur = expected_model_loss(p, tables, old_model)
            if cur - dec['exp'][dec['best_idx']] > margin:
                new = model_for_mapping(p, tables, dec['best_rule'], old_model, version)
                if not same_model(new, old_model):
                    out.update(model=new, committed=True, rule=dec['best_rule'])
        return out
    # fixed-mapping baselines share the same trigger and readings as targeted
    mapping = {'physics_only': 'physics', 'camera_only': 'camera',
               'joint': 'joint', 'mix': 'mix'}.get(repair_method)
    if mapping is None:
        raise ValueError(repair_method)
    if dec['trigger']:
        new = model_for_mapping(p, tables, mapping, old_model, version)
        if not same_model(new, old_model):
            out.update(model=new, committed=True, rule=mapping)
    return out


def choose_probe_online(method, p, scores, lam, lam_idx, shallow, conf_threshold=0.7,
                        rng=None, random_times=None, t=None):
    """Probe choice for the online loop given posterior p (3,K) and precomputed scores."""
    if method == 'skip' or method == 'zero':
        return 'skip'
    if method == 'random':
        # random baseline: only at pre-drawn legal times, random fixed probe
        if random_times is None or t not in random_times:
            return 'skip'
        return ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate'][
            int(rng.integers(0, 6))]
    if method in ('retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate'):
        return method
    if method == 'mi':
        return max(['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate'],
                   key=lambda q: scores[q]['mi'])
    if method == 'sep':
        return max(['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate'],
                   key=lambda q: scores[q]['sep'])
    if method == 'shallow':
        r = float(p.reshape(-1)[0])  # unused placeholder
        raise RuntimeError('shallow needs residual; call choose_probe_shallow')
    if method == 'lowconf':
        conf = float(p.sum(1).max())
        return 'move_low' if conf < conf_threshold else 'skip'
    if method == 'single_task':
        return max(PROBE_NAMES, key=lambda q: scores[q]['value_single'])
    if method == 'multi_task':
        return max(PROBE_NAMES, key=lambda q: scores[q]['value_multi'])
    if method == 'proposed':
        return max(PROBE_NAMES, key=lambda q: scores[q]['value_ctrl'][lam_idx])
    if method == 'proposed_l0':
        return max(PROBE_NAMES, key=lambda q: scores[q]['value_ctrl'][0])
    raise ValueError(method)


def choose_probe_shallow(y_regular, L0v, shallow):
    r = float(y_regular) - float(K.stop_x(M0, MU0, E0, J0, L0v)[0])
    if r < shallow['c']:
        return shallow['low']
    return shallow['high_low'] if L0v < 0.55 else shallow['high_high']
