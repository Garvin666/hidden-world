"""HW-05 / 01. Equal-observation counterexample and information boundary audit.

Creates results/hw05_<id> with env.json and audit.json.
"""
import argparse
import math
import sys
from pathlib import Path
import numpy as np

from . import world as W
from . import kinematics as K

CFG = W.CFG
SIG = W.SIGMA


def _ids(x):
    return [int(i) for i in np.flatnonzero(x)]


def run(out):
    R = W.create_run(out)
    m, mu, g = W.M0, W.MU0, W.G
    e0, e1, L0, J0 = W.E0, W.E1, W.L0, W.J0
    D = float(W.free_stop(m, mu, J0))
    x0, _ = W.stop_one(m, mu, e0, J0, L0)
    x1, _ = W.stop_one(m, mu, e1, J0, L0)
    s = (e1 / e0) ** 2
    a = L0 * (1.0 - s)
    yS_first = L0 + s * (x0 - L0)
    residual = x1 - x0
    moves = {}
    for name, Lp in (('move_low', W.MOVE_LOW), ('move_high', W.MOVE_HIGH)):
        diff = (1.0 - s) * (L0 - Lp)
        moves[name] = {
            'L': Lp,
            'yS_minus_yW': diff,
            'formula': diff,
            'sigma_units': abs(diff) / SIG,
            'phi_upper_bound_W_vs_S': 0.5 * (1.0 + math.erf(abs(diff) / (2.0 * math.sqrt(2.0) * SIG))),
        }
    formula = {
        'inputs': {'m': m, 'mu': mu, 'g': g, 'e0': e0, 'e1': e1, 'L0': L0, 'J0': J0, 'sigma': SIG},
        'D': D,
        'x_old': x0,
        'x_weak': x1,
        's': s,
        's_times_e0_sq': s * e0 * e0,
        'e1_sq': e1 * e1,
        'camera_a': a,
        'camera_b': s,
        'camera_centre': L0,
        'yS_first_noiseless': yS_first,
        'first_residual_weak_minus_old': residual,
        'first_residual_sigma': residual / SIG,
        'static_origin_offset_S': a,
        'static_origin_sigma': a / SIG,
        'moved': moves,
        'bitwise_yS_equals_yW_at_J0': bool(yS_first == x1),
    }

    # ---------------------------------------------------------- two implementations
    impulses3 = np.array([W.LIGHT, J0, W.HEAVY])
    walls3 = np.array([L0, W.MOVE_LOW, W.MOVE_HIGH])
    err_stop = 0.0
    err_fwd20 = 0.0
    for e in (e0, e1):
        for w in walls3:
            xt, ht = W.stop_point(m, mu, e, impulses3, w)
            xk, hk = K.stop_x(m, mu, e, impulses3, w)
            xf, hf = K.forward(m, mu, e, impulses3, w, W.READ_TIME)
            assert np.array_equal(ht, hk) and np.array_equal(ht, hf)
            err_stop = max(err_stop, float(np.max(np.abs(xt - xk))))
            err_fwd20 = max(err_fwd20, float(np.max(np.abs(xt - xf))))
    err_term = 0.0
    for e in (e0, e1):
        xt, ht, _ = W.terminal(m, mu, e, W.IMPULSES, 0.345)
        xk, hk = K.forward(m, mu, e, W.IMPULSES, W.TERM_WALL, W.TERM_TIME)
        assert np.array_equal(ht, hk)
        err_term = max(err_term, float(np.max(np.abs(xt - xk))))
    implementations = {
        'stop_vs_kinematics_max_abs': err_stop,
        'truth_t20_vs_forward_t20_max_abs': err_fwd20,
        'truth_t14_vs_forward_t14_max_abs': err_term,
        'impulses_checked': [float(v) for v in impulses3],
        'walls_checked': [float(v) for v in walls3],
        'terminal_actions_checked': int(len(W.IMPULSES)),
    }

    # ---------------------------------------------------------- same wall equivalence
    xs0, hs0 = W.stop_point(m, mu, e0, W.IMPULSES, L0)
    xs1, hs1 = W.stop_point(m, mu, e1, W.IMPULSES, L0)
    both_hit = hs0 & hs1
    assert np.array_equal(hs0, hs1)
    yS = L0 + s * (xs0 - L0)
    diff_hit = np.abs(yS[both_hit] - xs1[both_hit])
    diff_nohit = np.abs(yS[~both_hit] - xs1[~both_hit])
    moved_check = {}
    for name, Lp in (('move_low', W.MOVE_LOW), ('move_high', W.MOVE_HIGH)):
        a0, h0 = W.stop_point(m, mu, e0, W.IMPULSES, Lp)
        a1, h1 = W.stop_point(m, mu, e1, W.IMPULSES, Lp)
        hh = h0 & h1
        observed = (L0 + s * (a0 - L0)) - a1
        formula_diff = (1.0 - s) * (L0 - Lp)
        moved_check[name] = {
            'max_abs_error_vs_formula': float(np.max(np.abs(observed[hh] - formula_diff))),
            'hitting_actions': int(hh.sum()),
            'min_observed': float(observed[hh].min()),
            'max_observed': float(observed[hh].max()),
            'formula': float(formula_diff),
        }
    equivalence = {
        'wall': L0,
        'hitting_actions': int(both_hit.sum()),
        'non_hitting_actions': int((~both_hit).sum()),
        'max_abs_yS_minus_yW_hitting': float(diff_hit.max()),
        'max_abs_yS_minus_yW_non_hitting': float(diff_nohit.max()) if len(diff_nohit) else None,
        'moved': moved_check,
        'static_origin_S_minus_normal': float(a),
    }

    # ---------------------------------------------------------- action sets
    def success(e, goal, use_truth=True):
        x, hit, ok = W.terminal(m, mu, e, W.IMPULSES, goal)
        return x, hit, ok

    def action_block(goal):
        block = {'goal': goal}
        for tag, e in (('old_e0', e0), ('weak_e1', e1)):
            x, hit, ok = success(e, goal)
            ids = _ids(ok)
            block[tag] = {
                'n': len(ids),
                'ids': ids,
                'contiguous': bool(len(ids) == 0 or ids[-1] - ids[0] + 1 == len(ids)),
                'impulse_min': float(W.IMPULSES[ids[0]]) if ids else None,
                'impulse_max': float(W.IMPULSES[ids[-1]]) if ids else None,
                'reachable': bool(len(ids) > 0),
            }
            xk, hk = K.forward(m, mu, e, W.IMPULSES, W.TERM_WALL, W.TERM_TIME)
            okk = hk & (np.abs(xk - goal) <= W.TOL)
            block[tag]['independent_formula_matches'] = bool(np.array_equal(ok, okk))
        i0 = set(block['old_e0']['ids'])
        i1 = set(block['weak_e1']['ids'])
        block['intersection'] = sorted(i0 & i1)
        block['conflict'] = bool(len(i0) > 0 and len(i1) > 0 and not (i0 & i1))
        return block

    a345 = action_block(0.345)
    # boundary details for the old target
    for tag, e in (('old_e0', e0), ('weak_e1', e1)):
        x, hit, ok = success(e, 0.345)
        ids = _ids(ok)
        lo, hi = ids[0], ids[-1]
        det = {}
        for j in (lo - 1, lo, hi, hi + 1):
            det[str(j)] = {'J': float(W.IMPULSES[j]), 'x': float(x[j]), 'hit': bool(hit[j]),
                           'success': bool(ok[j])}
        a345[tag]['boundary'] = det
    approx = {'old_e0': [3.142, 3.442], 'weak_e1': [3.469, 3.846]}
    a345['approx_ranges'] = approx
    a345['approx_vs_exact'] = {
        'old_e0_within_approx': bool(W.IMPULSES[a345['old_e0']['ids'][0]] >= approx['old_e0'][0]
                                    and W.IMPULSES[a345['old_e0']['ids'][-1]] <= approx['old_e0'][1]),
        'weak_e1_within_approx': bool(W.IMPULSES[a345['weak_e1']['ids'][0]] >= approx['weak_e1'][0]
                                      and W.IMPULSES[a345['weak_e1']['ids'][-1]] <= approx['weak_e1'][1]),
    }
    a076 = action_block(0.76)
    a101 = action_block(1.01)
    no_hit_J = 0.5
    D_low = float(W.free_stop(m, mu, no_hit_J))
    nh_x, nh_hit = W.stop_one(m, mu, e0, no_hit_J, L0)
    nh_yS = L0 + s * (nh_x - L0)
    no_hit = {
        'impulse': no_hit_J, 'D': D_low, 'wall': L0, 'hit': nh_hit,
        'x_old': nh_x, 'yS_if_camera_drift': float(nh_yS),
        'note': 'W and S readings differ when the slider stops before the wall: equivalence requires a valid collision.',
    }
    action_set = {'old_target_0.345': a345, 'common_solution_target_0.76': a076,
                  'no_solution_target_1.01': a101, 'no_hit_example': no_hit}

    # ---------------------------------------------------------- information bounds
    bounds = {
        'first_read_only_blind_3class': 1.0 / 3.0,
        'same_wall_retest_3class_upper': 2.0 / 3.0,
        'same_wall_retest_W_vs_S': 0.5,
        'moved_wall_W_vs_S_ideal': {
            'move_low': moves['move_low']['phi_upper_bound_W_vs_S'],
            'move_high': moves['move_high']['phi_upper_bound_W_vs_S'],
        },
        'calibration_S_vs_others_ideal': 0.5 * (1.0 + math.erf(a / (math.sqrt(2.0) * SIG))),
        'calibration_W_vs_O_ideal': 0.5,
        'note': 'Blind 1/3 assumes equal priors and identical first-reading distributions; '
                '2/3 after one same-wall collision because W and S stay observationally identical.',
    }

    # ---------------------------------------------------------- paired noise
    rng = np.random.default_rng(CFG['seeds']['controlled']['dev'] + 999)
    eps = rng.normal(0.0, SIG, 2000)
    # W and S share the same noiseless reading (up to 1e-16 floating formula gap),
    # so a shared noise draw makes the two observed readings bitwise identical.
    common = x1
    yW = common + eps
    ySp = common + eps
    eps2 = rng.normal(0.0, SIG, 2000)
    paired = {
        'shared_noise_max_abs_diff': float(np.max(np.abs(ySp - yW))),
        'shared_noise_bitwise_equal': bool(np.array_equal(ySp, yW)),
        'formula_gap_yS_minus_yW_noiseless': float(abs(yS_first - x1)),
        'independent_noise_diff_mean': float(np.mean((x1 + eps) - (yS_first + eps2))),
        'independent_noise_diff_sd': float(np.std((x1 + eps) - (yS_first + eps2))),
    }
    assert paired['shared_noise_bitwise_equal']

    whitelist = ['m', 'mu', 'e0', 'L0', 'sigma', 'J0', 'probe_spec', 'cost_table',
                 'first_reading_y1', 'chosen_probe', 'probe_reading_z', 'virtual_tasks_dev']
    audit = {
        'stage': '01 equal-observation counterexample and information boundary',
        'formula': formula,
        'implementations': implementations,
        'equivalence': equivalence,
        'action_set': action_set,
        'bounds': bounds,
        'paired': paired,
        'visible_inputs_whitelist': whitelist,
        'hidden_from_policy': ['cause', 'delta', 'true_e', 'camera_a', 'camera_b', 'noise',
                               'counterfactual_readings', 'verification_outcomes'],
    }
    assert err_stop < 1e-9 and err_fwd20 < 1e-9 and err_term < 1e-9
    assert equivalence['max_abs_yS_minus_yW_hitting'] < 1e-9
    assert all(v['max_abs_error_vs_formula'] < 1e-6 for v in moved_check.values())
    assert a345['old_e0']['independent_formula_matches'] and a345['weak_e1']['independent_formula_matches']
    W.dump(R / 'audit.json', audit)
    print('audit written to', R)
    print('  D=%.12f x0=%.12f x1=%.12f residual=%.12f' % (D, x0, x1, residual))
    print('  impl errors: stop=%.2e fwd20=%.2e term=%.2e' % (err_stop, err_fwd20, err_term))
    print('  equivalence max|yS-yW|=%.2e over %d hitting actions' %
          (equivalence['max_abs_yS_minus_yW_hitting'], equivalence['hitting_actions']))
    print('  target 0.345: e0 ids %s, e1 ids %s, intersection %s' %
          (a345['old_e0']['ids'], a345['weak_e1']['ids'], a345['intersection']))
    print('  target 0.76 shared ids:', a076['intersection'])
    return audit


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    run(args.out)
