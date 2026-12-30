#!/usr/bin/env python
"""Export frozen-replay scenes for the HW-08 3D interactive page.

Reads frozen evaluation logs (results/evaluate) and re-derives per-scene branches for the
adaptive policy (same sampler, same thresholds, same planning) with all five probe
actions + skip, for the post-reveal counterfactual panel.  Writes view/scenes.json once.

Run from the project root:
  python -B -X utf8 tasks/HW08_01/view/export_scenes.py
"""
import json
import sys
from pathlib import Path
import numpy as np

VIEW = Path(__file__).resolve().parent
R = VIEW.parent
ROOT = R.parents[1]
for p in (str(R), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import world as W  # noqa: E402
import policy as P  # noqa: E402
import run as RUN  # noqa: E402

EVAL = R / 'results' / 'evaluate'


def rl(p):
    return [json.loads(s) for s in Path(p).read_text('utf8').splitlines() if s.strip()]


def rj(p):
    return json.loads(Path(p).read_text('utf8'))


def r6(x):
    return float(round(float(x), 6))


def build_scene(seed, episode, tag, drow, erow, calib, frames):
    split = frames[seed]['split']
    fits = frames[seed]['fits']
    ok = frames[seed]['ok']
    m = fits['m']
    e = int(episode)
    ep1 = {k: (v[e:e + 1].copy() if isinstance(v, np.ndarray) else v) for k, v in split.items()}
    ep1['n'] = 1
    thr = calib['methods']['adaptive']['threshold']
    ok1 = ok[e:e + 1]
    branches = {}
    chosen_branch = None
    for a in [-1, 0, 1, 2, 3, 4]:
        act = np.array([a], dtype=int)
        traj = P.trajectory(m, ep1, act)
        dec = P.decide(m, traj, thr, mode='standard')
        best, bscore, feas = P.plan_scores(ok1, dec['p_exec'])
        executed = bool((~dec['paused_pre'][0]) and feas[0])
        J = float(W.ACTIONS[best[0]]) if executed else None
        hit = False
        if executed:
            _, _, hit = W.terminal_point(ep1['task_m'], ep1['task_mu'], ep1['terminal_e'],
                                         np.array([J]), ep1['goal_phys'])
            hit = bool(np.ravel(hit)[0])
        if executed:
            reason = ''
        elif dec['alarm'][0]:
            reason = 'alarm'
        elif dec['revision_failed'][0]:
            reason = 'revision_empty'
        else:
            reason = 'no_feasible'
        cp2 = P.class_posteriors(m, traj['p2'])[0]
        cpe = P.class_posteriors(m, dec['p_exec'])[0]
        br = {
            'action': int(a),
            'x': (r6(W.X_PROBES[a]) if a >= 0 else None),
            'probe_J': (r6(float(W.probe_impulse(W.X_PROBES[a]))) if a >= 0 else None),
            'z': (r6(ep1['probe_z'][0, a]) if a >= 0 else None),
            'a1': (r6(traj['a1'][0]) if a >= 0 else None),
            'a0': r6(traj['a0'][0]), 'a2': r6(traj['a2'][0]), 'T': r6(traj['T'][0]),
            'seal_mean': r6(traj['seal_mean'][0]), 'seal_sd': r6(traj['seal_sd'][0]),
            'seal_lo': r6(traj['seal_lo'][0]), 'seal_hi': r6(traj['seal_hi'][0]),
            'interval_miss': bool(traj['interval_miss'][0]),
            'alarm': bool(dec['alarm'][0]), 'revision': bool(dec['revision'][0]),
            'revision_failed': bool(dec['revision_failed'][0]),
            'executed': executed, 'pause_reason': reason,
            'J': (r6(J) if J is not None else None), 'hit': bool(hit),
            'map_class': m['cls_names'][int(cp2.argmax())], 'conf': r6(cp2.max()),
            'map_exec': m['cls_names'][int(cpe.argmax())], 'conf_exec': r6(cpe.max()),
        }
        branches[str(a)] = br
    chosen_action = int(erow['action'])
    chosen = branches[str(chosen_action)]
    # sanity: export reproduces the frozen evaluation row
    assert chosen_action == int(drow['xstar']), 'xstar mismatch'
    assert abs(chosen['T'] - drow['T']) < 1e-5, 'T mismatch'
    assert chosen['alarm'] == bool(erow['alarm']) and chosen['executed'] == bool(erow['executed'])
    assert chosen['hit'] == bool(erow['hit']), 'hit mismatch'
    # predictive probe-reading ranges at H0 for the five candidates
    p0 = fits['p0'][e]
    pr_ranges = []
    for xi in range(W.N_X):
        fp = m['f_probe'][:, xi]
        mean = float(p0 @ fp)
        var = float(W.SIGMA ** 2 + p0 @ (fp * fp) - mean * mean)
        sd = float(np.sqrt(max(var, W.SIGMA ** 2)))
        pr_ranges.append({'x': r6(W.X_PROBES[xi]), 'mean': r6(mean), 'sd': r6(sd),
                          'lo': r6(mean - W.T95_Z * sd), 'hi': r6(mean + W.T95_Z * sd)})
    drow_local = frames[seed]['det'][(seed, episode)]
    # full-precision choice basis so the page can independently re-derive x* (no rounded ties)
    D_full = [float(v) for v in fits['D'][e]]
    Q_full = [float(v) for v in fits['Q'][e]]
    a0_full = float(fits['a0'][e])
    w_full = float(P.w_of_a(np.array([a0_full]))[0])
    U_full = [float((1.0 - w_full) * D_full[k] + w_full * Q_full[k] - W.PROBE_COST) for k in range(W.N_X)]
    best_full = int(np.argmax(np.array(U_full)))
    xstar_full = -1 if (bool(fits['severe'][e]) or U_full[best_full] <= 0.0) else best_full
    assert xstar_full == chosen_action, 'full-precision choice mismatch'
    public = {
        'id': 'E%d-%d' % (seed, episode),
        'kind': 'episode',
        'label': tag['label'],
        'tag': tag['tag'],
        'anonymous_history': {'y1': r6(ep1['y1'][0]), 'y2': r6(ep1['y2'][0])},
        'a0': r6(drow['a0']), 'w': r6(drow['w']), 'severe': bool(drow['severe']),
        'D': drow['D'], 'Q': drow['Q'], 'U': drow['U'],
        'Qsens30': drow['Qsens30'], 'Qsens50': drow['Qsens50'],
        'xD': int(drow['xD']), 'xQ': int(drow['xQ']), 'xstar': chosen_action,
        'maxU': drow['maxU'], 'gap': drow['gap'], 'contested': bool(drow['contested']),
        'motivation': drow['motivation'],
        'pred_ranges': pr_ranges,
        'budget_total': 1, 'budget_used': (1 if chosen_action >= 0 else 0), 'probe_cost': W.PROBE_COST,
        'threshold': r6(thr), 'q_window': r6(W.Q_WINDOW), 'k_tol': r6(W.K_TOL),
        'seal': {'mean': chosen['seal_mean'], 'sd': chosen['seal_sd'],
                 'lo': chosen['seal_lo'], 'hi': chosen['seal_hi']},
        'probe': {'x': chosen['x'], 'J': chosen['probe_J'], 'z': chosen['z']},
        'a1': chosen['a1'], 'a2': chosen['a2'], 'T': chosen['T'],
        'y3': r6(ep1['y3'][0]),
        'interval_miss': chosen['interval_miss'], 'alarm': chosen['alarm'],
        'revision': chosen['revision'],
        'executed': chosen['executed'], 'pause_reason': chosen['pause_reason'],
        'J': chosen['J'], 'hit': chosen['hit'],
        'map_class': chosen['map_class'], 'conf': chosen['conf'],
        'map_exec': chosen['map_exec'], 'conf_exec': chosen['conf_exec'],
        'workpiece': {'task_m': r6(ep1['task_m'][0]), 'task_mu': r6(ep1['task_mu'][0]),
                      'goal_cam': r6(ep1['goal_cam'][0])},
        'choice_full': {'D': D_full, 'Q': Q_full, 'U': U_full, 'a0': a0_full, 'w': w_full,
                        'severe': bool(fits['severe'][e]), 'maxU': U_full[best_full]},
    }
    future = {'branches': branches,
              'branch_order': ['skip', '0', '1', '2', '3', '4']}
    truth = {
        'group': str(ep1['group'][0]),
        'group_desc': W.GROUP_NAMES[str(ep1['group'][0])],
        'reg_mean': r6(ep1['reg_mean'][0]),
        'delta': r6(ep1['delta'][0]), 'mu_ref': r6(ep1['mu_ref'][0]),
        'a_true': r6(ep1['a_true'][0]), 's_true': r6(ep1['s_true'][0]),
        'e_true': r6(ep1['e_true'][0]), 'shift': r6(ep1['shift'][0]),
        'glitch_pos': int(ep1['glitch_pos'][0]),
        'glitch_off': [r6(ep1['glitch_off'][0, 0]), r6(ep1['glitch_off'][0, 1])],
        'terminal_e': r6(ep1['terminal_e'][0]),
        'probe_means': [r6(v) for v in ep1['probe_means'][0]],
        'goal_phys': r6(ep1['goal_phys'][0]),
        'task_m': r6(ep1['task_m'][0]), 'task_mu': r6(ep1['task_mu'][0]),
        'hit_truth': bool(erow['hit']),
        'executed': bool(erow['executed']),
        'pause_reason': erow['pause_reason'],
        'J': erow['J'],
    }
    physics = {
        'g': W.G, 'm0': W.M0, 'mu0': W.MU0, 'e0': W.E0, 'L0': W.L0, 'J0': W.J0,
        'sigma': W.SIGMA, 'term_wall': W.TERM_WALL, 'term_time': W.TERM_TIME, 'tol': W.TOL,
        'xs': [r6(v) for v in W.X_PROBES],
        'J_probe': [r6(float(W.probe_impulse(v))) for v in W.X_PROBES],
    }
    return {'id': public['id'], 'kind': 'episode', 'label': tag['label'], 'tag': tag['tag'],
            'public': public, 'future': future, 'truth': truth, 'physics': physics,
            'source': {'seed': int(seed), 'episode': int(episode), 'group': str(ep1['group'][0]),
                       'motivation': drow['motivation']}}


def build_fixture():
    fb = W.fixture_fb_pair()
    fc = W.fixture_four_causes(0.08)
    physics = {
        'g': W.G, 'm0': W.M0, 'mu0': W.MU0, 'e0': W.E0, 'L0': W.L0, 'J0': W.J0,
        'sigma': W.SIGMA, 'term_wall': W.TERM_WALL, 'term_time': W.TERM_TIME, 'tol': W.TOL,
        'xs': [r6(v) for v in W.X_PROBES],
        'J_probe': [r6(float(W.probe_impulse(v))) for v in W.X_PROBES],
    }
    return {
        'id': 'FIX-FB', 'kind': 'fixture_fb', 'label': '教学夹具 · 相同读数', 'tag': 'HW-06 配对',
        'fixture': {
            'FB': {k: r6(v) for k, v in fb.items()},
            'J_anchor': r6(fb['J_anchor']),
            'worlds': {
                'F': {'mu_ref': 0.35, 'e_true': W.E0, 'a': 0.0, 's': 1.0, 'label': 'F · 参考摩擦 μ=0.35'},
                'B': {'mu_ref': W.MU0, 'e_true': W.E0, 'a': r6(fb['shift_b']), 's': 1.0,
                      'label': 'B · 相机平移 b=−0.1571 m'},
            },
            'four_causes': {'delta_e': fc['delta_e'], 'r_star': r6(fc['r_star']),
                            'r0': r6(fc['r0']), 'params_in_range': fc['params_in_range'],
                            'worlds': {k: {'e': r6(fc[k]['e']), 'mu': r6(fc[k]['mu']),
                                           'a': r6(fc[k]['a']), 's': r6(fc[k]['s'])}
                                       for k in ('W', 'S', 'B', 'F')},
                            'probe_pred': {
                                'W': [r6(float(W.probe_mean(fc['W']['e'], fc['W']['mu'], fc['W']['a'], fc['W']['s'], x))) for x in W.X_PROBES],
                                'S': [r6(float(W.probe_mean(fc['S']['e'], fc['S']['mu'], fc['S']['a'], fc['S']['s'], x))) for x in W.X_PROBES],
                                'B': [r6(float(W.probe_mean(fc['B']['e'], fc['B']['mu'], fc['B']['a'], fc['B']['s'], x))) for x in W.X_PROBES],
                                'F': [r6(float(W.probe_mean(fc['F']['e'], fc['F']['mu'], fc['F']['a'], fc['F']['s'], x))) for x in W.X_PROBES]}},
        },
        'physics': physics,
    }


def main():
    out_p = VIEW / 'scenes.json'
    if out_p.exists():
        raise SystemExit('refuse to overwrite scenes.json')
    calib = rj(R / 'results' / 'calibration.json')
    det_rows = rl(EVAL / 'adaptive_selections.jsonl')
    ep_rows = [r for r in rl(EVAL / 'episodes.jsonl') if r['method'] == 'adaptive']
    det = {(r['seed'], r['episode']): r for r in det_rows}
    eps = {(r['seed'], r['episode']): r for r in ep_rows}
    seeds_used = sorted(set(r['seed'] for r in det_rows))

    # selection predicates (deterministic: first match in (seed, episode) order)
    def first(pred, prefer=None):
        cand = [(k, d, eps[k]) for k, d in sorted(det.items()) if pred(d, eps[k])]
        if prefer is not None:
            cand = sorted(cand, key=lambda t: (0 if prefer(t[1], t[2]) else 1, t[0]))
        if not cand:
            return None
        return cand[0][0]

    # neutral selector labels: the slot/tag is shown only after reveal (see 使用说明 index)
    slots = [
        ('案例 01', '辨识', first(
            lambda d, e: d['group'] == 'W' and d['motivation'] == '辨识' and e['executed']
            and (not e['alarm']) and (not e['revision']) and e['hit'] and d['xstar'] == 2
            and e['map_pre'] == 'W' and e['conf_max'] >= 0.8)),
        ('案例 02', '质疑', first(
            lambda d, e: d['group'] in ('B', 'U') and d['motivation'] == '质疑' and e['alarm']
            and (not e['executed']) and d['xstar'] == 4,
            prefer=lambda d, e: d['group'] == 'B')),
        ('案例 03', '质疑命中', first(
            lambda d, e: d['group'] in ('B', 'U') and d['motivation'] == '质疑' and e['executed']
            and e['hit'] and d['xstar'] == 4,
            prefer=lambda d, e: d['group'] == 'B')),
        ('案例 04', '错误', first(
            lambda d, e: d['group'] in ('B', 'U') and e['executed'] and (not e['hit'])
            and e['conf_max'] >= 0.8,
            prefer=lambda d, e: d['group'] == 'U' and d['motivation'] == '质疑')),
        ('案例 05', '稳定', first(
            lambda d, e: d['group'] == 'N' and d['motivation'] == '跳过' and e['executed']
            and e['hit'] and e['conf_max'] >= 0.8)),
        ('案例 06', '误报', first(
            lambda d, e: d['group'] == 'G' and e['alarm'] and (not e['executed'])
            and d['motivation'] == '原本已失配')),
        ('案例 07', '折中', first(
            lambda d, e: d['motivation'] == '折中' and e['executed'] and e['hit']
            and d['group'] in ('W', 'S', 'F', 'N'))),
    ]
    missing = [s[0] for s in slots if s[2] is None]
    if missing:
        raise SystemExit('no episode matched slots: %s' % missing)

    # build frames for the seeds needed (fits recomputed deterministically)
    needed = sorted(set(k[0] for _, _, k in slots))
    frames = {}
    for seed in needed:
        split = W.sample_split(seed, W.COUNTS['eval'], W.GROUPS)
        fits = RUN.compute_fits(split, need_ext=False)
        ok = P.build_ok_table(fits['m'], split)
        frames[seed] = {'split': split, 'fits': fits, 'ok': ok, 'det': det}

    scenes = []
    for label, tag, key in slots:
        seed, episode = key
        sc = build_scene(seed, episode, {'label': label, 'tag': tag}, det[key], eps[key], calib, frames)
        scenes.append(sc)
    scenes.append(build_fixture())

    doc = {
        'version': 'hw08-view-1',
        'mode': 'frozen_policy_replay',
        'note': 'All AI decisions are frozen Python outputs; JavaScript recomputes exact 1D kinematics for animation and manual teaching probes only. Interface isolation, not security.',
        'scenes': scenes,
        'text': {
            'no_webgl': 'WebGL2 不可用：三维场景未通过，已降级为双轨二维回放（同一冻结数据与状态机）。',
            'mode_badge': '冻结策略回放',
            'manual_badge': '手动试探 · 教学演示，不计入样本',
        },
    }
    with out_p.open('x', encoding='utf8', newline='\n') as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('scenes exported: %d' % len(scenes))
    for sc in scenes:
        if sc['kind'] == 'episode':
            p = sc['public']
            print('  %-8s %s %s motivation=%s x*=%s alarm=%s executed=%s hit=%s' % (
                p['id'], sc['label'], sc['source']['group'], p['motivation'], p['xstar'],
                p['alarm'], p['executed'], p['hit']))


if __name__ == '__main__':
    main()
