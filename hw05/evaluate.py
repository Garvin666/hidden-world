"""HW-05 / 04-05 harness: controlled verifications, online closed loop, tune freeze, formal run.

Policy logic lives in belief.py / repair.py / kinematics.py; this module simulates the
hidden environment, manages budgets, scores true terminal hits and orchestrates the
tune/formal splits. Truth and scoring are never passed into policy decisions.
"""
import argparse
import time
from pathlib import Path
import numpy as np

from .config import (ROOT, CFG, SIGMA, E0, L0, M0, MU0, J0, PROBES, PROBE_NAMES,
                     IMPULSES, TERM_WALL, TERM_TIME, TOL)
from . import belief as B
from . import repair as R
from . import design as D
from . import kinematics as K
from . import stream as S
from . import detect as DT
from . import world as W
from . import jsonio as IO

STEPS = S.STEPS
WARMUP = S.WARMUP
MU_STABLE = float(K.stop_x(M0, MU0, E0, J0, L0)[0])
Z95 = 1.959963984540054
CAUSES = ('W', 'S', 'O')
FIXED_PROBES = ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate']
SCORE_METHODS = {'mi', 'sep', 'single_task', 'multi_task', 'proposed', 'proposed_l0'}
PROBE_METHODS = (['zero', 'random'] + FIXED_PROBES +
                 ['lowconf', 'mi', 'sep', 'shallow', 'single_task', 'multi_task', 'proposed'])
REPAIR_METHODS = ['frozen', 'reset', 'physics_only', 'camera_only', 'joint', 'mix', 'targeted']
DETECTORS = list(DT.DETECTORS)
LOWCONF_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
BUDGETS = [int(v) for v in CFG['evaluate']['budgets']]
MAIN_BUDGET = int(CFG['evaluate']['budget_main'])
MARGIN = float(CFG['evaluate']['commit_margin'])
_SEQ_CACHE = {}


def _det_for_seq(det_out, i):
    out = {}
    for k in ('p_change', 'p_out', 'alarm', 'commit', 'suspicion', 'z'):
        out[k] = det_out[k][i]
    return out


def seq_cache(seq):
    key = id(seq)
    if key in _SEQ_CACHE:
        return _SEQ_CACHE[key]
    world = seq['world']
    states = seq['states']
    n = STEPS
    true_ok = np.zeros((n, len(IMPULSES)), dtype=bool)
    for t in range(n):
        _, _, ok = world.terminal_true(states[t], IMPULSES, seq['goals'][t],
                                       seq['task_m'][t], seq['task_mu'][t])
        true_ok[t] = np.asarray(ok, dtype=bool).reshape(-1)
    true_stop_x = np.zeros(n)
    actual_ruler_y = np.zeros(n)
    for t in range(n):
        x, _ = world.stop_true(states[t], seq['stop_wall'][t], seq['stop_J'][t])
        true_stop_x[t] = float(x)
        a, s = world.cam_for(states[t])
        actual_ruler_y[t] = a + s * seq['ruler_x'][t] + seq['ruler_eps'][t]
    e_vec = np.concatenate([[E0], R.ONLINE_SPACE.e1])
    hit_e = np.zeros((n, len(e_vec), len(IMPULSES)), dtype=bool)
    for t in range(WARMUP, n):
        x, h = K.forward(seq['task_m'][t], seq['task_mu'][t], e_vec[:, None],
                         IMPULSES[None, :], TERM_WALL, TERM_TIME)
        hit_e[t] = h & (np.abs(x - seq['goals'][t]) <= TOL)
    oracle_action = np.zeros(n, dtype=int)
    oracle_hit = np.zeros(n, dtype=bool)
    for t in range(WARMUP, n):
        ok = true_ok[t]
        if ok.any():
            ids = np.flatnonzero(ok)
            j = int(ids[len(ids) // 2])
        else:
            j = 0
        oracle_action[t] = j
        oracle_hit[t] = bool(ok[j])
    cache = {'true_ok': true_ok, 'true_stop_x': true_stop_x,
             'actual_ruler_y': actual_ruler_y, 'hit_e': hit_e, 'e_vec': e_vec,
             'oracle_action': oracle_action, 'oracle_hit': oracle_hit}
    _SEQ_CACHE[key] = cache
    return cache


def build_trace(seq, det1d, probe_method, budget, lam_star, shallow, lowconf_thr,
                rng, margin=MARGIN):
    """Run the public detector + belief filter and record probe choices (causal)."""
    filt = B.OnlineFilter(R.ONLINE_SPACE)
    random_times = set()
    if probe_method == 'random' and budget > 0:
        k = min(budget, STEPS - WARMUP)
        random_times = set(int(v) for v in rng.choice(np.arange(WARMUP, STEPS), size=k,
                                                      replace=False))
    trace = []
    remaining = int(budget)
    probes = 0
    cost = 0.0
    for t in range(STEPS):
        p_prev = R.posterior_from_filter(filt).copy()
        y = float(seq['readings'][t])
        state = seq['states'][t]
        filt.step_regular(y)
        p_reg = R.posterior_from_filter(filt).copy()
        alarm = bool(det1d['alarm'][t])
        susp = bool(det1d['suspicion'][t])
        eligible = bool(t >= WARMUP and remaining > 0 and (alarm or susp))
        probe = 'skip'
        z = None
        p_final = p_reg
        scores = None
        if eligible:
            if probe_method == 'zero':
                probe = 'skip'
            elif probe_method == 'shallow':
                probe = R.choose_probe_shallow(y, L0, shallow)
            elif probe_method == 'random':
                if t in random_times:
                    probe = FIXED_PROBES[int(rng.integers(0, len(FIXED_PROBES)))]
            else:
                if probe_method in SCORE_METHODS:
                    scores = B.probe_scores(R.ONLINE_SPACE, R.ONLINE_TABLES, p_reg,
                                            [lam_star], z_count=int(CFG['design']['z_grid']))
                probe = R.choose_probe_online(probe_method, p_reg, scores, lam_star, 0,
                                              shallow, conf_threshold=lowconf_thr,
                                              rng=rng, random_times=random_times, t=t)
            if probe != 'skip':
                pidx = PROBE_NAMES.index(probe)
                z = float(seq['probe_means'][state][probe] + seq['probe_noise'][t, pidx])
                filt.step_probe(probe, z)
                p_final = R.posterior_from_filter(filt).copy()
                remaining -= 1
                probes += 1
                cost += B.probe_cost(probe, L0)
        probe_signal = False
        if probe != 'skip' and z is not None:
            stable_mean = float(R.ONLINE_SPACE.means[probe][2, 0])
            probe_signal = bool(abs(z - stable_mean) / SIGMA > CFG['detect']['suspicion_z'])
        dec = None
        if t >= WARMUP:
            dec = R.rule_decision(p_final, R.ONLINE_TABLES, lam_star, margin=margin,
                                  probe_taken=(probe != 'skip'),
                                  p_change=float(det1d['p_change'][t]),
                                  p_out=float(det1d['p_out'][t]),
                                  probe_signal=probe_signal)
        trace.append({
            'step': t, 'y': y, 'state': state,
            'det': {'p_change': float(det1d['p_change'][t]),
                    'p_out': float(det1d['p_out'][t]),
                    'alarm': alarm, 'commit': bool(det1d['commit'][t]),
                    'suspicion': susp, 'z': float(det1d['z'][t])},
            'eligible': eligible, 'probe': probe, 'probe_reading': z,
            'probe_signal': probe_signal,
            'p_prev': p_prev, 'p_reg': p_reg, 'p_final': p_final, 'dec': dec,
        })
    return {'steps': trace, 'probe_count': probes, 'cost': float(cost),
            'remaining': remaining, 'random_times': sorted(random_times)}


def build_traces(seqs, det_params, detector, probe_method, budget, lam_star, shallow,
                 lowconf_thr, seed, method_code=0, forced_events=False):
    readings = np.array([s['readings'] for s in seqs])
    if not forced_events:
        det_out = DT.run_detector(detector, det_params[detector], readings)
    else:
        n = len(seqs)
        det_out = {'p_change': np.zeros((n, STEPS)), 'p_out': np.zeros((n, STEPS)),
                   'alarm': np.zeros((n, STEPS), dtype=bool),
                   'commit': np.zeros((n, STEPS), dtype=bool),
                   'suspicion': np.zeros((n, STEPS), dtype=bool),
                   'z': (readings - MU_STABLE) / SIGMA}
        for i, s in enumerate(seqs):
            for e in s['events']:
                if e['type'] in ('onset', 'recovery'):
                    t = e['step']
                    det_out['alarm'][i, t] = True
                    det_out['suspicion'][i, t] = True
                    det_out['p_change'][i, t] = 1.0
                    det_out['commit'][i, t] = True
    traces = []
    for i, s in enumerate(seqs):
        det1d = _det_for_seq(det_out, i)
        rng = np.random.default_rng(np.random.SeedSequence(
            seed, spawn_key=(i, 2, int(method_code), int(budget))))
        traces.append(build_trace(s, det1d, probe_method, budget, lam_star, shallow,
                                  lowconf_thr, rng))
    return det_out, traces


def apply_repair_trace(trace, seq, repair_method, lam_star, margin=MARGIN):
    """Apply a repair policy to a recorded trace and score every step on the hidden world."""
    cache = seq_cache(seq)
    model = R.default_model()
    version = 0
    versions = [{'version': 0, 'step': -1, 'method': repair_method, 'rule': 'initial',
                 'params': R.model_params(model), 'shadow_version': -1}]
    rows = []
    for t in range(STEPS):
        tr = trace['steps'][t]
        state = tr['state']
        y = tr['y']
        shadow = dict(model)
        committed = False
        rule = 'keep'
        dec = tr['dec']
        if t >= WARMUP:
            res = R.decide_repair(repair_method, tr['p_final'], R.ONLINE_TABLES, model,
                                  lam_star, tr['probe'] != 'skip',
                                  tr['det']['p_change'], tr['det']['p_out'],
                                  tr['det']['alarm'], y, version + 1,
                                  margin=margin, dec=dec)
            if res['committed']:
                version += 1
                model = dict(res['model'])
                model['version'] = version
                committed = True
                rule = res['rule']
                versions.append({
                    'version': version, 'step': t, 'method': repair_method, 'rule': rule,
                    'params': R.model_params(model), 'shadow_version': shadow['version'],
                    'ph': [float(v) for v in tr['p_final'].sum(1)],
                    'conf': float(tr['p_final'].sum(1).max()),
                    'improvement': float(dec['improvement']) if dec else None,
                    'probe': tr['probe'], 'probe_reading': tr['probe_reading'],
                    'y_regular': float(y), 'p_change': tr['det']['p_change'],
                    'p_out': tr['det']['p_out'], 'alarm': bool(tr['det']['alarm']),
                })
        ph = tr['p_final'].sum(1)
        goal = float(seq['goals'][t])
        m_t = float(seq['task_m'][t])
        mu_t = float(seq['task_mu'][t])
        j_old, _ = R.plan_action(shadow, goal, m_t, mu_t)
        j_new, _ = R.plan_action(model, goal, m_t, mu_t)
        hit_old = bool(cache['true_ok'][t][j_old])
        hit_new = bool(cache['true_ok'][t][j_new])
        rescued = bool((not hit_old) and hit_new)
        harmed = bool(hit_old and (not hit_new))
        p_prev = tr['p_prev']
        pWk = p_prev[0]
        pS = p_prev[1].sum()
        pN = p_prev[2].sum()
        ok_e = cache['hit_e'][t][:, j_old]
        old_hit_prob = float(pN * ok_e[0] + pS * ok_e[0] + pWk @ ok_e[1:])
        rx = float(seq['ruler_x'][t])
        pred_y_old = R.predict_ruler(shadow, rx)
        pred_y_new = R.predict_ruler(model, rx)
        actual_y = float(cache['actual_ruler_y'][t])
        err2_old = abs(pred_y_old - actual_y)
        err2_new = abs(pred_y_new - actual_y)
        wall = float(seq['stop_wall'][t])
        j_stop = float(seq['stop_J'][t])
        true_stop = float(cache['true_stop_x'][t])
        pred_x_old = R.predict_stop(shadow, wall, j_stop)
        pred_x_new = R.predict_stop(model, wall, j_stop)
        err3_old = abs(pred_x_old - true_stop)
        err3_new = abs(pred_x_new - true_stop)
        cost_t = B.probe_cost(tr['probe'], L0) if tr['probe'] != 'skip' else 0.0
        row = {
            'seq': int(seq['idx']), 'step': t, 'group': seq['group'], 'stress': seq['stress'],
            'scored': bool(t >= WARMUP), 'state': state, 'glitch': bool(seq['glitch'][t]),
            'y': float(y), 'pred': [MU_STABLE, float(SIGMA), MU_STABLE - Z95 * SIGMA,
                                    MU_STABLE + Z95 * SIGMA],
            'pred_model': R.predict_reading(shadow, L0, J0),
            'z': tr['det']['z'], 'p_change': tr['det']['p_change'],
            'p_out': tr['det']['p_out'], 'alarm': tr['det']['alarm'],
            'suspicion': tr['det']['suspicion'],
            'probe': tr['probe'], 'probe_reading': tr['probe_reading'],
            'posterior': [float(v) for v in ph], 'conf': float(ph.max()),
            'undecided': bool(dec['undecided']) if dec is not None else False,
            'shadow': {'pW': shadow['pW'], 'eW': shadow['eW'], 'a': shadow['a'],
                       's': shadow['s'], 'version': shadow['version']},
            'rule': rule, 'committed': committed, 'version': model['version'],
            'model': R.model_params(model),
            'old_action': int(j_old), 'new_action': int(j_new),
            'hit_old': hit_old, 'hit_new': hit_new, 'rescued': rescued, 'harmed': harmed,
            'err2_old': float(err2_old), 'err2_new': float(err2_new),
            'err3_old': float(err3_old), 'err3_new': float(err3_new),
            'old_hit_prob': old_hit_prob, 'cost': float(cost_t),
        }
        rows.append(row)
    stats = summarize_seq(rows, seq, versions, trace)
    return {'rows': rows, 'versions': versions, 'stats': stats}


def summarize_seq(rows, seq, versions, trace):
    scored = [r for r in rows if r['scored']]
    n = len(scored)
    by_state = {}
    for st in ('N', 'W', 'S'):
        rr = [r for r in scored if r['state'] == st]
        by_state[st] = {'n': len(rr), 'hit': float(np.mean([r['hit_new'] for r in rr])) if rr else None,
                        'hit_old': float(np.mean([r['hit_old'] for r in rr])) if rr else None}
    stable = [r for r in scored if r['state'] == 'N' and not r['glitch']]
    high = [r for r in scored if r['old_hit_prob'] >= 0.80]
    by_step = {r['step']: r for r in rows}
    glitch_steps = [e['step'] for e in seq['events'] if e['type'] == 'glitch']
    glitch_commits = 0
    for tg in glitch_steps:
        if any(by_step[t]['committed'] and by_step[t]['rule'] != 'keep'
               for t in range(tg, min(tg + 3, STEPS))):
            glitch_commits += 1
    probe_count = int(trace['probe_count'])
    moves = 0
    cals = 0
    impulse_sum = 0.0
    for tr in trace['steps']:
        p = tr['probe']
        if p == 'skip':
            continue
        spec = PROBES[p]
        if spec['type'] == 'static':
            cals += 1
        else:
            impulse_sum += float(spec['J'])
            wall = L0 if spec['wall'] == 'L0' else float(spec['wall'])
            if abs(wall - L0) > 0:
                moves += 1
    stats = {
        'seq': int(seq['idx']), 'group': seq['group'], 'stress': seq['stress'],
        'n_scored': n,
        'hit': float(np.mean([r['hit_new'] for r in scored])) if n else 0.0,
        'hit_old': float(np.mean([r['hit_old'] for r in scored])) if n else 0.0,
        'rescued': float(np.mean([r['rescued'] for r in scored])) if n else 0.0,
        'harmed': float(np.mean([r['harmed'] for r in scored])) if n else 0.0,
        'stable_n': len(stable),
        'stable_hit': float(np.mean([r['hit_new'] for r in stable])) if stable else None,
        'stable_hit_old': float(np.mean([r['hit_old'] for r in stable])) if stable else None,
        'stable_commits': int(sum(1 for r in stable if r['committed'] and r['rule'] != 'keep')),
        'commits': int(sum(1 for r in scored if r['committed'])),
        'n_glitches': len(glitch_steps), 'glitch_commits': int(glitch_commits),
        'undecided': int(sum(1 for r in scored if r['undecided'])),
        'decided_n': n,
        'err2_old_sum': float(sum(r['err2_old'] for r in scored)),
        'err2_new_sum': float(sum(r['err2_new'] for r in scored)),
        'err3_old_sum': float(sum(r['err3_old'] for r in scored)),
        'err3_new_sum': float(sum(r['err3_new'] for r in scored)),
        'err2_imp': int(sum(1 for r in scored if r['err2_new'] < r['err2_old'] - 1e-9)),
        'err2_wor': int(sum(1 for r in scored if r['err2_new'] > r['err2_old'] + 1e-9)),
        'err3_imp': int(sum(1 for r in scored if r['err3_new'] < r['err3_old'] - 1e-9)),
        'err3_wor': int(sum(1 for r in scored if r['err3_new'] > r['err3_old'] + 1e-9)),
        'high_n': len(high),
        'high_hit': float(np.mean([r['hit_new'] for r in high])) if high else None,
        'high_hit_old': float(np.mean([r['hit_old'] for r in high])) if high else None,
        'high_rescued': int(sum(1 for r in high if r['rescued'])),
        'high_harmed': int(sum(1 for r in high if r['harmed'])),
        'by_state': by_state,
        'probe_count': probe_count,
        'cost': float(trace['cost']),
        'move_count': int(moves), 'cal_count': int(cals), 'impulse_sum': float(impulse_sum),
        'version_count': len(versions) - 1,
        'oracle_hit': float(np.mean([seq_cache(seq)['oracle_hit'][r['step']] for r in scored]))
        if n else 0.0,
    }
    return stats


def mean_of(ss, key):
    vals = [s[key] for s in ss if s[key] is not None]
    return float(np.mean(vals)) if vals else None


def aggregate(seq_stats):
    """Aggregate per-sequence summaries: each sequence contributes equally to hit rates."""
    n = len(seq_stats)
    if n == 0:
        return {}

    def mean(key):
        return mean_of(seq_stats, key)

    def total(key):
        return float(sum(s[key] for s in seq_stats))

    by_group = {}
    for g in sorted(set(s['group'] for s in seq_stats)):
        ss = [s for s in seq_stats if s['group'] == g]
        by_group[g] = {
            'n_sequences': len(ss), 'hit': mean_of(ss, 'hit'), 'hit_old': mean_of(ss, 'hit_old'),
            'rescued': mean_of(ss, 'rescued'), 'harmed': mean_of(ss, 'harmed'),
            'stable_hit': mean_of(ss, 'stable_hit'), 'stable_hit_old': mean_of(ss, 'stable_hit_old'),
            'probe_count_mean': mean_of(ss, 'probe_count'), 'cost_mean': mean_of(ss, 'cost'),
            'stable_commits': int(sum(s['stable_commits'] for s in ss)),
            'stable_n': int(sum(s['stable_n'] for s in ss)),
        }
    by_state = {}
    for st in ('N', 'W', 'S'):
        nn = sum(s['by_state'][st]['n'] for s in seq_stats)
        if nn:
            hits = sum((s['by_state'][st]['hit'] or 0.0) * s['by_state'][st]['n'] for s in seq_stats)
            hits_old = sum((s['by_state'][st]['hit_old'] or 0.0) * s['by_state'][st]['n'] for s in seq_stats)
            by_state[st] = {'n_steps': int(nn), 'hit': hits / nn, 'hit_old': hits_old / nn}
        else:
            by_state[st] = {'n_steps': 0, 'hit': None, 'hit_old': None}
    high_n = int(total('high_n'))
    stable_n = int(total('stable_n'))
    glitches = int(total('n_glitches'))
    decided_n = int(total('decided_n'))
    err_n = max(decided_n, 1)
    return {
        'n_sequences': n,
        'hit': mean('hit'), 'hit_old': mean('hit_old'),
        'rescued': mean('rescued'), 'harmed': mean('harmed'),
        'stable_hit': mean('stable_hit'), 'stable_hit_old': mean('stable_hit_old'),
        'stable_n': stable_n,
        'stable_commits': int(total('stable_commits')),
        'stable_commits_per100': 100.0 * total('stable_commits') / max(stable_n, 1),
        'commits_total': int(total('commits')),
        'commits_per_seq': total('commits') / n,
        'glitch_wrong_write_rate': (total('glitch_commits') / glitches) if glitches else None,
        'n_glitches': glitches,
        'undecided_rate': total('undecided') / max(decided_n, 1),
        'err2_mae': total('err2_new_sum') / err_n,
        'err2_mae_old': total('err2_old_sum') / err_n,
        'err3_mae': total('err3_new_sum') / err_n,
        'err3_mae_old': total('err3_old_sum') / err_n,
        'err2_improved_rate': total('err2_imp') / err_n,
        'err2_worsened_rate': total('err2_wor') / err_n,
        'err3_improved_rate': total('err3_imp') / err_n,
        'err3_worsened_rate': total('err3_wor') / err_n,
        'high_n': high_n,
        'high_hit': (sum((s['high_hit'] or 0.0) * s['high_n'] for s in seq_stats) / high_n) if high_n else None,
        'high_hit_old': (sum((s['high_hit_old'] or 0.0) * s['high_n'] for s in seq_stats) / high_n) if high_n else None,
        'high_rescued': int(total('high_rescued')),
        'high_harmed': int(total('high_harmed')),
        'probe_count_mean': mean('probe_count'),
        'probe_total': int(total('probe_count')),
        'cost_mean': mean('cost'),
        'cost_total': total('cost'),
        'move_count_mean': mean('move_count'),
        'cal_count_mean': mean('cal_count'),
        'mean_impulse': total('impulse_sum') / max(int(total('probe_count')), 1),
        'version_count_mean': mean('version_count'),
        'oracle_hit': mean('oracle_hit'),
        'by_group': by_group,
        'by_state': by_state,
    }


def evaluate_traces(seqs, traces, repair_method, lam_star, collect_details=False,
                    collect_actions=False, run_id=None):
    stats_list = []
    seq_hits, seq_hits_old = [], []
    details = {'rows': [], 'versions': []} if collect_details else None
    actions = [] if collect_actions else None
    for s, trace in zip(seqs, traces):
        res = apply_repair_trace(trace, s, repair_method, lam_star)
        stats_list.append(res['stats'])
        seq_hits.append(res['stats']['hit'])
        seq_hits_old.append(res['stats']['hit_old'])
        if details is not None:
            details['rows'].extend(res['rows'])
            details['versions'].extend([dict(v, seq=int(s['idx'])) for v in res['versions']])
        if actions is not None:
            for r in res['rows']:
                if r['scored']:
                    actions.append({'run': run_id, 'seq': int(s['idx']), 'step': r['step'],
                                    'action': int(r['new_action']), 'probe': r['probe']})
    agg = aggregate(stats_list)
    agg['seq_hits'] = seq_hits
    agg['seq_hits_old'] = seq_hits_old
    agg['seq_groups'] = [s['group'] for s in seqs]
    return {'metrics': agg, 'stats': stats_list, 'details': details, 'actions': actions}


def run_one(seqs, det_params, detector, probe_method, budget, repair_method, lam_star,
            shallow, lowconf_thr, seed, method_code=0, forced_events=False,
            collect_actions=False, run_id=None):
    det_out, traces = build_traces(seqs, det_params, detector, probe_method, budget,
                                   lam_star, shallow, lowconf_thr, seed, method_code,
                                   forced_events)
    ev = evaluate_traces(seqs, traces, repair_method, lam_star,
                         collect_actions=collect_actions, run_id=run_id)
    ev['det_out'] = det_out
    return ev


def paired_bootstrap(seq_hits_a, seq_hits_b, groups, n_boot=5000, seed=85108):
    """Stratified paired bootstrap over sequences within the four groups."""
    a = np.asarray(seq_hits_a, dtype=float)
    b = np.asarray(seq_hits_b, dtype=float)
    groups = np.asarray(groups)
    uniq = sorted(set(groups.tolist()))
    idx_by_g = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        picks = [rng.choice(ids, size=len(ids), replace=True) for ids in idx_by_g]
        sel = np.concatenate(picks)
        diffs[k] = np.mean(a[sel] - b[sel])
    return {'diff': float(np.mean(a - b)), 'boot_mean': float(diffs.mean()),
            'lo': float(np.percentile(diffs, 2.5)), 'hi': float(np.percentile(diffs, 97.5)),
            'n_boot': int(n_boot)}


def _clean_metrics(m):
    return {k: v for k, v in m.items() if k != 'cumulative_alarms_mean'}


def suffix(tag):
    return '' if tag in ('dev', 'formal') else '_' + tag


def _online_suite(seqs, det_params, main_detector, lam_star, shallow, lowconf_thr,
                  probe_methods, repair_methods, detector_names, budgets,
                  seed, write_details=False, write_dir=None, tag='', collect_actions=False,
                  run_prefix=''):
    out = {'probe_methods': {}, 'repair_methods': {}, 'detectors': {},
           'budgets': {}, 'oracle': {}}
    actions_all = []
    main_run_id = run_prefix + 'probe:proposed'
    _, traces_main = build_traces(seqs, det_params, main_detector, 'proposed',
                                  MAIN_BUDGET, lam_star, shallow, lowconf_thr, seed, 0)
    main_ev = evaluate_traces(seqs, traces_main, 'targeted', lam_star,
                              collect_details=write_details,
                              collect_actions=collect_actions, run_id=main_run_id)
    if collect_actions:
        actions_all.extend(main_ev['actions'])
    if write_details and write_dir is not None and main_ev['details'] is not None:
        IO.dump_jsonl(Path(write_dir) / f'holdout{suffix(tag)}.jsonl', main_ev['details']['rows'])
        IO.dump_jsonl(Path(write_dir) / f'versions{suffix(tag)}.jsonl', main_ev['details']['versions'])
    out['probe_methods']['proposed'] = main_ev['metrics']
    out['repair_methods']['targeted'] = main_ev['metrics']
    out['detectors'][main_detector] = main_ev['metrics']
    out['budgets'][str(MAIN_BUDGET)] = main_ev['metrics']
    # probe methods
    for mi, pm in enumerate(probe_methods):
        if pm == 'proposed':
            continue
        ev = run_one(seqs, det_params, main_detector, pm, MAIN_BUDGET, 'targeted',
                     lam_star, shallow, lowconf_thr, seed, method_code=mi,
                     collect_actions=collect_actions,
                     run_id=run_prefix + f'probe:{pm}')
        out['probe_methods'][pm] = ev['metrics']
        if collect_actions:
            actions_all.extend(ev['actions'])
    # repair methods reuse the proposed trace (identical readings)
    for rm in repair_methods:
        if rm == 'targeted':
            continue
        ev = evaluate_traces(seqs, traces_main, rm, lam_star,
                             collect_actions=collect_actions,
                             run_id=run_prefix + f'repair:{rm}')
        out['repair_methods'][rm] = ev['metrics']
        if collect_actions:
            actions_all.extend(ev['actions'])
    # detectors
    for dn in detector_names:
        if dn == main_detector:
            continue
        ev = run_one(seqs, det_params, dn, 'proposed', MAIN_BUDGET, 'targeted',
                     lam_star, shallow, lowconf_thr, seed, method_code=0,
                     collect_actions=collect_actions, run_id=run_prefix + f'det:{dn}')
        out['detectors'][dn] = ev['metrics']
        if collect_actions:
            actions_all.extend(ev['actions'])
    # budgets
    for b in budgets:
        if b == MAIN_BUDGET:
            continue
        ev = run_one(seqs, det_params, main_detector, 'proposed', b, 'targeted',
                     lam_star, shallow, lowconf_thr, seed, method_code=0,
                     collect_actions=collect_actions, run_id=run_prefix + f'budget:{b}')
        out['budgets'][str(b)] = ev['metrics']
        if collect_actions:
            actions_all.extend(ev['actions'])
    # oracle forced anomaly timing
    ev = run_one(seqs, det_params, main_detector, 'proposed', MAIN_BUDGET, 'targeted',
                 lam_star, shallow, lowconf_thr, seed, method_code=0, forced_events=True,
                 collect_actions=collect_actions, run_id=run_prefix + 'oracle:forced_timing')
    out['oracle']['forced_timing'] = ev['metrics']
    if collect_actions:
        actions_all.extend(ev['actions'])
    hits = [float(np.mean([seq_cache(s)['oracle_hit'][t] for t in range(WARMUP, STEPS)]))
            for s in seqs]
    out['oracle']['known_truth_hit'] = float(np.mean(hits))
    return out, actions_all


def select_main_detector(det_chosen):
    rows = list(det_chosen.items())
    feasible = [(n, v) for n, v in rows if v['feasible']]
    if feasible:
        best = max(feasible, key=lambda kv: (kv[1]['tune_recall3'], -kv[1]['tune_far_per100'],
                                             -kv[1]['tune_glitch_wrong_write_rate']))
    else:
        best = min(rows, key=lambda kv: (kv[1]['tune_far_per100'], -kv[1]['tune_recall3']))
    return best[0]


def _tune_lowconf(seqs, det_params, main_detector, lam_star, shallow, seed):
    rows = []
    for thr in LOWCONF_GRID:
        ev = run_one(seqs, det_params, main_detector, 'lowconf', MAIN_BUDGET, 'targeted',
                     lam_star, shallow, thr, seed, method_code=0)
        m = ev['metrics']
        rows.append({'threshold': float(thr), 'hit': m['hit'], 'cost_mean': m['cost_mean'],
                     'probe_count_mean': m['probe_count_mean']})
    best = max(rows, key=lambda r: (r['hit'], -r['cost_mean']))
    return best['threshold'], rows


def _select_baseline(probe_metrics):
    cands = [(name, m) for name, m in probe_metrics.items()
             if name not in ('proposed', 'proposed_l0')]
    best = max(cands, key=lambda kv: (kv[1]['hit'], -kv[1]['cost_mean'], kv[0]))
    return best[0]


def _file_digest_map(R_dir, names):
    out = {}
    for n in names:
        p = Path(R_dir) / n
        if p.is_file():
            out[n] = W.sha(p)
    return out


def _code_digests():
    out = {}
    for p in sorted((ROOT / 'hw05').glob('*')):
        if p.is_file() and p.suffix in ('.py', '.json'):
            out[p.name] = W.sha(p)
    return out


def run_tune(R):
    R = Path(R)
    t0 = time.time()
    det_metrics, det_params, det_chosen = DT.cli('tune', R)
    main_detector = select_main_detector(det_chosen)
    design_res = D.run_split('tune', R)
    lam_star = float(design_res['lam_star'])
    shallow = design_res['shallow']
    grid_check = design_res['summary']['grid_check']
    seqs = S.make_split(CFG['seeds']['online']['tune'], CFG['counts']['online']['tune'])
    lowconf_thr, lowconf_rows = _tune_lowconf(seqs, det_params, main_detector,
                                              lam_star, shallow,
                                              CFG['seeds']['online']['tune'])
    suite, _ = _online_suite(seqs, det_params, main_detector, lam_star, shallow,
                             lowconf_thr, PROBE_METHODS, REPAIR_METHODS, DETECTORS,
                             BUDGETS, CFG['seeds']['online']['tune'],
                             write_details=True, write_dir=R, tag='tune')
    baseline = _select_baseline(suite['probe_methods'])
    transfer_tune = {
        'split': 'tune', 'seed_online': CFG['seeds']['online']['tune'],
        'seed_controlled': CFG['seeds']['controlled']['tune'],
        'n_sequences': len(seqs), 'n_triples': CFG['counts']['controlled']['tune'],
        'main_detector': main_detector, 'detector_params': det_params,
        'lam_star': lam_star, 'shallow': shallow, 'lowconf_threshold': lowconf_thr,
        'lowconf_tuning': lowconf_rows, 'grid_check': grid_check,
        'baseline_selected': baseline,
        'baseline_metrics': suite['probe_methods'][baseline],
        'online': suite, 'controlled': design_res['summary'],
        'detection': {k: _clean_metrics(v) for k, v in det_metrics.items()},
        'elapsed_sec': time.time() - t0,
    }
    IO.dump(R / 'transfer_tune.json', transfer_tune)
    freeze_files = ['env.json', 'audit.json', 'detection.json', 'detection_tune.json',
                    'diagnosis_tune.json', 'transfer_tune.json',
                    'probes_tune.jsonl', 'scoring_tune.jsonl',
                    'holdout_tune.jsonl', 'versions_tune.jsonl']
    frozen = {
        'protocol_version': CFG['version'],
        'protocol_sha256': W.sha(ROOT / 'hw05/protocol.json'),
        'code_sha256': _code_digests(),
        'seeds': CFG['seeds'], 'counts': CFG['counts'],
        'detect': {
            'params': det_params,
            'chosen': {k: {kk: vv for kk, vv in v.items() if kk != 'grid'}
                       for k, v in det_chosen.items()},
            'main_detector': main_detector,
            'tune_metrics': {k: _clean_metrics(m) for k, m in det_metrics.items()},
        },
        'design': {'lam_star': lam_star, 'shallow': shallow, 'grid_check': grid_check,
                   'cost': CFG['design']['cost'], 'penalties': CFG['design']['penalties']},
        'online': {
            'main_detector': main_detector, 'lam_star': lam_star, 'shallow': shallow,
            'lowconf_threshold': lowconf_thr, 'budget_main': MAIN_BUDGET,
            'budgets': BUDGETS, 'commit_margin': MARGIN, 'baseline': baseline,
            'tune_metrics': suite,
        },
        'file_digests': _file_digest_map(R, freeze_files),
        'frozen_at_elapsed_sec': time.time() - t0,
    }
    IO.dump(R / 'frozen.json', frozen)
    return {'transfer': transfer_tune, 'frozen': frozen}


def run_formal(R):
    R = Path(R)
    t0 = time.time()
    frozen = IO.read_json(R / 'frozen.json')
    if W.sha(ROOT / 'hw05/protocol.json') != frozen['protocol_sha256']:
        raise RuntimeError('protocol changed after freeze')
    for name in ('transfer.json', 'holdout.jsonl', 'versions.jsonl'):
        if (R / name).exists():
            raise RuntimeError('formal output exists: ' + name)
    design_res = D.run_split('formal', R, frozen=frozen)
    lam_star = float(frozen['design']['lam_star'])
    shallow = frozen['design']['shallow']
    lowconf_thr = float(frozen['online']['lowconf_threshold'])
    main_detector = frozen['detect']['main_detector']
    det_params = frozen['detect']['params']
    baseline = frozen['online']['baseline']
    det_formal_metrics, _ = DT.cli('formal', R, frozen=frozen)
    det_stress_metrics, _ = DT.cli('stress', R, frozen=frozen)
    seqs = S.make_split(CFG['seeds']['online']['formal'], CFG['counts']['online']['formal'])
    probe_methods = ['proposed', baseline]
    suite, actions_all = _online_suite(
        seqs, det_params, main_detector, lam_star, shallow, lowconf_thr, probe_methods,
        REPAIR_METHODS, DETECTORS, BUDGETS, CFG['seeds']['online']['formal'],
        write_details=True, write_dir=R, tag='formal', collect_actions=True)
    cand = suite['probe_methods']['proposed']
    base = suite['probe_methods'][baseline]
    boot = paired_bootstrap(cand['seq_hits'], base['seq_hits'], cand['seq_groups'],
                            n_boot=int(CFG['evaluate']['primary']['bootstrap']),
                            seed=CFG['seeds']['bootstrap'])
    primary_cfg = CFG['evaluate']['primary']
    checks = {
        'delta_ge_min': bool(boot['diff'] >= primary_cfg['min_delta']),
        'ci_lower_gt_zero': bool(boot['lo'] > primary_cfg['ci_lower']),
        'far_le_limit': bool(det_formal_metrics[main_detector]['far_per100'] <=
                             primary_cfg['far_limit_per100']),
        'stable_drop_ok': bool((base['stable_hit'] - cand['stable_hit']) <=
                               primary_cfg['stable_drop_limit']),
    }
    primary = {
        'candidate': 'proposed', 'baseline': baseline,
        'metric': 'mean true terminal hit rate over 68 post-warmup steps per sequence',
        'diff': boot['diff'], 'ci95': [boot['lo'], boot['hi']], 'bootstrap': boot,
        'candidate_hit': cand['hit'], 'baseline_hit': base['hit'],
        'candidate_cost_mean': cand['cost_mean'], 'baseline_cost_mean': base['cost_mean'],
        'candidate_probe_mean': cand['probe_count_mean'],
        'baseline_probe_mean': base['probe_count_mean'],
        'checks': checks, 'passed': bool(all(checks.values())),
        'thresholds': primary_cfg,
    }
    stress_results = {}
    for g in CFG['stress']['groups']:
        sseqs = S.make_split(CFG['seeds']['stress'], CFG['counts']['stress'], stress=g)
        r_prop = run_one(sseqs, det_params, main_detector, 'proposed', MAIN_BUDGET,
                         'targeted', lam_star, shallow, lowconf_thr, CFG['seeds']['stress'],
                         method_code=0, collect_actions=True,
                         run_id=f'stress:{g}:proposed')
        r_base = run_one(sseqs, det_params, main_detector, baseline, MAIN_BUDGET,
                         'targeted', lam_star, shallow, lowconf_thr, CFG['seeds']['stress'],
                         method_code=1, collect_actions=True,
                         run_id=f'stress:{g}:baseline')
        actions_all.extend(r_prop['actions'])
        actions_all.extend(r_base['actions'])
        stress_results[g] = {
            'proposed': r_prop['metrics'], 'baseline': r_base['metrics'],
            'detection': {k: _clean_metrics(m) for k, m in det_stress_metrics.items()},
            'detection_by_group': None,
        }
    if (R / 'detection_stress_groups.json').exists():
        dg = IO.read_json(R / 'detection_stress_groups.json')
        for g, v in dg['groups'].items():
            if g in stress_results:
                stress_results[g]['detection_by_group'] = {
                    k: _clean_metrics(m) for k, m in v.items()}
    IO.dump_jsonl(R / 'actions.jsonl', actions_all)
    transfer = {
        'split': 'formal', 'seed_online': CFG['seeds']['online']['formal'],
        'seed_controlled': CFG['seeds']['controlled']['formal'],
        'n_sequences': len(seqs), 'n_triples': CFG['counts']['controlled']['formal'],
        'frozen_digest': W.sha(R / 'frozen.json'),
        'main_detector': main_detector, 'baseline': baseline,
        'lam_star': lam_star, 'shallow': shallow, 'lowconf_threshold': lowconf_thr,
        'primary': primary, 'online': suite, 'controlled': design_res['summary'],
        'detection': {k: _clean_metrics(v) for k, v in det_formal_metrics.items()},
        'stress': stress_results, 'elapsed_sec': time.time() - t0,
    }
    IO.dump(R / 'transfer.json', transfer)
    return {'transfer': transfer, 'primary': primary}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', required=True, choices=['tune', 'formal'])
    args = ap.parse_args()
    run_dir = Path(args.run)
    if args.split == 'tune':
        res = run_tune(run_dir)
        tr = res['transfer']
        print('tune written to', run_dir, 'baseline=', tr['baseline_selected'],
              'lam=', tr['lam_star'], 'lowconf=', tr['lowconf_threshold'],
              'elapsed=%.1fs' % tr['elapsed_sec'])
        print('  baseline hit=%.4f cost=%.4f' % (tr['baseline_metrics']['hit'],
                                                 tr['baseline_metrics']['cost_mean']))
        print('  proposed hit=%.4f cost=%.4f' % (tr['online']['probe_methods']['proposed']['hit'],
                                                 tr['online']['probe_methods']['proposed']['cost_mean']))
        print('  main detector', tr['main_detector'], 'far=%.2f recall=%.3f' % (
            tr['detection'][tr['main_detector']]['far_per100'],
            tr['detection'][tr['main_detector']]['recall3']))
    else:
        res = run_formal(run_dir)
        p = res['primary']
        print('formal written to', run_dir, 'elapsed=%.1fs' % res['transfer']['elapsed_sec'])
        print('  primary diff=%.4f ci=[%.4f, %.4f] passed=%s baseline=%s' % (
            p['diff'], p['ci95'][0], p['ci95'][1], p['passed'], p['baseline']))
        print('  checks', p['checks'])
