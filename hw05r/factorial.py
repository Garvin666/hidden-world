"""HW-05R / 02 factorial: rollback attribution (2x2) and probe-selection comparison.

Reads the existing run directory results/hw05r_<id> (created by hw05r.audit) and the
read-only source results/hw05_02. Writes only new files into the run directory:
  ablation.json, events.csv, opportunities.csv

Group 1 (2x2): corrector in {targeted, mix} x rollback in {off, on}. All four cells share
the same detector alarm times and the same probe readings (one common trace); a shared
rollback rule reverts to the last stable checkpoint. The default-checkpoint version
replicates HW-05_02; a non-default checkpoint diagnostic is added separately.

Group 2: same long-term corrector, compare farmove / calibrate / retest / shallow / mi /
single_task / multi_task (plus proposed, move_low, move_high, random_gated references)
in two modes: fixed common first-batch legal alarm times and fully online (<=8 probes
per sequence). Probe cost, impulse, wall move distance and calibration count are
reported separately.

Dev split = registered HW-05 dev splits (online 85104 n=16, controlled 85101 n=64).
Old formal sample (online 85106 n=128, controlled 85103 n=512) is run as an explicitly
labelled exploratory diagnostic only; it is not new formal evidence and does not
re-select the original primary comparison.
"""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path
import numpy as np

from . import common as CM
from hw05 import config as C
from hw05 import stream as S
from hw05 import detect as DT
from hw05 import evaluate as E
from hw05 import repair as R
from hw05 import belief as B
from hw05 import design as D
from hw05 import kinematics as K
from hw05 import world as W

CFG = C.CFG
SIG = W.SIGMA
STEPS = S.STEPS
WARMUP = S.WARMUP
MARGIN = float(CFG['evaluate']['commit_margin'])
PROBES = C.PROBES
PROBE_NAMES = list(C.PROBE_NAMES)
FIXED_PROBES = ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate']
CAUSES = ('W', 'S', 'O')
RULES = B.RULES
Z95 = 1.959963984540054
CHECKPOINT_STREAK = 30
FARMOVE_L0_SPLIT = 0.50
N_BOOT = int(CFG['evaluate']['primary']['bootstrap'])
BOOT_SEED = int(CFG['seeds']['bootstrap'])
CHECKPOINT_SEED = 85109

GROUP1_CELLS = ('T_off', 'T_on', 'M_off', 'M_on')
GROUP1_SPEC = {
    'T_off': ('targeted', 'off'),
    'T_on': ('targeted', 'default'),
    'M_off': ('mix', 'off'),
    'M_on': ('mix', 'default'),
}
CHECKPOINT_CELLS = ('T_off', 'T_default', 'T_checkpoint', 'M_off', 'M_default', 'M_checkpoint')
CHECKPOINT_SPEC = {
    'T_off': ('targeted', 'off'),
    'T_default': ('targeted', 'default'),
    'T_checkpoint': ('targeted', 'checkpoint'),
    'M_off': ('mix', 'off'),
    'M_default': ('mix', 'default'),
    'M_checkpoint': ('mix', 'checkpoint'),
}
GROUP2_WALL_MOVES = ['retest', 'move_low', 'move_high', 'farmove']
GROUP2_OPEN = ['calibrate', 'shallow', 'mi', 'single_task', 'multi_task', 'proposed', 'random_gated']
GROUP2_DEV_METHODS = ['retest', 'move_low', 'move_high', 'farmove', 'calibrate', 'shallow',
                      'mi', 'single_task', 'multi_task', 'proposed', 'random_gated']
GROUP2_EXPL_METHODS = ['retest', 'move_low', 'move_high', 'farmove', 'calibrate', 'shallow',
                       'mi', 'single_task', 'multi_task', 'proposed']
CONTROLLED_METHODS = ['retest', 'move_low', 'move_high', 'farmove', 'calibrate', 'shallow',
                      'mi', 'single_task', 'multi_task', 'proposed']
GATING_NOTES = {
    'random_gated': ('random and gated: probe times and probes are pre-drawn uniformly, but a draw '
                     'is only executed at steps where the shared detector gate (alarm or suspicion) '
                     'is open; in fixed-opportunity mode it is restricted to the fixed opportunity list'),
}


# ------------------------------------------------------------------ hashing helpers

def _fh(x):
    return float(x).hex()


def _arr_hex(a):
    return np.asarray(a, dtype=np.float64).tobytes().hex()


def trace_input_hash(trace):
    """Exact hash of the readings and detector inputs consumed by a repair cell."""
    h = hashlib.sha256()
    for tr in trace['steps']:
        rec = [int(tr['step']), _fh(tr['y']), bool(tr['det']['alarm']),
               bool(tr['det']['suspicion']), _fh(tr['det']['p_change']),
               _fh(tr['det']['p_out']), tr['probe'],
               (None if tr['probe_reading'] is None else _fh(tr['probe_reading']))]
        h.update(json.dumps(rec, separators=(',', ':')).encode())
    return h.hexdigest()


def repair_input_hash(trace):
    """Exact hash of every quantity passed into the repair decision at each step."""
    h = hashlib.sha256()
    for tr in trace['steps']:
        rec = [int(tr['step']), _arr_hex(tr['p_final']), _fh(tr['y']), bool(tr['det']['alarm']),
               bool(tr['det']['suspicion']), _fh(tr['det']['p_change']),
               _fh(tr['det']['p_out']), tr['probe'], bool(tr['probe_signal']),
               (None if tr['probe_reading'] is None else _fh(tr['probe_reading']))]
        h.update(json.dumps(rec, separators=(',', ':')).encode())
    return h.hexdigest()


def split_readings_hash(seqs):
    h = hashlib.sha256()
    for s in seqs:
        h.update(np.asarray(s['readings'], dtype=np.float64).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ repair with rollback

def model_class(model):
    """Class of a committed model in the filter's class order (0=W, 1=S, 2=stable N)."""
    pW = float(model['pW'])
    a = float(model['a'])
    s = float(model['s'])
    cam = abs(a) > 0.02 or abs(s - 1.0) > 0.02
    if pW < 0.05 and not cam:
        return 2
    if pW > 0.95 and not cam:
        return 0
    if pW < 0.05 and cam:
        return 1
    return None


def decide_repair_ext(corrector, rollback, p, tables, old_model, lam, probe_taken, p_change,
                      p_out, alarm, y_regular, version, margin, dec, probe_signal,
                      checkpoint, ckpt_class):
    """Shared rollback rule + corrector forward update.

    rollback='off' never reverts; rollback='default' reverts to default_model();
    rollback='checkpoint' reverts to the stored last stable checkpoint (same rule shape:
    expected model loss of target + margin < current loss, target class posterior >= 0.6,
    not undecided).
    """
    p = np.asarray(p, dtype=float)
    if dec is None:
        dec = R.rule_decision(p, tables, lam, margin=margin, probe_taken=probe_taken,
                              p_change=p_change, p_out=p_out, probe_signal=probe_signal)
    out = {'decision': dec, 'model': dict(old_model), 'committed': False, 'rule': 'keep',
           'event_kind': 'none', 'rollback_target': ''}
    ph = p.sum(1)
    target = None
    tclass = None
    if rollback == 'default':
        target = R.default_model()
        tclass = 2
    elif rollback == 'checkpoint':
        if checkpoint is not None:
            target = checkpoint
            tclass = ckpt_class
    elif rollback != 'off':
        raise ValueError(rollback)
    if target is not None and not R.same_model(old_model, target, tol=1e-9):
        cur = R.expected_model_loss(p, tables, old_model)
        keep = R.expected_model_loss(p, tables, target)
        if keep + margin < cur and ph[tclass] >= 0.6 and not dec['undecided']:
            new = dict(target)
            new['version'] = version
            new['rule'] = 'keep'
            out.update(model=new, committed=True, rule='keep', event_kind='rollback',
                       rollback_target=rollback)
            return out
    if corrector == 'targeted':
        if dec['trigger'] and dec['best_idx'] != 0:
            cur = R.expected_model_loss(p, tables, old_model)
            if cur - dec['exp'][dec['best_idx']] > margin:
                new = R.model_for_mapping(p, tables, dec['best_rule'], old_model, version)
                if not R.same_model(new, old_model):
                    out.update(model=new, committed=True, rule=dec['best_rule'],
                               event_kind='forward')
    elif corrector == 'mix':
        if dec['trigger']:
            new = R.model_for_mapping(p, tables, 'mix', old_model, version)
            if not R.same_model(new, old_model):
                out.update(model=new, committed=True, rule='mix', event_kind='forward')
    else:
        raise ValueError(corrector)
    return out


def apply_cell(trace, seq, corrector, rollback, lam, margin=MARGIN):
    """Apply one (corrector, rollback) cell to a recorded trace and score on hidden truth."""
    cache = E.seq_cache(seq)
    model = R.default_model()
    version = 0
    checkpoint = dict(R.default_model())
    ckpt_class = 2
    streak = 0
    promotions = []
    versions = [{'version': 0, 'step': -1, 'method': corrector + '|' + rollback,
                 'rule': 'initial', 'event_kind': 'init', 'params': R.model_params(model),
                 'shadow_version': -1, 'checkpoint_version': 0}]
    rows = []
    for t in range(STEPS):
        tr = trace['steps'][t]
        state = tr['state']
        y = tr['y']
        shadow = dict(model)
        committed = False
        rule = 'keep'
        kind = 'none'
        rtarget = ''
        dec = tr['dec']
        if t >= WARMUP:
            res = decide_repair_ext(corrector, rollback, tr['p_final'], R.ONLINE_TABLES, model,
                                    lam, tr['probe'] != 'skip', tr['det']['p_change'],
                                    tr['det']['p_out'], tr['det']['alarm'], y, version + 1,
                                    margin, dec, tr['probe_signal'], checkpoint, ckpt_class)
            if res['committed']:
                version += 1
                model = dict(res['model'])
                model['version'] = version
                committed = True
                rule = res['rule']
                kind = res['event_kind']
                rtarget = res['rollback_target']
                versions.append({
                    'version': version, 'step': t, 'method': corrector + '|' + rollback,
                    'rule': rule, 'event_kind': kind, 'rollback_target': rtarget,
                    'params': R.model_params(model), 'shadow_version': shadow['version'],
                    'checkpoint_version': version,
                    'ph': [float(v) for v in tr['p_final'].sum(1)],
                    'conf': float(tr['p_final'].sum(1).max()),
                    'improvement': float(dec['improvement']) if dec else None,
                    'probe': tr['probe'], 'probe_reading': tr['probe_reading'],
                    'y_regular': float(y), 'p_change': tr['det']['p_change'],
                    'p_out': tr['det']['p_out'], 'alarm': bool(tr['det']['alarm']),
                })
                streak = 0
            else:
                ph = tr['p_final'].sum(1)
                dom = int(np.argmax(ph))
                mc = model_class(model)
                if (not dec['undecided']) and ph[dom] >= 0.6 and mc is not None and mc == dom:
                    streak += 1
                else:
                    streak = 0
                if rollback == 'checkpoint' and streak >= CHECKPOINT_STREAK:
                    if (not R.same_model(model, checkpoint, tol=1e-9)) or ckpt_class != dom:
                        checkpoint = dict(model)
                        ckpt_class = dom
                        promotions.append({'step': t, 'version': version, 'class': dom,
                                           'params': R.model_params(model)})
                    streak = 0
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
        cost_t = B.probe_cost(tr['probe'], C.L0) if tr['probe'] != 'skip' else 0.0
        row = {
            'seq': int(seq['idx']), 'step': t, 'group': seq['group'], 'stress': seq['stress'],
            'scored': bool(t >= WARMUP), 'state': state, 'glitch': bool(seq['glitch'][t]),
            'y': float(y), 'pred': [E.MU_STABLE, float(SIG), E.MU_STABLE - Z95 * SIG,
                                    E.MU_STABLE + Z95 * SIG],
            'pred_model': R.predict_reading(shadow, C.L0, C.J0),
            'z': tr['det']['z'], 'p_change': tr['det']['p_change'],
            'p_out': tr['det']['p_out'], 'alarm': tr['det']['alarm'],
            'suspicion': tr['det']['suspicion'],
            'probe': tr['probe'], 'probe_reading': tr['probe_reading'],
            'posterior': [float(v) for v in ph], 'conf': float(ph.max()),
            'undecided': bool(dec['undecided']) if dec is not None else False,
            'shadow': {'pW': shadow['pW'], 'eW': shadow['eW'], 'a': shadow['a'],
                       's': shadow['s'], 'version': shadow['version']},
            'rule': rule, 'committed': committed, 'version': model['version'],
            'event_kind': kind, 'rollback_target': rtarget,
            'model': R.model_params(model),
            'old_action': int(j_old), 'new_action': int(j_new),
            'hit_old': hit_old, 'hit_new': hit_new, 'rescued': rescued, 'harmed': harmed,
            'err2_old': float(err2_old), 'err2_new': float(err2_new),
            'err3_old': float(err3_old), 'err3_new': float(err3_new),
            'old_hit_prob': old_hit_prob, 'cost': float(cost_t),
        }
        rows.append(row)
    stats = E.summarize_seq(rows, seq, versions, trace)
    stats['n_rollback'] = int(sum(1 for r in rows if r['scored'] and r['committed']
                                  and r['event_kind'] == 'rollback'))
    stats['n_forward_commit'] = int(sum(1 for r in rows if r['scored'] and r['committed']
                                        and r['event_kind'] == 'forward'))
    stats['rollback_targets'] = dict(collections.Counter(
        r['rollback_target'] for r in rows if r['scored'] and r['event_kind'] == 'rollback'))
    stats['n_promotions'] = len(promotions)
    return {'rows': rows, 'versions': versions, 'stats': stats, 'promotions': promotions}


# ------------------------------------------------------------------ segments and events

def seq_segments(seq):
    """Scored-step segments for event-level failure/loss reporting."""
    states = seq['states']
    glitch = seq['glitch']
    events = seq['events']
    scored_steps = list(range(WARMUP, STEPS))
    segs = []

    def add(name, steps, event_step=None, cause=None):
        steps = [t for t in steps if WARMUP <= t < STEPS]
        if steps:
            segs.append({'type': name, 'steps': steps, 'event_step': event_step, 'cause': cause})

    add('stable_N', [t for t in scored_steps if states[t] == 'N' and not glitch[t]])
    add('glitch', [t for t in scored_steps if glitch[t]])
    onsets = [e for e in events if e['type'] == 'onset']
    recovs = [e for e in events if e['type'] == 'recovery']
    for e in onsets:
        tau = int(e['step'])
        cause = states[tau]
        add('onset_window', list(range(tau, min(tau + 5, STEPS))), tau, cause)
        nxt = min([int(r['step']) for r in recovs if int(r['step']) > tau], default=STEPS)
        add('change_episode', list(range(tau, nxt)), tau, cause)
    for e in recovs:
        tau = int(e['step'])
        cause = states[tau - 1] if tau > 0 else None
        add('recovery_window', list(range(tau, min(tau + 5, STEPS))), tau, cause)
        add('recovery_post_N', [t for t in range(tau, STEPS)
                                if states[t] == 'N' and not glitch[t]], tau, cause)
    if seq.get('group') == 'checkpoint_wall2':
        add('baseline_W', list(range(16, 52)), 12, 'W')
        add('change_W2', list(range(52, 62)), 52, 'W2')
        add('recovery_W', list(range(62, STEPS)), 62, 'W')
    return segs


def segment_rows(analysis, cell, seq, rows, trace):
    out = []
    for seg in seq_segments(seq):
        rr = [rows[t] for t in seg['steps'] if rows[t]['scored']]
        if not rr:
            continue
        steps = [r['step'] for r in rr]
        steps_set = set(steps)
        probes = [_step_res(tr) for tr in trace['steps']
                  if tr['step'] in steps_set and tr['probe'] != 'skip']
        out.append({
            'analysis': analysis, 'cell': cell, 'seq': int(seq['idx']), 'group': seq['group'],
            'event_type': seg['type'], 'event_step': ('' if seg['event_step'] is None else seg['event_step']),
            'cause': ('' if seg['cause'] is None else seg['cause']),
            'seg_start': min(steps), 'seg_end': max(steps), 'n_steps': len(rr),
            'failures': int(sum(1 for r in rr if not r['hit_new'])),
            'hit': float(np.mean([r['hit_new'] for r in rr])),
            'hit_old': float(np.mean([r['hit_old'] for r in rr])),
            'rescued': int(sum(1 for r in rr if r['rescued'])),
            'harmed': int(sum(1 for r in rr if r['harmed'])),
            'mean_err2': float(np.mean([r['err2_new'] for r in rr])),
            'mean_err3': float(np.mean([r['err3_new'] for r in rr])),
            'commits': int(sum(1 for r in rr if r['committed'] and r['event_kind'] == 'forward')),
            'rollbacks': int(sum(1 for r in rr if r['committed'] and r['event_kind'] == 'rollback')),
            'probes': len(probes),
            'cost': float(sum(tr['probe_cost'] for tr in probes)),
            'impulse': float(sum(tr['impulse'] for tr in probes)),
            'move_distance': float(sum(tr['move_distance'] for tr in probes)),
            'cal_count': int(sum(1 for tr in probes if tr['is_cal'])),
        })
    return out


EVENT_FIELDS = ['analysis', 'cell', 'seq', 'group', 'event_type', 'event_step', 'cause',
                'seg_start', 'seg_end', 'n_steps', 'failures', 'hit', 'hit_old', 'rescued',
                'harmed', 'mean_err2', 'mean_err3', 'commits', 'rollbacks', 'probes', 'cost',
                'impulse', 'move_distance', 'cal_count']

OPP_FIELDS = ['scope', 'mode', 'method', 'seq', 'group', 'opp_index', 'step', 'gate_reason',
              'alarm', 'suspicion', 'p_change', 'p_out', 'chosen_probe', 'probe_reading',
              'probe_signal', 'budget_left_after', 'probe_cost', 'impulse', 'wall',
              'move_distance', 'is_cal']


# ------------------------------------------------------------------ probe policies and traces

def choose_probe_method(method, p_reg, y, L0v, lam, shallow, lowconf):
    if method == 'farmove':
        return 'move_high' if L0v < FARMOVE_L0_SPLIT else 'move_low'
    if method in ('retest', 'calibrate', 'move_low', 'move_high'):
        return method
    if method == 'shallow':
        return R.choose_probe_shallow(y, L0v, shallow)
    if method == 'lowconf':
        return 'move_low' if float(p_reg.sum(1).max()) < lowconf else 'skip'
    if method in ('mi', 'single_task', 'multi_task', 'proposed'):
        scores = B.probe_scores(R.ONLINE_SPACE, R.ONLINE_TABLES, p_reg, [lam],
                                z_count=int(CFG['design']['z_grid']))
        return R.choose_probe_online(method, p_reg, scores, lam, 0, shallow,
                                     conf_threshold=lowconf)
    raise ValueError(method)


def build_trace_method(seq, det1d, method, mode, budget, lam, shallow, lowconf, rng,
                       opp_steps=None):
    """Causal trace builder; only the selected probe reading is ever read and used."""
    filt = B.OnlineFilter(R.ONLINE_SPACE)
    trace = []
    remaining = int(budget)
    probes = 0
    cost = 0.0
    random_times = set()
    if method == 'random_gated' and mode == 'online' and budget > 0:
        k = min(budget, STEPS - WARMUP)
        random_times = set(int(v) for v in rng.choice(np.arange(WARMUP, STEPS), size=k,
                                                      replace=False))
    opp_list = list(opp_steps) if (mode == 'fixed' and opp_steps is not None) else []
    opp_map = {int(t): i for i, t in enumerate(opp_list)}
    opp_counter = 0
    for t in range(STEPS):
        p_prev = R.posterior_from_filter(filt).copy()
        y = float(seq['readings'][t])
        state = seq['states'][t]
        filt.step_regular(y)
        p_reg = R.posterior_from_filter(filt).copy()
        alarm = bool(det1d['alarm'][t])
        susp = bool(det1d['suspicion'][t])
        if mode == 'fixed':
            eligible = bool(t in opp_map and remaining > 0)
            gate_reason = 'fixed_opportunity' if t in opp_map else ''
        else:
            eligible = bool(t >= WARMUP and remaining > 0 and (alarm or susp))
            gate_reason = ('alarm+susp' if alarm and susp else 'alarm' if alarm
                           else 'suspicion' if susp else '')
        probe = 'skip'
        z = None
        p_final = p_reg
        opp_index = opp_map.get(t, -1)
        if eligible:
            if mode == 'online':
                opp_index = opp_counter
                opp_counter += 1
            if method == 'random_gated':
                if mode == 'online':
                    if t in random_times:
                        probe = FIXED_PROBES[int(rng.integers(0, len(FIXED_PROBES)))]
                else:
                    probe = FIXED_PROBES[int(rng.integers(0, len(FIXED_PROBES)))]
            else:
                probe = choose_probe_method(method, p_reg, y, C.L0, lam, shallow, lowconf)
            if probe != 'skip':
                pidx = PROBE_NAMES.index(probe)
                z = float(seq['probe_means'][state][probe] + seq['probe_noise'][t, pidx])
                filt.step_probe(probe, z)
                p_final = R.posterior_from_filter(filt).copy()
                remaining -= 1
                probes += 1
                cost += B.probe_cost(probe, C.L0)
        probe_signal = False
        if probe != 'skip' and z is not None:
            stable_mean = float(R.ONLINE_SPACE.means[probe][2, 0])
            probe_signal = bool(abs(z - stable_mean) / SIG > CFG['detect']['suspicion_z'])
        dec = None
        if t >= WARMUP:
            dec = R.rule_decision(p_final, R.ONLINE_TABLES, lam, margin=MARGIN,
                                  probe_taken=(probe != 'skip'),
                                  p_change=float(det1d['p_change'][t]),
                                  p_out=float(det1d['p_out'][t]),
                                  probe_signal=probe_signal)
        if probe == 'skip':
            pcost = 0.0
            imp = 0.0
            wall = None
            mv = 0.0
            is_cal = False
        else:
            spec = PROBES[probe]
            pcost = B.probe_cost(probe, C.L0)
            if spec['type'] == 'static':
                imp = 0.0
                wall = None
                mv = 0.0
                is_cal = True
            else:
                imp = float(spec['J'])
                wall = C.L0 if spec['wall'] == 'L0' else float(spec['wall'])
                mv = abs(wall - C.L0)
                is_cal = False
        trace.append({
            'step': t, 'y': y, 'state': state,
            'det': {'p_change': float(det1d['p_change'][t]),
                    'p_out': float(det1d['p_out'][t]),
                    'alarm': alarm, 'commit': bool(det1d['commit'][t]),
                    'suspicion': susp, 'z': float(det1d['z'][t])},
            'eligible': eligible, 'probe': probe, 'probe_reading': z,
            'probe_signal': probe_signal, 'p_prev': p_prev, 'p_reg': p_reg,
            'p_final': p_final, 'dec': dec,
            'mode': mode, 'opportunity_index': int(opp_index), 'gate_reason': gate_reason,
            'budget_left_after': remaining, 'probe_cost': float(pcost),
            'impulse': imp, 'wall': wall, 'move_distance': float(mv), 'is_cal': bool(is_cal),
        })
    return {'steps': trace, 'probe_count': probes, 'cost': float(cost),
            'remaining': remaining, 'random_times': sorted(random_times), 'mode': mode,
            'method': method}


def opportunity_rows(scope, seq, trace, method, mode):
    rows = []
    for tr in trace['steps']:
        if not tr['eligible']:
            continue
        rows.append({
            'scope': scope, 'mode': mode, 'method': method, 'seq': int(seq['idx']),
            'group': seq['group'], 'opp_index': tr['opportunity_index'], 'step': tr['step'],
            'gate_reason': tr['gate_reason'], 'alarm': bool(tr['det']['alarm']),
            'suspicion': bool(tr['det']['suspicion']),
            'p_change': float(tr['det']['p_change']), 'p_out': float(tr['det']['p_out']),
            'chosen_probe': tr['probe'],
            'probe_reading': ('' if tr['probe_reading'] is None else float(tr['probe_reading'])),
            'probe_signal': bool(tr['probe_signal']),
            'budget_left_after': int(tr['budget_left_after']),
            'probe_cost': float(tr['probe_cost']), 'impulse': float(tr['impulse']),
            'wall': ('' if tr['wall'] is None else float(tr['wall'])),
            'move_distance': float(tr['move_distance']), 'is_cal': bool(tr['is_cal']),
        })
    return rows


def common_opportunities(det_out, seqs, budget):
    """First-batch common legal alarm times: first `budget` gate-open steps per sequence."""
    out = []
    for i, s in enumerate(seqs):
        alarm = det_out['alarm'][i]
        susp = det_out['suspicion'][i]
        gate = [t for t in range(WARMUP, STEPS) if bool(alarm[t] or susp[t])]
        out.append({
            'seq': int(s['idx']), 'group': s['group'],
            'first_legal_time': (gate[0] if gate else None),
            'n_gate_steps': len(gate),
            'fixed_opportunity_steps': gate[:int(budget)],
            'gate_reason_by_step': {
                str(t): ('alarm+susp' if alarm[t] and susp[t] else 'alarm' if alarm[t]
                         else 'suspicion') for t in gate[:int(budget)]},
        })
    return out


# ------------------------------------------------------------------ aggregate helpers

def _clean_metrics(m):
    return {k: v for k, v in m.items() if k not in ('seq_hits', 'seq_hits_old', 'seq_groups')}


def _aggregate(stats_list):
    agg = E.aggregate(stats_list)
    seq_hits = [float(s['hit']) for s in stats_list]
    seq_groups = [s['group'] for s in stats_list]
    return agg, seq_hits, seq_groups


def _resource_summary(stats_list):
    def mean(key):
        vals = [s.get(key) for s in stats_list if s.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    comp = collections.Counter()
    for s in stats_list:
        comp.update(s.get('probe_comp', {}))
    total = sum(comp.values())
    return {
        'probe_count_mean': mean('probe_count'),
        'probe_count_max': int(max((s.get('probe_count', 0) for s in stats_list), default=0)),
        'probe_total': int(sum(s.get('probe_count', 0) for s in stats_list)),
        'cost_mean': mean('cost'),
        'cost_total': float(sum(s.get('cost', 0.0) for s in stats_list)),
        'impulse_sum_mean': mean('impulse_sum'),
        'impulse_sum_total': float(sum(s.get('impulse_sum', 0.0) for s in stats_list)),
        'move_count_mean': mean('move_count'),
        'move_distance_sum_mean': mean('move_distance_sum'),
        'move_distance_sum_total': float(sum(s.get('move_distance_sum', 0.0) for s in stats_list)),
        'cal_count_mean': mean('cal_count'),
        'cal_count_total': int(sum(s.get('cal_count', 0) for s in stats_list)),
        'skip_opportunities_mean': mean('skip_opportunities'),
        'probe_composition': dict(sorted(comp.items())),
        'probe_composition_share': ({k: v / total for k, v in sorted(comp.items())}
                                    if total else {}),
        'rollbacks_mean': mean('n_rollback'),
        'forward_commits_mean': mean('n_forward_commit'),
    }


def _probe_res(probe):
    if probe == 'skip':
        return {'cost': 0.0, 'impulse': 0.0, 'wall': None, 'move_distance': 0.0, 'is_cal': False}
    spec = PROBES[probe]
    cost = B.probe_cost(probe, C.L0)
    if spec['type'] == 'static':
        return {'cost': float(cost), 'impulse': 0.0, 'wall': None, 'move_distance': 0.0,
                'is_cal': True}
    wall = C.L0 if spec['wall'] == 'L0' else float(spec['wall'])
    return {'cost': float(cost), 'impulse': float(spec['J']), 'wall': float(wall),
            'move_distance': float(abs(wall - C.L0)), 'is_cal': False}


def _step_res(tr):
    if 'probe_cost' in tr:
        return tr
    r = _probe_res(tr['probe'])
    tr.update({'probe_cost': r['cost'], 'impulse': r['impulse'], 'wall': r['wall'],
               'move_distance': r['move_distance'], 'is_cal': r['is_cal']})
    return tr


def _stats_with_resources(trace, seq, stats):
    steps = [_step_res(tr) for tr in trace['steps']]
    probes = [tr for tr in steps if tr['probe'] != 'skip']
    st = dict(stats)
    st['move_distance_sum'] = float(sum(tr['move_distance'] for tr in steps))
    st['skip_opportunities'] = int(sum(1 for tr in steps if tr['eligible'] and tr['probe'] == 'skip'))
    st['probe_comp'] = dict(collections.Counter(tr['probe'] for tr in probes))
    return st


def _group_metrics(stats_list):
    by_group = {}
    for g in sorted(set(s['group'] for s in stats_list)):
        ss = [s for s in stats_list if s['group'] == g]
        by_group[g] = {
            'n_sequences': len(ss),
            'hit': E.mean_of(ss, 'hit'),
            'hit_old': E.mean_of(ss, 'hit_old'),
            'stable_hit': E.mean_of(ss, 'stable_hit'),
            'failures': int(sum(round((1.0 - s['hit']) * s['n_scored']) for s in ss)),
            'n_scored': int(sum(s['n_scored'] for s in ss)),
            'probe_count_mean': E.mean_of(ss, 'probe_count'),
            'cost_mean': E.mean_of(ss, 'cost'),
            'glitch_wrong_write_rate': (sum(s['glitch_commits'] for s in ss) /
                                        max(sum(s['n_glitches'] for s in ss), 1)
                                        if sum(s['n_glitches'] for s in ss) else None),
        }
    return by_group


def _cause_failures(rows_events, key):
    agg = collections.defaultdict(lambda: {'n_steps': 0, 'failures': 0})
    for r in rows_events:
        if (r['analysis'] != key[0] or r['cell'] != key[1] or not r['cause']
                or r['event_type'] != 'change_episode'):
            continue
        d = agg[r['cause']]
        d['n_steps'] += r['n_steps']
        d['failures'] += r['failures']
    return dict(sorted(agg.items()))


def _group2_tables(mode_out):
    tables = {'same_impulse_wall_moves': {}, 'open_calibration_group': {}}
    for m, mv in mode_out.items():
        mm = mv['rollback_default']['metrics']
        r = mm['resource']
        rec = {
            'hit': mm['hit'], 'failures': int(round((1.0 - mm['hit']) * mm['n_sequences'] * 68)),
            'cost_mean': r['cost_mean'], 'probe_count_mean': r['probe_count_mean'],
            'impulse_sum_mean': r['impulse_sum_mean'],
            'move_distance_sum_mean': r['move_distance_sum_mean'],
            'cal_count_total': r['cal_count_total'],
            'probe_composition': r['probe_composition'],
        }
        if m in GROUP2_WALL_MOVES:
            tables['same_impulse_wall_moves'][m] = rec
        elif m in GROUP2_OPEN:
            tables['open_calibration_group'][m] = rec
    return tables


def _segment_failures(rows_events, key):
    agg = collections.defaultdict(lambda: {'n_steps': 0, 'failures': 0, 'rescued': 0,
                                           'harmed': 0, 'rollbacks': 0, 'commits': 0})
    for r in rows_events:
        if r['analysis'] != key[0] or r['cell'] != key[1]:
            continue
        d = agg[r['event_type']]
        d['n_steps'] += r['n_steps']
        d['failures'] += r['failures']
        d['rescued'] += r['rescued']
        d['harmed'] += r['harmed']
        d['rollbacks'] += r['rollbacks']
        d['commits'] += r['commits']
    return dict(sorted(agg.items()))


# ------------------------------------------------------------------ paired statistics

def paired_diff(seq_a, seq_b, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    return E.paired_bootstrap(seq_a, seq_b, groups, n_boot=n_boot, seed=seed)


def paired_contrast(vec_a, vec_b, vec_c, vec_d, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired difference-in-differences (a-b)-(c-d) with stratified sequence bootstrap."""
    a = np.asarray(vec_a, dtype=float)
    b = np.asarray(vec_b, dtype=float)
    c = np.asarray(vec_c, dtype=float)
    d = np.asarray(vec_d, dtype=float)
    groups = np.asarray(groups)
    contrast = (a - b) - (c - d)
    uniq = sorted(set(groups.tolist()))
    idx_by_g = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    boots = np.empty(n_boot)
    for k in range(n_boot):
        sel = np.concatenate([rng.choice(ids, size=len(ids), replace=True) for ids in idx_by_g])
        boots[k] = float(np.mean(contrast[sel]))
    return {'diff': float(np.mean(contrast)), 'lo': float(np.percentile(boots, 2.5)),
            'hi': float(np.percentile(boots, 97.5)), 'n_boot': int(n_boot),
            'formula': '(a-b)-(c-d)'}


def paired_bootstrap_values(vals_a, vals_b, n_boot=N_BOOT, seed=BOOT_SEED):
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    n = len(a)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    d = (a - b)[idx].mean(axis=1)
    return {'diff': float(np.mean(a - b)), 'lo': float(np.percentile(d, 2.5)),
            'hi': float(np.percentile(d, 97.5)), 'n_boot': int(n_boot)}


# ------------------------------------------------------------------ group 1

def run_group1(seqs, det_out, seed, lam, shallow, lowconf, budget, trace_method='proposed'):
    """2x2 factorial on one shared proposed trace (identical readings for all four cells)."""
    traces = []
    for i, s in enumerate(seqs):
        det1d = E._det_for_seq(det_out, i)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i, 2, 0, int(budget))))
        traces.append(E.build_trace(s, det1d, trace_method, budget, lam, shallow, lowconf, rng))
    cells = {}
    events_rows = []
    validation = {'targeted_on_vs_hw05_targeted': {'max_action_diff': 0, 'hit_diffs': 0,
                                                   'n_seq_checked': 0},
                  'mix_off_vs_hw05_mix': {'max_action_diff': 0, 'hit_diffs': 0,
                                          'n_seq_checked': 0}}
    hashes = {}
    for cell in GROUP1_CELLS:
        corrector, rollback = GROUP1_SPEC[cell]
        stats_list = []
        trace_hashes = []
        repair_hashes = []
        promotions = 0
        for i, (s, trace) in enumerate(zip(seqs, traces)):
            res = apply_cell(trace, s, corrector, rollback, lam, MARGIN)
            stats_list.append(_stats_with_resources(trace, s, res['stats']))
            promotions += res['stats']['n_promotions']
            trace_hashes.append(trace_input_hash(trace))
            repair_hashes.append(repair_input_hash(trace))
            events_rows.extend(segment_rows('group1_four_cell', cell, s, res['rows'], trace))
            if cell in ('T_on', 'M_off'):
                ref_name = 'targeted' if cell == 'T_on' else 'mix'
                ref = E.apply_repair_trace(trace, s, ref_name, lam)
                vkey = ('targeted_on_vs_hw05_targeted' if cell == 'T_on'
                        else 'mix_off_vs_hw05_mix')
                v = validation[vkey]
                v['n_seq_checked'] += 1
                v['max_action_diff'] = max(v['max_action_diff'],
                                           max(abs(int(a['new_action']) - int(b['new_action']))
                                               for a, b in zip(res['rows'], ref['rows'])))
                v['hit_diffs'] += int(sum(1 for a, b in zip(res['rows'], ref['rows'])
                                          if bool(a['hit_new']) != bool(b['hit_new'])))
        agg, seq_hits, seq_groups = _aggregate(stats_list)
        hashes[cell] = {'trace_input_hash_per_seq': trace_hashes,
                        'repair_input_hash_per_seq': repair_hashes}
        metrics = _clean_metrics(agg)
        metrics['by_group'] = _group_metrics(stats_list)
        metrics['failures_by_segment'] = _segment_failures(events_rows, ('group1_four_cell', cell))
        metrics['failures_by_cause'] = _cause_failures(events_rows, ('group1_four_cell', cell))
        cells[cell] = {
            'corrector': corrector, 'rollback': rollback,
            'metrics': metrics, 'seq_hits': seq_hits,
            'seq_groups': seq_groups,
            'rollbacks_total': int(sum(s['n_rollback'] for s in stats_list)),
            'forward_commits_total': int(sum(s['n_forward_commit'] for s in stats_list)),
            'rollback_targets': dict(collections.Counter(
                k for s in stats_list for k, v in s['rollback_targets'].items() for _ in range(v))),
            'checkpoint_promotions_total': promotions,
            'resource': _resource_summary(stats_list),
        }
    groups = cells['T_off']['seq_groups']
    sh = {c: cells[c]['seq_hits'] for c in GROUP1_CELLS}
    paired = {
        'rollback_within_targeted': paired_diff(sh['T_on'], sh['T_off'], groups),
        'rollback_within_mix': paired_diff(sh['M_on'], sh['M_off'], groups),
        'corrector_without_rollback': paired_diff(sh['T_off'], sh['M_off'], groups),
        'corrector_with_rollback': paired_diff(sh['T_on'], sh['M_on'], groups),
    }
    interaction = paired_contrast(sh['T_on'], sh['T_off'], sh['M_on'], sh['M_off'], groups)
    by_group_paired = {}
    for g in sorted(set(groups)):
        ids = [i for i, gg in enumerate(groups) if gg == g]
        sub_groups = [groups[i] for i in ids]
        d = {
            'rollback_within_targeted': paired_diff([sh['T_on'][i] for i in ids],
                                                    [sh['T_off'][i] for i in ids], sub_groups),
            'rollback_within_mix': paired_diff([sh['M_on'][i] for i in ids],
                                               [sh['M_off'][i] for i in ids], sub_groups),
            'corrector_without_rollback': paired_diff([sh['T_off'][i] for i in ids],
                                                      [sh['M_off'][i] for i in ids], sub_groups),
            'corrector_with_rollback': paired_diff([sh['T_on'][i] for i in ids],
                                                   [sh['M_on'][i] for i in ids], sub_groups),
        }
        d['interaction'] = paired_contrast([sh['T_on'][i] for i in ids],
                                           [sh['T_off'][i] for i in ids],
                                           [sh['M_on'][i] for i in ids],
                                           [sh['M_off'][i] for i in ids], sub_groups)
        by_group_paired[g] = d
    net = {
        'targeted_rollback_gain': paired['rollback_within_targeted'],
        'mix_rollback_gain': paired['rollback_within_mix'],
        'mean_rollback_gain': {
            'diff': float(0.5 * (paired['rollback_within_targeted']['diff']
                                 + paired['rollback_within_mix']['diff'])),
            'targeted': paired['rollback_within_targeted']['diff'],
            'mix': paired['rollback_within_mix']['diff'],
        },
    }
    same_rb = {
        'rollback_off_targeted_minus_mix': paired['corrector_without_rollback'],
        'rollback_on_targeted_minus_mix': paired['corrector_with_rollback'],
    }
    ref_trace = hashes[GROUP1_CELLS[0]]['trace_input_hash_per_seq']
    ref_repair = hashes[GROUP1_CELLS[0]]['repair_input_hash_per_seq']
    all_trace_equal = all(hashes[c]['trace_input_hash_per_seq'] == ref_trace
                          for c in GROUP1_CELLS)
    all_repair_equal = all(hashes[c]['repair_input_hash_per_seq'] == ref_repair
                           for c in GROUP1_CELLS)
    digest_hashes = {
        'trace_input_hash_sha256': hashlib.sha256(
            ''.join(ref_trace).encode()).hexdigest(),
        'repair_input_hash_sha256': hashlib.sha256(
            ''.join(ref_repair).encode()).hexdigest(),
        'per_seq_trace_hash_unique': len(set(ref_trace)),
        'n_sequences': len(ref_trace),
    }
    return {
        'design': ('shared proposed trace (same alarm times, same selected probe and probe '
                   'reading) applied to four cells: targeted/mix x rollback off/on; the '
                   'rollback rule is identical for both correctors and targets default_model '
                   'in this replication of HW-05_02'),
        'trace_method': trace_method, 'budget': int(budget),
        'cells': cells,
        'input_reading_hash': {
            'all_four_trace_hashes_equal_per_sequence': bool(all_trace_equal),
            'all_four_repair_input_hashes_equal_per_sequence': bool(all_repair_equal),
            'digest': digest_hashes,
            'per_cell_first_seq': {c: hashes[c]['trace_input_hash_per_seq'][0]
                                   for c in GROUP1_CELLS},
            'repair_input_first_seq': {c: hashes[c]['repair_input_hash_per_seq'][0]
                                       for c in GROUP1_CELLS},
        },
        'validation_vs_hw05': validation,
        'paired_differences': paired,
        'paired_differences_by_group': by_group_paired,
        'interaction_effect': interaction,
        'net_rollback_gain': net,
        'same_rollback_corrector_difference': same_rb,
    }, events_rows


# ------------------------------------------------------------------ non-default checkpoint scenario

class TwoWallWorld(S.TruthWorld):
    """Weak-wall baseline W (e1) and a second weak wall W2 (e1_alt); S stays camera drift."""

    def __init__(self, m, mu, e0, e1, e1_alt, L0):
        super().__init__(m, mu, e0, e1, L0, kind='constant')
        self.e1_alt = float(e1_alt)

    def e_for(self, state):
        if state == 'W':
            return self.e1
        if state == 'W2':
            return self.e1_alt
        return self.e0


def make_checkpoint_sequence(seed, idx):
    """Warmup N (0..11), weak wall W (12..51), second weak wall W2 (52..61), W (62..79)."""
    rng_env = S._rng(seed, idx, 0)
    m, mu, e0, L0 = W.M0, W.MU0, W.E0, W.L0
    delta1 = float(rng_env.uniform(0.05, 0.09))
    delta2 = float(rng_env.uniform(0.11, 0.16))
    e1 = e0 - delta1
    e1_alt = e0 - delta2
    world = TwoWallWorld(m, mu, e0, e1, e1_alt, L0)
    states = ['N'] * STEPS
    states[12:52] = ['W'] * 40
    states[52:62] = ['W2'] * 10
    states[62:] = ['W'] * (STEPS - 62)
    glitch = [False] * STEPS
    events = [{'step': 12, 'type': 'onset'}, {'step': 52, 'type': 'onset'},
              {'step': 62, 'type': 'recovery'}]
    rng_read = S._rng(seed, idx, 1)
    noise = rng_read.normal(0.0, SIG, STEPS)
    means = np.array([world.mean_reading(st, L0, W.J0) for st in states])
    matched_offset = float(world.mean_reading('W', L0, W.J0) - world.mean_reading('N', L0, W.J0))
    offsets = np.zeros(STEPS)
    readings = means + noise + offsets
    probe_noise = rng_read.normal(0.0, SIG, size=(STEPS, len(PROBE_NAMES)))
    probe_means = {}
    for st in sorted(set(states)):
        probe_means[st] = {}
        for p in PROBE_NAMES:
            v = world.mean_probe(st, p)
            probe_means[st][p] = None if v is None else float(v)
    rng_task = S._rng(seed, idx, 3)
    goals = rng_task.uniform(*CFG['evaluate']['verify']['goals'], STEPS)
    task_m = rng_task.uniform(*CFG['evaluate']['verify']['slider_m'], STEPS)
    task_mu = rng_task.uniform(*CFG['evaluate']['verify']['slider_mu'], STEPS)
    ruler_x = rng_task.uniform(*CFG['evaluate']['verify']['ruler'], STEPS)
    ruler_eps = rng_task.normal(0.0, SIG, STEPS)
    stop_wall = rng_task.uniform(*CFG['evaluate']['verify']['stop_wall'], STEPS)
    stop_J = rng_task.uniform(*CFG['evaluate']['verify']['stop_impulse'], STEPS)
    return {
        'idx': int(idx), 'seed': int(seed), 'group': 'checkpoint_wall2', 'stress': 'main',
        'delta': delta1, 'delta2': delta2, 'e1': e1, 'e1_alt': e1_alt, 'mu': mu, 'm': m,
        'e0': e0, 'L0': L0, 'kind': 'constant', 'cam_bias': 0.0, 'smooth': None,
        'states': states, 'glitch': glitch, 'events': events,
        'means': means, 'noise': noise, 'offsets': offsets, 'readings': readings,
        'probe_noise': probe_noise, 'probe_means': probe_means,
        'matched_offset': matched_offset, 'goals': goals, 'task_m': task_m, 'task_mu': task_mu,
        'ruler_x': ruler_x, 'ruler_eps': ruler_eps, 'stop_wall': stop_wall, 'stop_J': stop_J,
        'world': world,
    }


def run_checkpoint(seqs, det_params, detector, seed, lam, shallow, lowconf, budget):
    readings = np.array([s['readings'] for s in seqs])
    det_out = DT.run_detector(detector, det_params[detector], readings)
    traces = []
    for i, s in enumerate(seqs):
        det1d = E._det_for_seq(det_out, i)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i, 2, 0, int(budget))))
        traces.append(E.build_trace(s, det1d, 'proposed', budget, lam, shallow, lowconf, rng))
    cells = {}
    events_rows = []
    for cell in CHECKPOINT_CELLS:
        corrector, rollback = CHECKPOINT_SPEC[cell]
        stats_list = []
        promotions = []
        for i, (s, trace) in enumerate(zip(seqs, traces)):
            res = apply_cell(trace, s, corrector, rollback, lam, MARGIN)
            stats_list.append(_stats_with_resources(trace, s, res['stats']))
            promotions.extend([dict(p, seq=int(s['idx'])) for p in res['promotions']])
            events_rows.extend(segment_rows('checkpoint_scenario', cell, s, res['rows'], trace))
        agg, seq_hits, seq_groups = _aggregate(stats_list)
        metrics = _clean_metrics(agg)
        metrics['by_group'] = _group_metrics(stats_list)
        metrics['failures_by_segment'] = _segment_failures(events_rows,
                                                           ('checkpoint_scenario', cell))
        cells[cell] = {
            'corrector': corrector, 'rollback': rollback,
            'metrics': metrics, 'seq_hits': seq_hits,
            'seq_groups': seq_groups,
            'rollbacks_total': int(sum(s['n_rollback'] for s in stats_list)),
            'forward_commits_total': int(sum(s['n_forward_commit'] for s in stats_list)),
            'rollback_targets': dict(collections.Counter(
                k for s in stats_list for k, v in s['rollback_targets'].items() for _ in range(v))),
            'checkpoint_promotions': len(promotions),
            'promotions_first': promotions[:6],
            'resource': _resource_summary(stats_list),
        }
    groups = cells['T_off']['seq_groups']
    sh = {c: cells[c]['seq_hits'] for c in CHECKPOINT_CELLS}
    paired = {
        'targeted_checkpoint_minus_off': paired_diff(sh['T_checkpoint'], sh['T_off'], groups),
        'targeted_checkpoint_minus_default': paired_diff(sh['T_checkpoint'], sh['T_default'],
                                                         groups),
        'mix_checkpoint_minus_off': paired_diff(sh['M_checkpoint'], sh['M_off'], groups),
        'mix_checkpoint_minus_default': paired_diff(sh['M_checkpoint'], sh['M_default'], groups),
        'targeted_default_minus_off': paired_diff(sh['T_default'], sh['T_off'], groups),
        'mix_default_minus_off': paired_diff(sh['M_default'], sh['M_off'], groups),
    }
    return {
        'scenario': ('non-default checkpoint diagnostic: N warmup 0..11, weak wall W 12..51 '
                     '(non-default baseline), second weak wall W2 52..61, recovery to W 62..79; '
                     'checkpoint promotion after %d confirmed stable steps' % CHECKPOINT_STREAK),
        'seed': int(seed), 'n_sequences': len(seqs),
        'cells': cells,
        'paired_differences': paired,
    }, events_rows


# ------------------------------------------------------------------ group 2 online

def run_group2(seqs, det_out, seed, lam, shallow, lowconf, budget, methods, modes=('fixed', 'online'),
               repair_variants=('default',), scope='dev', want_events=True, want_opps=True):
    """Run probe methods on one split. Returns metrics by mode/method, events and opp rows."""
    fixed_opps = {}
    for i, s in enumerate(seqs):
        alarm = det_out['alarm'][i]
        susp = det_out['suspicion'][i]
        gate = [t for t in range(WARMUP, STEPS) if bool(alarm[t] or susp[t])]
        fixed_opps[i] = gate[:int(budget)]
    out = {'modes': {}, 'events_rows': [], 'opp_rows': []}
    for mode in modes:
        mode_out = {}
        for mi, method in enumerate(methods):
            by_variant = {v: [] for v in repair_variants}
            ev_rows = []
            opp_rows = []
            for i, s in enumerate(seqs):
                det1d = E._det_for_seq(det_out, i)
                rng = np.random.default_rng(np.random.SeedSequence(
                    seed, spawn_key=(i, 2, 10 + mi, int(budget))))
                trace = build_trace_method(s, det1d, method, mode, budget, lam, shallow,
                                           lowconf, rng, fixed_opps[i] if mode == 'fixed' else None)
                for v in repair_variants:
                    res = apply_cell(trace, s, 'targeted', v, lam, MARGIN)
                    st = _stats_with_resources(trace, s, res['stats'])
                    by_variant[v].append(st)
                    if want_events and v == 'default':
                        ev_rows.extend(segment_rows('group2_probe_choice', method, s,
                                                    res['rows'], trace))
                if want_opps:
                    opp_rows.extend(opportunity_rows(scope, s, trace, method, mode))
            method_out = {}
            for v in repair_variants:
                sl = by_variant[v]
                agg, seq_hits, seq_groups = _aggregate(sl)
                metrics = _clean_metrics(agg)
                metrics['by_group'] = _group_metrics(sl)
                if want_events and v == 'default':
                    metrics['failures_by_segment'] = _segment_failures(
                        ev_rows, ('group2_probe_choice', method))
                metrics['resource'] = _resource_summary(sl)
                if method == 'random_gated':
                    metrics['gating_label'] = GATING_NOTES['random_gated']
                method_out['rollback_' + v] = {
                    'metrics': metrics, 'seq_hits': seq_hits, 'seq_groups': seq_groups,
                }
            mode_out[method] = method_out
            out['events_rows'].extend(ev_rows)
            out['opp_rows'].extend(opp_rows)
        out['modes'][mode] = mode_out
    return out


# ------------------------------------------------------------------ controlled design

def choose_probe_controlled(method, tr, scores, lam_idx, shallow):
    if method in ('retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate'):
        return method
    if method == 'farmove':
        return 'move_high' if float(tr['L0']) < FARMOVE_L0_SPLIT else 'move_low'
    if method == 'mi':
        return max(FIXED_PROBES, key=lambda p: scores[p]['mi'])
    if method == 'shallow':
        x_old = float(np.ravel(K.stop_x(tr['m'], tr['mu'], tr['e0'], C.J0, tr['L0'])[0])[0])
        r1 = tr['y1'] - x_old
        if r1 < shallow['c']:
            return shallow['low']
        return shallow['high_low'] if tr['L0'] < 0.55 else shallow['high_high']
    if method == 'single_task':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_single'])
    if method == 'multi_task':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_multi'])
    if method == 'proposed':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_ctrl'][lam_idx])
    raise ValueError(method)


def run_controlled(seed, n, lam, shallow, methods, compare_file=None):
    triples = D.sample_triples(seed, n)
    analyses = [D.analyze_triple(tr, lams=[lam]) for tr in triples]
    out = {}
    recs_by_method = {}
    for method in methods:
        choices, rules = [], []
        for i, tr in enumerate(triples):
            probe = choose_probe_controlled(method, tr, analyses[i]['scores'], 0, shallow)
            choices.append(probe)
            rm = {}
            for cause in CAUSES:
                o = analyses[i]['outcomes'][(probe, cause)]
                rm[cause] = RULES[o['rule_by_lam'][lam]]
            rules.append(rm)
        metrics, recs = D.run_choices(triples, analyses, choices, rules)
        recs_by_method[method] = recs
        out[method] = metrics
    # per-triple mean true hit and per-triple wrong-write count
    per_triple_hit = {}
    per_triple_err = {}
    for m, recs in recs_by_method.items():
        per_triple_hit[m] = [float(np.mean([o['hit1'] for o in r['per_cause']])) for r in recs]
        per_triple_err[m] = [float(np.sum([o['wrong_write'] for o in r['per_cause']])) for r in recs]
    comp = {
        'seed': int(seed), 'n_triples': int(n), 'n_tasks': 3 * int(n), 'lam_star': lam,
        'shallow': shallow, 'methods': out,
        'paired_vs_proposed': {},
        'paired_vs_multi_task': {},
        'macro_f1_bootstrap_vs_proposed': {},
        'farmove_agreement_with_proposed': float(np.mean(
            [1.0 if choose_probe_controlled('farmove', tr, analyses[i]['scores'], 0, shallow)
             == choose_probe_controlled('proposed', tr, analyses[i]['scores'], 0, shallow)
             else 0.0 for i, tr in enumerate(triples)])),
    }
    for m in methods:
        if m in ('proposed', 'multi_task'):
            continue
        comp['paired_vs_proposed'][m] = paired_bootstrap_values(per_triple_hit[m],
                                                                per_triple_hit['proposed'])
        comp['paired_vs_multi_task'][m] = paired_bootstrap_values(per_triple_hit[m],
                                                                  per_triple_hit['multi_task'])
        comp['macro_f1_bootstrap_vs_proposed'][m] = D.bootstrap_macro_f1(
            recs_by_method[m], recs_by_method['proposed'], n_boot=N_BOOT, seed=BOOT_SEED)
    comp['proposed_equals_multi_task'] = bool(
        all(abs(out['proposed'][k] - out['multi_task'][k]) < 1e-15
            for k in ('final_hit', 'macro_f1', 'error_write_count', 'mean_cost',
                      'mean_impulse', 'move_count', 'calibration_count'))
        and choices_equal(analyses, triples, lam, shallow))
    if compare_file is not None and Path(compare_file).is_file():
        old = CM.read_json(compare_file)
        oldm = old.get('methods', {})
        cmp = {}
        for m in methods:
            if m not in oldm:
                continue
            keys = ('final_hit', 'macro_f1', 'error_write_count', 'mean_cost', 'mean_impulse',
                    'move_count', 'calibration_count', 'mean_move_distance')
            diffs = {k: abs(float(out[m][k]) - float(oldm[m][k])) for k in keys}
            cmp[m] = {'max_abs_diff': max(diffs.values()),
                      'exact': bool(max(diffs.values()) < 1e-12)}
        comp['matches_old_diagnosis_formal'] = cmp
    return comp


def choices_equal(analyses, triples, lam, shallow):
    for i, tr in enumerate(triples):
        a = choose_probe_controlled('proposed', tr, analyses[i]['scores'], 0, shallow)
        b = choose_probe_controlled('multi_task', tr, analyses[i]['scores'], 0, shallow)
        if a != b:
            return False
    return True


# ------------------------------------------------------------------ causality / single observation checks

def causality_checks(seqs, det_params, detector, seed, lam, shallow, lowconf, budget, methods):
    out = {}
    idx = min(8, len(seqs) - 1)
    base = seqs[idx]
    readings = np.array([s['readings'] for s in seqs])
    det_out = DT.run_detector(detector, det_params[detector], readings)
    det1d = E._det_for_seq(det_out, idx)
    cut = 40
    future_changed = dict(base)
    rd = np.array(base['readings'], dtype=float).copy()
    rd[cut + 1:] = rd[cut + 1:] + 7.5
    future_changed['readings'] = rd
    det_out2 = DT.run_detector(detector, det_params[detector],
                               rd[None, :])
    det1d2 = E._det_for_seq(det_out2, 0)
    res_future = {}
    for method in methods:
        rng1 = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 2, 10, budget)))
        t1 = build_trace_method(base, det1d, method, 'online', budget, lam, shallow, lowconf, rng1)
        rng2 = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 2, 10, budget)))
        t2 = build_trace_method(future_changed, det1d2, method, 'online', budget, lam, shallow,
                                lowconf, rng2)
        same = True
        for a, b in zip(t1['steps'][:cut + 1], t2['steps'][:cut + 1]):
            if (a['probe'] != b['probe'] or a['probe_reading'] != b['probe_reading']
                    or not np.array_equal(a['p_final'], b['p_final'])
                    or bool(a['det']['alarm']) != bool(b['det']['alarm'])):
                same = False
                break
        res_future[method] = {'decisions_steps_0_to_%d_identical' % cut: bool(same)}
    out['future_readings_after_step_%d_changed' % cut] = res_future

    # unselected probe-noise columns perturbed: only selected readings may matter
    res_noise = {}
    for method in methods:
        rng1 = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 2, 10, budget)))
        t1 = build_trace_method(base, det1d, method, 'online', budget, lam, shallow, lowconf, rng1)
        selected = set((tr['step'], tr['probe']) for tr in t1['steps'] if tr['probe'] != 'skip')
        mod = dict(base)
        pn = np.array(base['probe_noise'], dtype=float).copy()
        n_pert = 0
        for t in range(STEPS):
            for p in PROBE_NAMES:
                if p == 'skip':
                    continue
                if (t, p) not in selected:
                    pn[t, PROBE_NAMES.index(p)] += 11.25
                    n_pert += 1
        mod['probe_noise'] = pn
        rng2 = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 2, 10, budget)))
        t2 = build_trace_method(mod, det1d, method, 'online', budget, lam, shallow, lowconf, rng2)
        same = True
        for a, b in zip(t1['steps'], t2['steps']):
            if (a['probe'] != b['probe'] or a['probe_reading'] != b['probe_reading']
                    or not np.array_equal(a['p_final'], b['p_final'])
                    or a['eligible'] != b['eligible']):
                same = False
                break
        res_noise[method] = {
            'identical_after_unselected_probe_noise_perturbed': bool(same),
            'n_selected_probe_readings': len(selected),
            'n_perturbed_noise_cells': n_pert,
        }
    out['unselected_probe_noise_perturbed'] = res_noise
    out['note'] = ('build_trace_method reads only probe_noise[t, index(chosen_probe)] for the one '
                   'selected probe per step and never evaluates unselected probes; regular '
                   'readings and detector outputs are causal (no future access).')
    return out


# ------------------------------------------------------------------ main

def _verify_run(run_rel):
    run = CM.existing_run(run_rel)
    for name in ('audit.json', 'env.json', 'errors.md', 'per_event.csv'):
        if not (run / name).is_file():
            raise ValueError('01 output missing in run directory: ' + name)
    audit = CM.read_json(run / 'audit.json')
    if audit.get('blocked'):
        raise ValueError('01 audit is blocked: %r' % audit.get('blocking_reasons'))
    acc = audit.get('acceptance', {})
    if not all(bool(v) for v in acc.values()):
        raise ValueError('01 audit acceptance not all true: %r' % acc)
    env = CM.read_json(run / 'env.json')
    src_rel = env['source_rel']
    src = CM.check_path(src_rel)
    for name in ('SHA256SUMS.txt', 'frozen.json', 'holdout.jsonl', 'actions.jsonl'):
        cur = CM.sha(src / name)
        if cur != env['source_sha256'][name]:
            raise ValueError('source changed since 01: ' + name)
    return run, src, audit, env


def run(run_rel, split, dry_run=False):
    t0 = time.time()
    run_rel = str(run_rel).replace('\\', '/').rstrip('/')
    if split != 'dev':
        raise ValueError('02 only supports --split dev')
    run, src, audit, env = _verify_run(run_rel)
    for name in ('ablation.json', 'events.csv', 'opportunities.csv'):
        if (run / name).exists():
            raise ValueError('02 output exists, refusing overwrite: ' + name)
    frozen = CM.read_json(src / 'frozen.json')
    main_det = frozen['detect']['main_detector']
    det_params = frozen['detect']['params']
    lam = float(frozen['design']['lam_star'])
    shallow = frozen['design']['shallow']
    lowconf = float(frozen['online']['lowconf_threshold'])
    budget = int(frozen['online']['budget_main'])
    seed_online_dev = int(frozen['seeds']['online']['dev'])
    seed_ctrl_dev = int(frozen['seeds']['controlled']['dev'])
    n_online_dev = int(frozen['counts']['online']['dev'])
    n_ctrl_dev = int(frozen['counts']['controlled']['dev'])
    seed_online_formal = int(frozen['seeds']['online']['formal'])
    seed_ctrl_formal = int(frozen['seeds']['controlled']['formal'])
    n_online_formal = int(frozen['counts']['online']['formal'])
    n_ctrl_formal = int(frozen['counts']['controlled']['formal'])

    # ---------------- dev online
    seqs_dev = S.make_split(seed_online_dev, n_online_dev)
    readings_dev = np.array([s['readings'] for s in seqs_dev])
    det_dev = DT.run_detector(main_det, det_params[main_det], readings_dev)
    common_dev = common_opportunities(det_dev, seqs_dev, budget)

    g1_dev, ev_g1_dev = run_group1(seqs_dev, det_dev, seed_online_dev, lam, shallow, lowconf,
                                   budget)
    ck_seqs = [make_checkpoint_sequence(CHECKPOINT_SEED, i) for i in range(16)]
    ck_res, ev_ck = run_checkpoint(ck_seqs, det_params, main_det, CHECKPOINT_SEED, lam,
                                   shallow, lowconf, budget)
    g2_dev = run_group2(seqs_dev, det_dev, seed_online_dev, lam, shallow, lowconf, budget,
                        GROUP2_DEV_METHODS, modes=('fixed', 'online'),
                        repair_variants=('default', 'off'), scope='dev')
    caus = causality_checks(seqs_dev, det_params, main_det, seed_online_dev, lam, shallow,
                            lowconf, budget, ['proposed', 'multi_task', 'farmove', 'calibrate',
                                              'shallow', 'mi'])
    ctrl_dev = run_controlled(seed_ctrl_dev, n_ctrl_dev, lam, shallow, CONTROLLED_METHODS)

    # group2 paired differences on dev
    def _g2_paired(mode):
        md = g2_dev['modes'][mode]
        groups = md['proposed']['rollback_default']['seq_groups']
        hits = {m: md[m]['rollback_default']['seq_hits'] for m in GROUP2_DEV_METHODS}
        out = {'vs_proposed': {}, 'vs_multi_task': {}, 'vs_move_low': {}}
        for m in GROUP2_DEV_METHODS:
            if m != 'proposed':
                out['vs_proposed'][m] = paired_diff(hits[m], hits['proposed'], groups)
            if m != 'multi_task':
                out['vs_multi_task'][m] = paired_diff(hits[m], hits['multi_task'], groups)
            if m != 'move_low':
                out['vs_move_low'][m] = paired_diff(hits[m], hits['move_low'], groups)
        return out

    g2_dev_paired = {mode: _g2_paired(mode) for mode in ('fixed', 'online')}
    # fixed-opportunity vs online within method (same method, same split)
    g2_mode_diff = {}
    for m in GROUP2_DEV_METHODS:
        fx = g2_dev['modes']['fixed'][m]['rollback_default']
        on = g2_dev['modes']['online'][m]['rollback_default']
        g2_mode_diff[m] = paired_diff(on['seq_hits'], fx['seq_hits'], fx['seq_groups'])

    # ---------------- exploratory old formal sample
    seqs_ex = S.make_split(seed_online_formal, n_online_formal)
    readings_ex = np.array([s['readings'] for s in seqs_ex])
    det_ex = DT.run_detector(main_det, det_params[main_det], readings_ex)
    common_ex = common_opportunities(det_ex, seqs_ex, budget)
    g1_ex, ev_g1_ex = run_group1(seqs_ex, det_ex, seed_online_formal, lam, shallow, lowconf,
                                 budget)
    g2_ex = run_group2(seqs_ex, det_ex, seed_online_formal, lam, shallow, lowconf, budget,
                       GROUP2_EXPL_METHODS, modes=('fixed', 'online'),
                       repair_variants=('default',), scope='exploratory_old_formal',
                       want_events=True, want_opps=True)
    ctrl_ex = run_controlled(seed_ctrl_formal, n_ctrl_formal, lam, shallow,
                             CONTROLLED_METHODS, compare_file=src / 'diagnosis_formal.json')

    # ---------------- decision summary
    def _decide():
        d1 = g1_dev['cells']
        dev_off_gap = d1['T_off']['metrics']['hit'] - d1['M_off']['metrics']['hit']
        dev_on_gap = d1['T_on']['metrics']['hit'] - d1['M_on']['metrics']['hit']
        ex1 = g1_ex['cells']
        ex_off_gap = ex1['T_off']['metrics']['hit'] - ex1['M_off']['metrics']['hit']
        ex_on_gap = ex1['T_on']['metrics']['hit'] - ex1['M_on']['metrics']['hit']
        cand = ctrl_dev['methods']['proposed']
        farm = ctrl_dev['methods']['farmove']

        def g2hit(mode, m):
            return g2_ex['modes'][mode][m]['rollback_default']['metrics']['hit']

        # repeatable residual issues (both dev and exploratory)
        def w_delay(g):
            cause = g['cells']['T_on']['metrics'].get('failures_by_cause', {})
            return int(cause.get('W', {}).get('failures', 0))

        dev_w_delay = w_delay(g1_dev)
        ex_w_delay = w_delay(g1_ex)
        dev_gw = g1_dev['cells']['T_on']['metrics'].get('glitch_wrong_write_rate')
        ex_gw = g1_ex['cells']['T_on']['metrics'].get('glitch_wrong_write_rate')
        ck_paired = ck_res['paired_differences']
        default_harm = bool(ck_paired['targeted_default_minus_off']['hi'] < 0.0
                            and ck_paired['mix_default_minus_off']['hi'] < 0.0)
        prop_eq_mt_dev = bool(all(abs(a - b) < 1e-15 for a, b in zip(
            g2_dev['modes']['online']['proposed']['rollback_default']['seq_hits'],
            g2_dev['modes']['online']['multi_task']['rollback_default']['seq_hits'])))
        prop_eq_mt_ex = bool(all(abs(a - b) < 1e-15 for a, b in zip(
            g2_ex['modes']['online']['proposed']['rollback_default']['seq_hits'],
            g2_ex['modes']['online']['multi_task']['rollback_default']['seq_hits'])))
        flags = {
            'repeatable_W_change_delay': bool(dev_w_delay > 0 and ex_w_delay > 0),
            'repeatable_glitch_wrong_write': bool((dev_gw or 0) > 0 and (ex_gw or 0) > 0),
            'nondefault_default_rollback_harm': default_harm,
            'proposed_equals_multi_task_online_dev': prop_eq_mt_dev,
            'proposed_equals_multi_task_online_exploratory': prop_eq_mt_ex,
        }
        return {
            'dev_online_rollback_off_targeted_minus_mix': float(dev_off_gap),
            'dev_online_rollback_on_targeted_minus_mix': float(dev_on_gap),
            'exploratory_online_rollback_off_targeted_minus_mix': float(ex_off_gap),
            'exploratory_online_rollback_on_targeted_minus_mix': float(ex_on_gap),
            'proposed_equals_multi_task_controlled_dev': bool(
                ctrl_dev['proposed_equals_multi_task']),
            'proposed_equals_multi_task_controlled_exploratory': bool(
                ctrl_ex['proposed_equals_multi_task']),
            'controlled_dev_proposed_macro_f1': float(cand['macro_f1']),
            'controlled_dev_farmove_macro_f1': float(farm['macro_f1']),
            'controlled_dev_proposed_final_hit': float(cand['final_hit']),
            'controlled_dev_farmove_final_hit': float(farm['final_hit']),
            'controlled_exploratory_farmove_minus_proposed_macro_f1': float(
                ctrl_ex['macro_f1_bootstrap_vs_proposed']['farmove']['diff']),
            'exploratory_online_farmove_minus_proposed_hit': float(
                g2hit('online', 'farmove') - g2hit('online', 'proposed')),
            'exploratory_online_calibrate_minus_proposed_hit': float(
                g2hit('online', 'calibrate') - g2hit('online', 'proposed')),
            'exploratory_online_mi_minus_proposed_hit': float(
                g2hit('online', 'mi') - g2hit('online', 'proposed')),
            'dev_T_on_W_cause_failures': dev_w_delay,
            'exploratory_T_on_W_cause_failures': ex_w_delay,
            'dev_T_on_glitch_wrong_write_rate': dev_gw,
            'exploratory_T_on_glitch_wrong_write_rate': ex_gw,
            'checkpoint_targeted_default_minus_off': ck_paired['targeted_default_minus_off'],
            'checkpoint_targeted_checkpoint_minus_off': ck_paired[
                'targeted_checkpoint_minus_off'],
            'rollback_explains_most_of_gap': bool(
                abs(ex_on_gap) < 0.5 * abs(ex_off_gap) and abs(dev_on_gap) <= abs(dev_off_gap)),
            'flags': flags,
            'recommendation': (
                'proceed to 03 with a tune-split gate: rollback is the dominant gain and '
                'targeted-vs-mix nearly vanishes under the same rollback, while repeatable '
                'residual W-change delay and occasional glitch wrong writes remain; proposed '
                'active design is identical to multi_task so its increment claim is terminated.'),
        }

    decision = _decide()

    ablation = {
        'stage': 'HW-05R 02 factorial: rollback attribution and probe selection',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'run_rel': run_rel, 'source_rel': env['source_rel'], 'split': split,
        'scope_note': ('dev = registered HW-05 dev splits (online 85104 n=16, controlled 85101 '
                       'n=64). exploratory_old_formal = old formal sample (online 85106 n=128, '
                       'controlled 85103 n=512) used only as diagnostic/development evidence; it '
                       'is not new formal evidence and does not re-select the original primary '
                       'comparison.'),
        'provenance': {
            'run_files_sha256': {n: CM.sha(run / n) for n in ('audit.json', 'env.json',
                                                              'errors.md', 'per_event.csv')},
            'source_sha256': env['source_sha256'],
            'frozen_sha256': CM.sha(src / 'frozen.json'),
            'protocol_sha256': CM.sha(CM.HW05_DIR / 'protocol.json'),
            'hw05_code_sha256': CM.code_digests(CM.HW05_DIR),
            'hw05r_code_sha256': CM.hw05r_digests(),
        },
        'config': {
            'main_detector': main_det, 'detector_params': det_params, 'lam_star': lam,
            'shallow': shallow, 'lowconf_threshold': lowconf, 'budget_main': budget,
            'seeds': frozen['seeds'], 'counts': frozen['counts'],
            'checkpoint_streak': CHECKPOINT_STREAK, 'checkpoint_seed': CHECKPOINT_SEED,
            'farmove_rule': 'move_high if L0 < 0.50 else move_low',
            'max_probes_per_sequence': budget,
            'bootstrap': {'n_boot': N_BOOT, 'seed': BOOT_SEED, 'stratified_by_group': True},
            'group2_wall_move_methods_same_impulse': GROUP2_WALL_MOVES,
            'group2_open_calibration_methods': GROUP2_OPEN,
            'gating_notes': GATING_NOTES,
        },
        'dev': {
            'online': {
                'seed': seed_online_dev, 'n_sequences': n_online_dev,
                'readings_sha256': split_readings_hash(seqs_dev),
                'common_opportunities': {
                    'definition': ('first up-to-%d gate-open steps (alarm or suspicion) of the '
                                   'shared detector per sequence' % budget),
                    'per_sequence': common_dev,
                    'first_legal_times': [c['first_legal_time'] for c in common_dev],
                },
                'group1_rollback_factorial': g1_dev,
                'group1_nondefault_checkpoint': ck_res,
                'group2_probe_methods': {
                    'modes': g2_dev['modes'],
                    'tables': {mode: _group2_tables(g2_dev['modes'][mode])
                               for mode in ('fixed', 'online')},
                    'paired_differences': g2_dev_paired,
                    'online_minus_fixed_opportunity': g2_mode_diff,
                    'single_observation_rule': caus,
                    'mode_definitions': {
                        'fixed': ('fixed common first-batch legal alarm times: the first up-to-%d '
                                  'gate-open steps per sequence are the common opportunity list '
                                  'for every method; at each opportunity the method chooses its '
                                  'probe; at most %d probes per sequence' % (budget, budget)),
                        'online': ('fully online: eligibility = t>=12 and remaining budget>0 and '
                                   '(alarm or suspicion); method chooses at every eligible step; '
                                   'at most %d probes per sequence; actual probe count and cost '
                                   'reported' % budget),
                    },
                },
            },
            'controlled_design': ctrl_dev,
        },
        'exploratory_old_formal': {
            'note': ('exploratory diagnostic on the old formal sample only; not new formal '
                     'evidence; original primary comparison is not re-selected'),
            'online': {
                'seed': seed_online_formal, 'n_sequences': n_online_formal,
                'readings_sha256': split_readings_hash(seqs_ex),
                'common_opportunities': {
                    'per_sequence': common_ex,
                    'first_legal_times': [c['first_legal_time'] for c in common_ex],
                },
                'group1_rollback_factorial': g1_ex,
                'group2_probe_methods': {
                    'modes': g2_ex['modes'],
                    'tables': {mode: _group2_tables(g2_ex['modes'][mode])
                               for mode in ('fixed', 'online')},
                    'mode_definitions': {
                        'fixed': 'first up-to-%d gate-open steps per sequence (common schedule)' % budget,
                        'online': 'fully online, <=%d probes per sequence' % budget,
                    },
                },
            },
            'controlled_design': ctrl_ex,
        },
        'decision': decision,
        'elapsed_sec': time.time() - t0,
    }

    events_rows = (ev_g1_dev + ev_ck + g2_dev['events_rows'] + ev_g1_ex + g2_ex['events_rows'])
    opp_rows = g2_dev['opp_rows'] + g2_ex['opp_rows']
    ablation['outputs'] = {
        'events_rows': len(events_rows), 'opportunities_rows': len(opp_rows),
        'events_fields': EVENT_FIELDS, 'opportunities_fields': OPP_FIELDS,
    }
    if dry_run:
        blob = json.dumps(ablation, allow_nan=False, ensure_ascii=False, default=CM._default)
        print('dry-run ok elapsed=%.1fs events=%d opps=%d ablation_bytes=%d' % (
            ablation['elapsed_sec'], len(events_rows), len(opp_rows), len(blob)))
        print(json.dumps(decision, indent=2))
        return ablation, events_rows, opp_rows

    CM.dump_json(run / 'ablation.json', ablation)
    CM.dump_csv(run / 'events.csv', EVENT_FIELDS, events_rows)
    CM.dump_csv(run / 'opportunities.csv', OPP_FIELDS, opp_rows)

    # print compact summary
    print('02 factorial written to', run, 'elapsed=%.1fs' % ablation['elapsed_sec'])
    print('  group1 dev cells hit:', {c: round(g1_dev['cells'][c]['metrics']['hit'], 6)
                                      for c in GROUP1_CELLS})
    print('  group1 dev interaction:', g1_dev['interaction_effect'])
    print('  group1 dev hashes equal:', g1_dev['input_reading_hash'][
        'all_four_repair_input_hashes_equal_per_sequence'])
    print('  checkpoint dev cells hit:', {c: round(ck_res['cells'][c]['metrics']['hit'], 6)
                                          for c in CHECKPOINT_CELLS})
    print('  group2 dev fixed hit:', {m: round(g2_dev['modes']['fixed'][m]['rollback_default']
                                             ['metrics']['hit'], 6)
                                     for m in GROUP2_DEV_METHODS})
    print('  group2 dev online hit:', {m: round(g2_dev['modes']['online'][m]['rollback_default']
                                              ['metrics']['hit'], 6)
                                      for m in GROUP2_DEV_METHODS})
    print('  controlled dev:', {m: (round(ctrl_dev['methods'][m]['final_hit'], 4),
                                   round(ctrl_dev['methods'][m]['macro_f1'], 4))
                                for m in ('farmove', 'retest', 'calibrate', 'shallow', 'mi',
                                          'single_task', 'multi_task', 'proposed')})
    print('  exploratory group1 cells hit:', {c: round(g1_ex['cells'][c]['metrics']['hit'], 6)
                                              for c in GROUP1_CELLS})
    print('  decision:', json.dumps(decision, indent=2))
    return ablation, events_rows, opp_rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', required=True, choices=['dev'])
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    run(args.run, args.split, dry_run=args.dry_run)
