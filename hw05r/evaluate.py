"""HW-05R / 03-04 harness: dev room check, tune selection/freeze, formal blind test.

Writes only new files under results/hw05r_01/ in exclusive mode ('x'); never overwrites
existing outputs and never writes to hw05/ or results/hw05_02/. Policy decisions receive
only public readings, detector output, the selected probe reading and public parameters.
The task marker is revealed after the model submission; the independent scorer uses the
hidden true state and physical goal.
"""
import argparse
import html
import time
from pathlib import Path
import numpy as np

from hw05 import config as C
from hw05 import detect as DT
from hw05 import evaluate as E
from hw05 import repair as R
from hw05r import common as CM
from hw05r import factorial as F
from hw05r import tasks as T
from hw05r import policy as P

ROOT = CM.ROOT
PROTOCOL_REL = 'hw05r/protocol.json'
DEFAULT_RUN = 'results/hw05r_01'
STEPS = T.STEPS
WARMUP = T.WARMUP
SIG = T.SIG
DETECTOR = 'bocpd_mix'
PROBE_METHOD = 'multi_task'
BUDGET = 8
LAM = 0.0
LOWCONF = 0.7
TUNE_SEED = 86102
DEV_SEED = 86101
FORMAL_SEED = 86103
STRESS_SEED = 86104
BOOT_SEED = 86108
N_BOOT = 5000
PRIMARY_GROUPS = P.PRIMARY_GROUPS
CONTROL_ORDER = ['bma', 'never_commit', 'targeted_rb', 'mix_rb', 'fixed_conf',
                 'no_conservative', 'no_rollback']


def load_protocol():
    return CM.read_json(CM.check_path(PROTOCOL_REL))


def _shallow(proto):
    return dict(proto['source']['reused_hw05']['shallow'])


def _det_params(proto):
    return dict(proto['source']['reused_hw05']['detector_params'])


def build_traces(seqs, seed, proto, stress_sidx=0):
    readings = np.array([s['readings'] for s in seqs])
    det_out = DT.run_detector(DETECTOR, _det_params(proto)[DETECTOR], readings)
    shallow = _shallow(proto)
    traces = []
    for i, s in enumerate(seqs):
        det1d = {k: det_out[k][i] for k in ('p_change', 'p_out', 'alarm', 'commit',
                                            'suspicion', 'z')}
        if stress_sidx:
            ss = np.random.SeedSequence(seed, spawn_key=(9000 + int(stress_sidx), int(i), 2, 0, BUDGET))
        else:
            ss = np.random.SeedSequence(seed, spawn_key=(int(i), 2, 0, BUDGET))
        rng = np.random.default_rng(ss)
        traces.append(E.build_trace(s, det1d, PROBE_METHOD, BUDGET, LAM, shallow,
                                    LOWCONF, rng))
    return det_out, traces


def eval_methods(seqs, traces, method_params, methods, collect_detail=(), collect_cf=(),
                 keep_rows=False):
    """Evaluate methods on a split. Returns dict method -> metrics/stats/detail."""
    out = {}
    for m in methods:
        params = method_params.get(m, P.DEFAULT_PARAMS)
        stats = []
        per_seq = {}
        cf_all = []
        for s, tr in zip(seqs, traces):
            res = P.apply_policy(s, tr, m, params, collect_cf=(m in collect_cf))
            stats.append(res['stats'])
            if m in collect_detail or m in collect_cf:
                per_seq[int(s['idx'])] = {'rows': res['rows'], 'versions': res['versions'],
                                          'stats': res['stats']}
            if m in collect_cf:
                cf_all.extend(res.get('counterfactual', []))
        agg = P.aggregate_policy(stats)
        out[m] = {'metrics': agg, 'stats': stats,
                  'per_seq': per_seq if (m in collect_detail or m in collect_cf) else None,
                  'counterfactual': cf_all if m in collect_cf else None,
                  'params': params}
    return out


def _seq_vectors(stats):
    return P.seq_vectors(stats)


def _compact_method(res):
    m = dict(res['metrics'])
    return m


def _check_outputs_absent(run, names):
    existing = [n for n in names if (run / n).exists()]
    if existing:
        raise ValueError('refusing to overwrite existing outputs: ' + ', '.join(existing))


def _write_json_if(path, obj, write):
    if write:
        CM.dump_json(path, obj)


def _write_jsonl_if(path, rows, write):
    if write:
        CM.dump_jsonl(path, rows)


def _write_text_if(path, text, write):
    if write:
        CM.write_text(path, text)


def _run_ready(run_rel):
    run, src, audit, env = F._verify_run(run_rel)
    if not (run / 'ablation.json').is_file():
        raise ValueError('02 output missing in run directory: ablation.json')
    abl = CM.read_json(run / 'ablation.json')
    if 'decision' not in abl:
        raise ValueError('ablation.json missing decision')
    return run, src, audit, env


def _params_for(method, base_params, fixed_conf_thr):
    p = dict(base_params)
    if method == 'fixed_conf':
        p['fixed_conf_threshold'] = float(fixed_conf_thr)
    return p


def _dev_and_tune(proto, write=True, run_rel=DEFAULT_RUN):
    run, src, audit, env = _run_ready(run_rel)
    if write:
        _check_outputs_absent(run, ['dev_report.json', 'tune_report.json', 'frozen.json'])
    t_start = time.time()
    # ---------------- dev split: dedup + room check ----------------
    dev_seed = int(proto['seeds']['dev'])
    tune_seed = int(proto['seeds']['tune'])
    seqs_dev = T.make_split(dev_seed, int(proto['counts']['dev']))
    seqs_tune = T.make_split(tune_seed, int(proto['counts']['tune']))
    dedup = T.dedup_report({'dev': seqs_dev, 'tune': seqs_tune})
    if not dedup['ok']:
        raise ValueError('duplicate signatures in dev/tune: %r' % dedup['duplicates'][:3])
    t0 = time.time()
    _, traces_dev = build_traces(seqs_dev, dev_seed, proto)
    dev_trace_sec = time.time() - t0
    default_params = dict(P.DEFAULT_PARAMS)
    dev_methods = ['gated', 'bma', 'never_commit', 'two_step', 'fixed_conf',
                   'no_conservative', 'no_rollback', 'targeted_rb', 'mix_rb', 'true_goal']
    dev_params = {m: dict(default_params) for m in dev_methods}
    dev_res = eval_methods(seqs_dev, traces_dev, dev_params, dev_methods)
    dev_metrics = {m: _compact_method(dev_res[m]) for m in dev_methods}
    # room check: the strongest control on dev must not be at a zero-failure ceiling
    dev_control_primary = {m: dev_metrics[m]['primary_failure'] for m in dev_methods
                           if m != 'gated' and m != 'true_goal'}
    dev_strong_name = min(dev_control_primary, key=lambda k: (dev_control_primary[k], k))
    dev_room = bool(dev_control_primary[dev_strong_name] > 0.02)
    dev_report = {
        'split': 'dev', 'seed': dev_seed, 'n_sequences': len(seqs_dev),
        'dedup': dedup, 'trace_sec': dev_trace_sec,
        'baseline_candidate_default': 'gated',
        'strongest_control_on_dev': dev_strong_name,
        'strongest_control_primary_failure': dev_control_primary[dev_strong_name],
        'primary_failure_by_method': {m: dev_metrics[m]['primary_failure'] for m in dev_methods},
        'hit_by_method': {m: dev_metrics[m]['hit'] for m in dev_methods},
        'room_check_failure_gt_0_02': dev_room,
        'methods': dev_metrics,
        'elapsed_sec': time.time() - t_start,
    }
    _write_json_if(run / 'dev_report.json', dev_report, write)

    # ---------------- tune split: candidate grid + controls ----------------
    t0 = time.time()
    _, traces_tune = build_traces(seqs_tune, tune_seed, proto)
    tune_trace_sec = time.time() - t0
    grid = proto['policy']['tune_grid']
    grid_rows = []
    best = None
    best_key = None
    grid_params = {}
    for wc in grid['write_cost']:
        for rm in grid['rollback_margin']:
            par = dict(default_params)
            par['write_cost'] = float(wc)
            par['rollback_margin'] = float(rm)
            grid_params[(float(wc), float(rm))] = par
            res = eval_methods(seqs_tune, traces_tune, {'gated': par}, ['gated'])
            m = res['gated']['metrics']
            feasible = bool((m['stable_group_hit'] or 0.0) >= 0.98 and
                            m['stable_false_write_per100'] <= 2.0 and
                            (m['probe_count_mean'] or 0.0) <= BUDGET + 1e-9)
            row = {
                'write_cost': float(wc), 'rollback_margin': float(rm),
                'primary_failure': m['primary_failure'], 'primary_hit': m['primary_hit'],
                'hit': m['hit'], 'stable_group_hit': m['stable_group_hit'],
                'stable_false_write_per100': m['stable_false_write_per100'],
                'glitch_wrong_write_rate': m['glitch_wrong_write_rate'],
                'writes_per_seq': m['writes_per_seq'],
                'rollbacks_per_seq': m['rollbacks_per_seq'],
                'delay_physics_mean': m['delay_physics_mean'],
                'delay_camera_mean': m['delay_camera_mean'],
                'post_recovery_failure': m['post_recovery_failure'],
                'cost_mean': m['cost_mean'], 'probe_count_mean': m['probe_count_mean'],
                'feasible': feasible,
            }
            grid_rows.append(row)
            key = (-m['primary_hit'], -m['hit'], m['writes_per_seq'],
                   float(rm), float(wc))
            if feasible and (best_key is None or key < best_key):
                best_key = key
                best = row
    if best is None:
        raise RuntimeError('no feasible candidate configuration on tune')
    selected_params = dict(grid_params[(best['write_cost'], best['rollback_margin'])])
    sel_res = eval_methods(seqs_tune, traces_tune, {'gated': selected_params}, ['gated'])
    gated_m = sel_res['gated']['metrics']

    # fixed_conf threshold tuning on tune (shares selected rollback params)
    fc_rows = []
    fc_best = None
    fc_key = None
    for thr in grid['fixed_conf_threshold']:
        par = _params_for('fixed_conf', selected_params, thr)
        res = eval_methods(seqs_tune, traces_tune, {'fixed_conf': par}, ['fixed_conf'])
        m = res['fixed_conf']['metrics']
        feasible = bool((m['stable_group_hit'] or 0.0) >= 0.98 and
                        m['stable_false_write_per100'] <= 2.0)
        row = {'threshold': float(thr), 'primary_failure': m['primary_failure'],
               'primary_hit': m['primary_hit'], 'hit': m['hit'],
               'stable_group_hit': m['stable_group_hit'],
               'stable_false_write_per100': m['stable_false_write_per100'],
               'writes_per_seq': m['writes_per_seq'], 'feasible': feasible}
        fc_rows.append(row)
        key = (-m['primary_hit'], -m['hit'], m['writes_per_seq'], float(thr))
        if feasible and (fc_key is None or key < fc_key):
            fc_key = key
            fc_best = row
    if fc_best is None:
        fc_best = min(fc_rows, key=lambda r: r['primary_failure'])
    fc_thr = float(fc_best['threshold'])

    methods_tune = ['gated', 'two_step', 'fixed_conf', 'no_conservative', 'no_rollback',
                    'never_commit', 'targeted_rb', 'mix_rb', 'bma', 'true_goal']
    tune_params = {m: _params_for(m, selected_params, fc_thr) for m in methods_tune}
    tune_res = eval_methods(seqs_tune, traces_tune, tune_params, methods_tune)
    tune_metrics = {m: _compact_method(tune_res[m]) for m in methods_tune}
    tune_vectors = {m: _seq_vectors(tune_res[m]['stats']) for m in methods_tune}

    # simple method rule: keep two_step if it matches gated within 0.5pp
    two_m = tune_metrics['two_step']
    gated_primary = tune_metrics['gated']['primary_hit']
    two_step_matches = bool(two_m['primary_hit'] >= gated_primary - 0.005 and
                            (two_m['stable_group_hit'] or 0.0) >= 0.98 and
                            two_m['stable_false_write_per100'] <= 2.0)
    candidate_method = 'two_step' if two_step_matches else 'gated'
    cand_m = tune_metrics[candidate_method]

    # strongest fair control on tune
    control_names = [m for m in methods_tune if m not in (candidate_method, 'true_goal')]
    fair = []
    for m in control_names:
        mm = tune_metrics[m]
        ok = bool((mm['stable_group_hit'] or 0.0) >= (cand_m['stable_group_hit'] or 0.0) - 0.01 and
                  mm['stable_false_write_per100'] <= 2.0 and
                  (mm['probe_count_mean'] or 0.0) <= BUDGET + 1e-9)
        if ok:
            fair.append(m)
    if not fair:
        fair = control_names
    def _ctrl_key(m):
        mm = tune_metrics[m]
        return (-mm['primary_hit'], -mm['hit'], mm['writes_per_seq'],
                CONTROL_ORDER.index(m) if m in CONTROL_ORDER else 99)
    strongest_control = min(fair, key=_ctrl_key)

    # identity check: actions and writes of candidate vs every other method
    ident = {}
    cand_rows_by_seq = {}
    for s, tr in zip(seqs_tune, traces_tune):
        res = P.apply_policy(s, tr, candidate_method, tune_params[candidate_method])
        cand_rows_by_seq[int(s['idx'])] = res['rows']
    for m in methods_tune:
        if m == candidate_method:
            continue
        same_actions = 0
        same_writes = 0
        total = 0
        for s, tr in zip(seqs_tune, traces_tune):
            res = P.apply_policy(s, tr, m, tune_params[m])
            r2 = res['rows']
            r1 = cand_rows_by_seq[int(s['idx'])]
            for a, b in zip(r1, r2):
                if not a['scored']:
                    continue
                total += 1
                if a['action'] == b['action']:
                    same_actions += 1
                if (a['committed'] == b['committed'] and a['rule'] == b['rule'] and
                        a['rollback'] == b['rollback'] and
                        abs(a['model']['pW'] - b['model']['pW']) <= 1e-12 and
                        abs(a['model']['eW'] - b['model']['eW']) <= 1e-12 and
                        abs(a['model']['a'] - b['model']['a']) <= 1e-12 and
                        abs(a['model']['s'] - b['model']['s']) <= 1e-12):
                    same_writes += 1
        ident[m] = {'scored_steps': total, 'action_equal': same_actions,
                    'action_equal_frac': same_actions / max(total, 1),
                    'write_chain_equal': same_writes,
                    'write_chain_equal_frac': same_writes / max(total, 1),
                    'identical_actions': bool(same_actions == total),
                    'identical_actions_and_writes': bool(same_actions == total and same_writes == total)}
    identical_to = [m for m, v in ident.items() if v['identical_actions']]
    identical_full_to = [m for m, v in ident.items() if v['identical_actions_and_writes']]
    incremental_terminated = bool(len(identical_to) > 0)

    # overly conservative stop rule
    overly_conservative = bool(
        cand_m['writes_per_seq'] < 0.2 or
        cand_m['primary_failure'] > tune_metrics[strongest_control]['primary_failure'] + 0.02 or
        (cand_m['delay_physics_mean'] is not None and cand_m['delay_physics_mean'] > 8.0) or
        (cand_m['delay_camera_mean'] is not None and cand_m['delay_camera_mean'] > 8.0))
    ties_control = bool(abs(cand_m['primary_failure'] -
                            tune_metrics[strongest_control]['primary_failure']) < 1e-12)

    tune_report = {
        'split': 'tune', 'seed': tune_seed, 'n_sequences': len(seqs_tune),
        'trace_sec': tune_trace_sec,
        'candidate_grid': grid_rows,
        'selected_params': selected_params,
        'selected_gated_metrics': gated_m,
        'fixed_conf_tuning': fc_rows, 'fixed_conf_threshold': fc_thr,
        'simple_method_rule': {
            'two_step_primary_hit': two_m['primary_hit'],
            'gated_primary_hit': gated_primary,
            'matched': two_step_matches,
            'kept_simple_method': candidate_method if two_step_matches else None,
        },
        'candidate_method': candidate_method,
        'strongest_control': strongest_control,
        'strongest_control_primary_failure': tune_metrics[strongest_control]['primary_failure'],
        'candidate_primary_failure': cand_m['primary_failure'],
        'ties_strongest_control': ties_control,
        'identity_check': ident,
        'identical_actions_to': identical_to,
        'identical_actions_and_writes_to': identical_full_to,
        'incremental_claim_terminated': incremental_terminated,
        'overly_conservative_stop': overly_conservative,
        'methods': tune_metrics,
        'seq_vectors': tune_vectors,
        'selection_basis': {
            'dev_room': dev_room,
            'candidate_selection': ('max primary_hit; tie-break higher 68-step hit, '
                                    'fewer writes_per_seq, smaller rollback_margin, smaller write_cost'),
            'simple_method_rule': 'two_step kept if primary_hit >= gated - 0.005 and feasible',
            'strongest_control_rule': ('max primary_hit among feasible fair controls; tie-break '
                                       'fewer writes then priority order'),
            'candidate_params': selected_params,
            'fixed_conf_threshold': fc_thr,
        },
        'elapsed_sec': time.time() - t_start,
    }
    _write_json_if(run / 'tune_report.json', tune_report, write)

    frozen = None
    if not overly_conservative:
        frozen = {
            'protocol_version': proto['protocol_version'],
            'protocol_sha256': CM.sha(CM.check_path(PROTOCOL_REL)),
            'code_sha256': {
                'hw05r': CM.hw05r_digests(),
                'hw05': CM.code_digests(),
            },
            'seeds': proto['seeds'], 'counts': proto['counts'],
            'task_generator': proto['task_generator'],
            'methods': methods_tune,
            'costs': {
                'probe_spec': C.CFG['design']['probe_spec'],
                'probe_cost_cfg': C.CFG['design']['cost'],
                'budget_main': BUDGET,
                'write_cost': selected_params['write_cost'],
                'rollback_margin': selected_params['rollback_margin'],
                'fixed_conf_threshold': fc_thr,
            },
            'selected_params': selected_params,
            'fixed_conf_threshold': fc_thr,
            'candidate_method': candidate_method,
            'strongest_fair_control': strongest_control,
            'selection_basis': tune_report['selection_basis'],
            'dev_room': dev_room,
            'dev_strongest_control': dev_strong_name,
            'dev_strongest_control_primary_failure': dev_control_primary[dev_strong_name],
            'tune_primary': {
                'candidate_method': candidate_method,
                'candidate_primary_failure': cand_m['primary_failure'],
                'candidate_hit': cand_m['hit'],
                'strongest_control': strongest_control,
                'strongest_control_primary_failure':
                    tune_metrics[strongest_control]['primary_failure'],
                'ties_strongest_control': ties_control,
            },
            'identity_check_summary': {
                'identical_actions_to': identical_to,
                'identical_actions_and_writes_to': identical_full_to,
                'incremental_claim_terminated': incremental_terminated,
                'two_step_matches_gated': two_step_matches,
            },
            'file_digests': {
                'dev_report.json': CM.sha(run / 'dev_report.json') if write else None,
                'tune_report.json': CM.sha(run / 'tune_report.json') if write else None,
                'protocol.json': CM.sha(CM.check_path(PROTOCOL_REL)),
            },
            'frozen_at_elapsed_sec': time.time() - t_start,
        }
        _write_json_if(run / 'frozen.json', frozen, write)
    return {'dev_report': dev_report, 'tune_report': tune_report, 'frozen': frozen,
            'run_rel': run_rel, 'write': write}


def check_frozen(run, proto):
    if not (run / 'frozen.json').is_file():
        raise ValueError('frozen.json missing; run --split tune first')
    frozen = CM.read_json(run / 'frozen.json')
    cur_proto = CM.sha(CM.check_path(PROTOCOL_REL))
    if cur_proto != frozen['protocol_sha256']:
        raise ValueError('protocol changed after freeze')
    cur_r = CM.hw05r_digests()
    if cur_r != frozen['code_sha256']['hw05r']:
        raise ValueError('hw05r code changed after freeze')
    cur_5 = CM.code_digests()
    if cur_5 != frozen['code_sha256']['hw05']:
        raise ValueError('hw05 read-only code changed after freeze')
    return frozen


def _collect_rows(res, method, rows_out):
    for idx, d in res['per_seq'].items():
        for r in d['rows']:
            row = dict(r)
            row['method'] = method
            rows_out.append(row)


def _collect_versions(res, method, out):
    for idx, d in res['per_seq'].items():
        for v in d['versions']:
            row = dict(v)
            row['method'] = method
            row['seq'] = int(idx)
            out.append(row)


def _action_signature(rows):
    out = []
    for r in rows:
        if not r.get('scored'):
            continue
        out.append((r['method'], r['seq'], r['step'], r['action'], bool(r['committed']),
                    r['rule'], bool(r['rollback']), bool(r['hit'])))
    return out


def _strip_rows_for_json(rows):
    return rows


def _replay_case(seqs_by_idx, results, candidate_method, stats, kind):
    """Select one replay case of the requested kind from candidate per-sequence results."""
    order = sorted(stats, key=lambda s: (s['group'], s['seq']))
    chosen = None
    if kind == 'fixed_correct':
        cands = [s for s in order if s['group'] in PRIMARY_GROUPS and s['writes_total'] >= 1
                 and (s['primary_hit'] or 0.0) >= 0.95
                 and ((s['delay_physics_mean'] is not None and s['delay_physics_mean'] <= 2.0)
                      or (s['delay_camera_mean'] is not None and s['delay_camera_mean'] <= 2.0))]
        chosen = cands[0] if cands else None
    elif kind == 'wrong_write':
        cands = [s for s in order if (s['glitch_wrong_writes'] or 0) > 0 or
                 (s['s_physics_writes'] or 0) > 0 or (s['w_camera_writes'] or 0) > 0]
        cands.sort(key=lambda s: (-(s['glitch_wrong_writes'] or 0), -(s['s_physics_writes'] or 0),
                                  -(s['w_camera_writes'] or 0), s['seq']))
        chosen = cands[0] if cands else None
    elif kind == 'deferred':
        # find a step where the gate deferred a long-term write while the step still acted
        for s in order:
            if s['group'] not in PRIMARY_GROUPS:
                continue
            d = results['per_seq'][s['seq']]
            for r in d['rows']:
                if not r['scored']:
                    continue
                g = r.get('gate')
                if isinstance(g, dict) and g.get('selected') is None and g.get('gates'):
                    chosen = s
                    break
            if chosen is not None:
                break
    elif kind == 'recovered':
        cands = [s for s in order if (s['rollbacks_total'] or 0) > 0 and
                 s['post_recovery_failure'] is not None and
                 s['post_recovery_failure'] <= 0.1]
        chosen = cands[0] if cands else None
    if chosen is None:
        chosen = order[0]
    idx = int(chosen['seq'])
    seq = seqs_by_idx[idx]
    d = results['per_seq'][idx]
    rows = [dict(r) for r in d['rows']]
    versions = [dict(v) for v in d['versions']]
    case = {
        'kind': kind, 'seq': idx, 'group': seq['group'], 'baseline': seq.get('baseline'),
        'stress': seq.get('stress', 'main'), 'delta': seq.get('delta'),
        'delta2': seq.get('delta2'),
        'events': seq['events'],
        'states': ''.join(seq['states']),
        'glitch_steps': [i for i, v in enumerate(seq['glitch']) if v],
        'readings': [float(v) for v in seq['readings']],
        'goal_cam': [float(v) for v in seq['goal_cam']],
        'goal_true': [float(v) for v in seq['goals']],
        'stats': chosen,
        'versions': versions,
        'rows': rows,
    }
    if kind == 'deferred':
        for r in rows:
            g = r.get('gate')
            if isinstance(g, dict) and g.get('selected') is None and g.get('gates'):
                case['deferred_step'] = {
                    'step': r['step'], 'state': r['state'], 'y': r['y'],
                    'p_ph': r['p_ph'], 'gate': g, 'act_source': r['act_source'],
                    'action': r['action'], 'hit': r['hit'], 'model': r['model'],
                    'probe': r['probe'], 'probe_reading': r['probe_reading'],
                }
                break
    if kind == 'wrong_write':
        glitch_windows = set()
        for e in seq['events']:
            if e['type'] == 'glitch':
                tg = int(e['step'])
                glitch_windows |= set(range(tg, min(tg + 3, STEPS)))
        wrong = []
        for r in rows:
            if not r['committed'] or r['rule'] == 'rollback':
                continue
            st = r['state']
            is_wrong = (r['step'] in glitch_windows or
                        (st in ('S', 'S1') and r['rule'] in ('physics', 'joint')) or
                        (st in ('W', 'W2') and r['rule'] in ('camera', 'mix')))
            if is_wrong:
                wrong.append(r)
        case['wrong_steps'] = [{'step': r['step'], 'state': r['state'], 'glitch': r['glitch'],
                                'rule': r['rule'], 'model': r['model'],
                                'gate': r['gate']} for r in wrong[:6]]
    if kind == 'recovered':
        rbs = [r for r in rows if r['rollback']]
        case['rollback_steps'] = [{'step': r['step'], 'y': r['y'],
                                   'evidence': r['rollback_evidence'],
                                   'model_after': r['model']} for r in rbs]
        for rb in rbs:
            t_rb = rb['step']
            after = [r['hit'] for r in rows if r['step'] >= t_rb]
            before = [r['hit'] for r in rows if t_rb - 5 <= r['step'] < t_rb]
            rb['post_rollback_hit'] = float(np.mean(after)) if after else None
            rb['pre_rollback_5_hit'] = float(np.mean(before)) if before else None
    return case


def _write_replay_html(path, replay, write):
    if not write:
        return
    parts = ['<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<title>HW-05R 回放</title><style>',
             'body{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f7f8fa;color:#1f2328;}',
             'h1{font-size:22px} h2{font-size:18px;margin-top:28px}',
             'table{border-collapse:collapse;width:100%;background:#fff;margin:8px 0 16px;}',
             'th,td{border:1px solid #d0d7de;padding:4px 6px;font-size:12px;text-align:left;vertical-align:top;}',
             'th{background:#eef1f4;} .ok{color:#1a7f37;font-weight:600} .bad{color:#cf222e;font-weight:600}',
             'code{font-size:12px} pre{background:#fff;border:1px solid #d0d7de;padding:8px;overflow:auto;font-size:12px;}',
             '</style></head><body>',
             '<h1>HW-05R 独立回放（改对 / 误改 / 暂缓 / 恢复）</h1>',
             '<p>候选方法：<code>%s</code>；对照：<code>%s</code>。数据来自正式盲测（种子 %s）。</p>' % (
                 html.escape(str(replay.get('candidate_method'))),
                 html.escape(str(replay.get('control_method'))),
                 html.escape(str(replay.get('formal_seed'))))]
    titles = {'fixed_correct': '案例一：改对', 'wrong_write': '案例二：误改',
              'deferred': '案例三：暂缓', 'recovered': '案例四：恢复'}
    for kind in ('fixed_correct', 'wrong_write', 'deferred', 'recovered'):
        c = replay['cases'][kind]
        parts.append('<h2>%s（序列 %d，%s，基线 %s）</h2>' % (
            titles[kind], c['seq'], html.escape(str(c['group'])),
            html.escape(str(c.get('baseline')))))
        parts.append('<p>事件：%s；状态：<code>%s</code></p>' % (
            html.escape(str(c['events'])), html.escape(c['states'])))
        if kind == 'deferred' and 'deferred_step' in c:
            ds = c['deferred_step']
            parts.append('<p>暂缓步 t=%d，状态 %s，读数 %.4f，探针 %s，行动来源 %s，命中 %s</p>' % (
                ds['step'], ds['state'], ds['y'], ds['probe'], ds['act_source'], ds['hit']))
            parts.append('<pre>%s</pre>' % html.escape(str(ds['gate'])))
        if kind == 'wrong_write':
            parts.append('<pre>%s</pre>' % html.escape(str(c.get('wrong_steps'))))
        if kind == 'recovered':
            parts.append('<pre>%s</pre>' % html.escape(str(c.get('rollback_steps'))))
        parts.append('<table><tr><th>t</th><th>state</th><th>y</th><th>probe</th>'
                     '<th>p_ph</th><th>model</th><th>committed/rule</th><th>rollback</th>'
                     '<th>act source</th><th>action</th><th>hit</th></tr>')
        for r in c['rows']:
            if not r['scored'] and r['step'] < 12:
                continue
            parts.append('<tr><td>%d</td><td>%s</td><td>%.4f</td><td>%s</td><td>%s</td>'
                         '<td>pW=%.2f eW=%.3f a=%.3f s=%.3f</td><td>%s/%s</td><td>%s</td>'
                         '<td>%s</td><td>%d</td><td class="%s">%s</td></tr>' % (
                             r['step'], html.escape(str(r['state'])), r['y'],
                             html.escape(str(r['probe'])),
                             html.escape(str([round(v, 2) for v in r['p_ph']])),
                             r['model']['pW'], r['model']['eW'], r['model']['a'], r['model']['s'],
                             'yes' if r['committed'] else 'no', html.escape(str(r['rule'])),
                             'yes' if r['rollback'] else 'no', html.escape(str(r['act_source'])),
                             r['action'], 'ok' if r['hit'] else 'bad', 'hit' if r['hit'] else 'miss'))
        parts.append('</table>')
    parts.append('</body></html>')
    CM.write_text(path, '\n'.join(parts))


def run_formal(run_rel=DEFAULT_RUN, write=True):
    run = CM.existing_run(run_rel)
    proto = load_protocol()
    frozen = check_frozen(run, proto)
    formal_names = ['metrics.json', 'actions.jsonl', 'versions.jsonl',
                    'counterfactual.jsonl', 'replay.json', 'replay.html']
    if write:
        _check_outputs_absent(run, formal_names)
    t_start = time.time()
    candidate = frozen['candidate_method']
    control = frozen['strongest_fair_control']
    selected_params = dict(frozen['selected_params'])
    fc_thr = float(frozen['fixed_conf_threshold'])
    methods_all = list(frozen['methods'])
    tune_params = {m: _params_for(m, selected_params, fc_thr) for m in methods_all}

    formal_seed = int(frozen['seeds']['formal'])
    n_formal = int(frozen['counts']['formal_total'])
    seqs = T.make_split(formal_seed, n_formal)
    # dedup against dev and tune and within formal
    seqs_dev = T.make_split(int(frozen['seeds']['dev']), int(frozen['counts']['dev']))
    seqs_tune = T.make_split(int(frozen['seeds']['tune']), int(frozen['counts']['tune']))
    dedup = T.dedup_report({'dev': seqs_dev, 'tune': seqs_tune, 'formal': seqs})
    if not dedup['ok']:
        raise ValueError('duplicate signatures in formal split: %r' % dedup['duplicates'][:3])
    t0 = time.time()
    det_out, traces = build_traces(seqs, formal_seed, proto)
    trace_sec = time.time() - t0
    detail_methods = [candidate]
    if control not in detail_methods:
        detail_methods.append(control)
    t0 = time.time()
    res = eval_methods(seqs, traces, tune_params, methods_all,
                       collect_detail=detail_methods, collect_cf=[candidate])
    eval_sec = time.time() - t0
    metrics = {m: _compact_method(res[m]) for m in methods_all}
    vectors = {m: _seq_vectors(res[m]['stats']) for m in methods_all}

    # primary comparison on recover groups
    cand_vec = vectors[candidate]
    ctrl_vec = vectors[control]
    cand_fail = [cand_vec['primary_failure'][i] for i, g in enumerate(cand_vec['groups'])
                 if g in PRIMARY_GROUPS]
    ctrl_fail = [ctrl_vec['primary_failure'][i] for i, g in enumerate(ctrl_vec['groups'])
                 if g in PRIMARY_GROUPS]
    rec_groups = [g for g in cand_vec['groups'] if g in PRIMARY_GROUPS]
    boot = P.stratified_bootstrap_failure(ctrl_fail, cand_fail, rec_groups,
                                          n_boot=N_BOOT, seed=BOOT_SEED)
    thr = proto['formal_thresholds']
    cand_m = metrics[candidate]
    ctrl_m = metrics[control]
    stable_drop = float((ctrl_m['stable_group_hit'] or 0.0) - (cand_m['stable_group_hit'] or 0.0))
    checks = {
        'delta_ge_min': bool(boot['diff'] >= float(thr['min_delta_failure_reduction'])),
        'ci_lower_gt_zero': bool(boot['lo'] > float(thr['bootstrap_ci_lower_gt'])),
        'stable_hit_drop_le_limit': bool(stable_drop <= float(thr['stable_group_hit_drop_limit'])),
        'stable_false_write_le_limit': bool(cand_m['stable_false_write_per100'] <=
                                            float(thr['stable_false_write_per100_limit'])),
        'budget_not_increased': bool((cand_m['probe_count_mean'] or 0.0) <=
                                     (ctrl_m['probe_count_mean'] or 0.0) + 1e-9 and
                                     (cand_m['probe_count_mean'] or 0.0) <= BUDGET + 1e-9),
        'cost_not_increased': bool((cand_m['cost_mean'] or 0.0) <=
                                   (ctrl_m['cost_mean'] or 0.0) + 1e-12),
    }
    primary = {
        'metric': proto['primary_metric']['name'],
        'candidate': candidate, 'control': control,
        'candidate_primary_failure': cand_m['primary_failure'],
        'control_primary_failure': ctrl_m['primary_failure'],
        'candidate_primary_hit': cand_m['primary_hit'],
        'control_primary_hit': ctrl_m['primary_hit'],
        'diff_failure_reduction': boot['diff'],
        'ci95': [boot['lo'], boot['hi']],
        'bootstrap': boot,
        'group_diffs': dict(zip(P.PRIMARY_GROUPS, boot['group_diffs'])),
        'candidate_by_group': {g: cand_m['by_group'][g]['primary_failure']
                               for g in P.PRIMARY_GROUPS},
        'control_by_group': {g: ctrl_m['by_group'][g]['primary_failure']
                             for g in P.PRIMARY_GROUPS},
        'candidate_hit_68': cand_m['hit'], 'control_hit_68': ctrl_m['hit'],
        'candidate_cost_mean': cand_m['cost_mean'], 'control_cost_mean': ctrl_m['cost_mean'],
        'candidate_probe_mean': cand_m['probe_count_mean'],
        'control_probe_mean': ctrl_m['probe_count_mean'],
        'stable_hit_drop': stable_drop,
        'candidate_stable_false_write_per100': cand_m['stable_false_write_per100'],
        'candidate_stable_alarm_per100': cand_m['stable_alarm_per100'],
        'checks': checks, 'passed': bool(all(checks.values())),
        'thresholds': thr,
    }

    # stress groups (seed 86104, separate substreams by mechanism)
    stress = {}
    stress_methods = [candidate]
    if control not in stress_methods:
        stress_methods.append(control)
    stress_all_stats = {m: [] for m in stress_methods}
    t0 = time.time()
    for si, mech in enumerate(T.STRESS_MECH):
        sseqs = T.make_split(int(frozen['seeds']['stress']),
                             int(frozen['counts']['stress_per_mechanism']), stress=mech)
        _, straces = build_traces(sseqs, int(frozen['seeds']['stress']), proto, stress_sidx=si + 1)
        sres = eval_methods(sseqs, straces, tune_params, stress_methods)
        stress[mech] = {m: _compact_method(sres[m]) for m in stress_methods}
        for m in stress_methods:
            stress_all_stats[m].extend(sres[m]['stats'])
    stress_pooled = {m: P.aggregate_policy(stress_all_stats[m]) for m in stress_methods}
    stress_sec = time.time() - t0

    # write per-step actions, version chains and counterfactual scores
    actions = []
    versions = []
    for m in detail_methods:
        _collect_rows(res[m], m, actions)
        _collect_versions(res[m], m, versions)
    cf_rows = list(res[candidate]['counterfactual'] or [])
    for row in cf_rows:
        row['method'] = candidate
    _write_jsonl_if(run / 'actions.jsonl', actions, write)
    _write_jsonl_if(run / 'versions.jsonl', versions, write)
    _write_jsonl_if(run / 'counterfactual.jsonl', cf_rows, write)

    # replay cases
    seqs_by_idx = {int(s['idx']): s for s in seqs}
    cand_stats = res[candidate]['stats']
    cases = {}
    for kind in ('fixed_correct', 'wrong_write', 'deferred', 'recovered'):
        cases[kind] = _replay_case(seqs_by_idx, res[candidate], candidate, cand_stats, kind)
    replay = {
        'protocol_version': proto['protocol_version'],
        'formal_seed': formal_seed,
        'candidate_method': candidate, 'control_method': control,
        'candidate_params': selected_params,
        'cases': cases,
    }
    _write_json_if(run / 'replay.json', replay, write)
    _write_replay_html(run / 'replay.html', replay, write)

    negative = metrics['true_goal']
    metrics_out = {
        'protocol_version': proto['protocol_version'],
        'protocol_sha256': frozen['protocol_sha256'],
        'frozen_sha256': CM.sha(run / 'frozen.json'),
        'code_sha256': frozen['code_sha256'],
        'seeds': frozen['seeds'], 'counts': frozen['counts'],
        'candidate_method': candidate,
        'strongest_fair_control': control,
        'selected_params': selected_params,
        'fixed_conf_threshold': fc_thr,
        'dedup': dedup,
        'trace_sec': trace_sec, 'eval_sec': eval_sec, 'stress_sec': stress_sec,
        'primary': primary,
        'method_matrix': metrics,
        'seq_vectors': vectors,
        'negative_control_true_goal': {
            'primary_failure': negative['primary_failure'],
            'hit': negative['hit'],
            'by_group_primary_failure': {g: negative['by_group'][g]['primary_failure']
                                         for g in P.PRIMARY_GROUPS},
        },
        'stress': {
            'by_mechanism': stress, 'pooled': stress_pooled,
            'candidate': candidate, 'control': control,
        },
        'replay_cases': {k: {'seq': v['seq'], 'group': v['group'], 'baseline': v['baseline']}
                         for k, v in cases.items()},
        'elapsed_sec': time.time() - t_start,
    }
    _write_json_if(run / 'metrics.json', metrics_out, write)
    return {'metrics': metrics_out, 'replay': replay, 'res': res, 'write': write}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=DEFAULT_RUN)
    ap.add_argument('--split', required=True, choices=['tune', 'formal'])
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    write = not args.dry_run
    if args.split == 'tune':
        res = _dev_and_tune(load_protocol(), write=write, run_rel=args.run)
        tr = res['tune_report']
        print('tune', 'written' if write else 'dry-run', 'to', args.run,
              'candidate=', tr['candidate_method'], 'control=', tr['strongest_control'],
              'primary_fail cand=%.4f ctrl=%.4f' % (
                  tr['candidate_primary_failure'], tr['strongest_control_primary_failure']),
              'ties=', tr['ties_strongest_control'],
              'identical=', tr['identical_actions_to'],
              'stop=', tr['overly_conservative_stop'],
              'elapsed=%.1fs' % tr['elapsed_sec'])
        print('selected params', tr['selected_params'], 'fixed_conf_thr', tr['fixed_conf_threshold'])
        print('dev room', tr['selection_basis']['dev_room'],
              'dev strongest', res['dev_report']['strongest_control_on_dev'],
              'dev primary', res['dev_report']['strongest_control_primary_failure'])
    else:
        res = run_formal(args.run, write=write)
        m = res['metrics']
        p = m['primary']
        print('formal', 'written' if write else 'dry-run', 'to', args.run,
              'candidate=', p['candidate'], 'control=', p['control'])
        print('  primary failure cand=%.4f ctrl=%.4f diff=%.4f ci=[%.4f, %.4f] passed=%s' % (
            p['candidate_primary_failure'], p['control_primary_failure'],
            p['diff_failure_reduction'], p['ci95'][0], p['ci95'][1], p['passed']))
        print('  checks', p['checks'])
        print('  elapsed=%.1fs' % m['elapsed_sec'])


if __name__ == '__main__':
    main()
