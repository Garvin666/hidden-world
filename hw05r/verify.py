"""HW-05R / 04 verification: independent recomputation and reproducibility record.

Run after the formal stage:
    python -B -X utf8 -m hw05r.verify --run results/hw05r_01

Writes only three new files into the run directory (exclusive mode, refuses overwrite):
  test_log.txt, verify.json, SHA256SUMS.txt
It never modifies hw05/, results/hw05_02/ or any earlier HW-05R output.
"""
import argparse
import datetime
import sys
import time
import traceback
from pathlib import Path
import numpy as np

from hw05 import config as C
from hw05 import belief as B
from hw05 import evaluate as E
from hw05 import world as W
from hw05r import common as CM
from hw05r import tasks as T
from hw05r import policy as P
from hw05r import evaluate as EV
from hw05r import factorial as F
from hw05r import selftest as ST

DEFAULT_RUN = 'results/hw05r_01'
L0 = float(C.L0)
PROBE_NAMES = list(C.PROBE_NAMES)
IMPULSES = E.IMPULSES
REQUIRED = [
    'env.json', 'audit.json', 'per_event.csv', 'errors.md', 'ablation.json',
    'events.csv', 'opportunities.csv', 'dev_report.json', 'tune_report.json',
    'frozen.json', 'metrics.json', 'actions.jsonl', 'versions.jsonl',
    'counterfactual.jsonl', 'replay.json', 'replay.html',
]
OUTPUTS = ['verify.json', 'test_log.txt', 'SHA256SUMS.txt']
ALLOWED_RULES = {'physics', 'camera', 'joint', 'mix'}


class Checker:
    def __init__(self):
        self.items = {}

    def check(self, name, cond, detail=''):
        ok = bool(cond)
        self.items[name] = {'ok': ok, 'detail': str(detail)[:800]}
        return ok

    @property
    def passed(self):
        return all(v['ok'] for v in self.items.values())


def _close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return a == b


def _event_steps(seq):
    steps = set()
    for e in seq['events']:
        if e['type'] in ('onset', 'recovery'):
            tau = int(e['step'])
            steps |= set(range(tau, min(tau + 5, T.STEPS)))
    return steps


def _recompute_seq_stats(seq, rows):
    scored = [r for r in rows if r['scored']]
    ev_steps = _event_steps(seq)
    primary_hits = [bool(r['hit']) for r in scored if r['step'] in ev_steps]
    primary_hit = float(np.mean(primary_hits)) if primary_hits else None
    primary_failure = (1.0 - primary_hit) if primary_hit is not None else None
    hit = float(np.mean([bool(r['hit']) for r in scored])) if scored else 0.0
    stable_group_hit = hit if seq['group'] == 'stable' else None
    stable_rows = [r for r in scored if r['state'] == 'N' and not r['glitch']
                   and r['step'] not in ev_steps]
    stable_n = len(stable_rows)
    stable_hit = float(np.mean([bool(r['hit']) for r in stable_rows])) if stable_rows else None
    stable_false_writes = sum(1 for r in stable_rows if r['committed'] and r['rule'] != 'rollback')
    stable_alarms = sum(1 for r in stable_rows if r['alarm'])
    glitch_events = [int(e['step']) for e in seq['events'] if e['type'] == 'glitch']
    glitch_wrong = 0
    for tg in glitch_events:
        if 0 <= tg < T.STEPS:
            if any(rows[tt]['committed'] and rows[tt]['rule'] != 'rollback'
                   for tt in range(tg, min(tg + 3, T.STEPS))):
                glitch_wrong += 1
    s_steps = [r for r in scored if r['state'] in ('S', 'S1')]
    w_steps = [r for r in scored if r['state'] in ('W', 'W2')]
    s_phys = sum(1 for r in s_steps if r['committed'] and r['rule'] in ('physics', 'joint'))
    s_cam = sum(1 for r in s_steps if r['committed'] and r['rule'] in ('camera', 'mix'))
    w_phys = sum(1 for r in w_steps if r['committed'] and r['rule'] in ('physics', 'joint'))
    w_cam = sum(1 for r in w_steps if r['committed'] and r['rule'] in ('camera', 'mix'))
    o_wrong = sum(1 for r in scored if r['glitch'] and r['committed'] and r['rule'] != 'rollback')
    # delays at change/recovery events
    delays = {'physics': [], 'camera': [], 'default': []}
    for e in seq['events']:
        if e['type'] not in ('onset', 'recovery'):
            continue
        tau = int(e['step'])
        if tau >= T.STEPS:
            continue
        st = seq['states'][tau]
        kind = 'physics' if st in ('W', 'W2') else ('camera' if st in ('S', 'S1') else 'default')
        for s in range(tau, min(tau + 20, T.STEPS)):
            if P._match_target(rows[s]['model'], kind, seq['world'], st):
                delays[kind].append(int(s - tau))
                break
    post_rec = []
    rec_events = sorted(int(e['step']) for e in seq['events'] if e['type'] == 'recovery')
    onset_events = sorted(int(e['step']) for e in seq['events'] if e['type'] == 'onset')
    for tau in rec_events:
        nxt = min([o for o in onset_events if o > tau] + [T.STEPS])
        rr = [bool(r['hit']) for r in rows if tau <= r['step'] < nxt]
        if rr:
            post_rec.append(1.0 - float(np.mean(rr)))
    commits = [r for r in scored if r['committed'] and r['rule'] != 'rollback']
    rollbacks = [r for r in scored if r['rollback']]
    commits_by_rule = {}
    for r in commits:
        commits_by_rule[r['rule']] = commits_by_rule.get(r['rule'], 0) + 1
    return {
        'seq': int(seq['idx']), 'group': seq['group'], 'stress': seq.get('stress', 'main'),
        'baseline': seq.get('baseline'), 'n_scored': len(scored), 'hit': hit,
        'primary_hit': primary_hit, 'primary_failure': primary_failure,
        'stable_group_hit': stable_group_hit, 'stable_state_hit': stable_hit,
        'stable_state_n': stable_n, 'stable_false_writes': int(stable_false_writes),
        'stable_false_write_per100': 100.0 * stable_false_writes / max(stable_n, 1),
        'stable_alarms': int(stable_alarms),
        'stable_alarm_per100': 100.0 * stable_alarms / max(stable_n, 1),
        'n_glitches': len(glitch_events), 'glitch_wrong_writes': int(glitch_wrong),
        'glitch_wrong_write_rate': (glitch_wrong / max(len(glitch_events), 1)) if glitch_events else None,
        'glitch_error_duration_mean': 0.0,
        's_state_steps': len(s_steps), 's_physics_writes': int(s_phys),
        's_camera_writes': int(s_cam),
        's_physics_write_per100': 100.0 * s_phys / max(len(s_steps), 1),
        'w_state_steps': len(w_steps), 'w_physics_writes': int(w_phys),
        'w_camera_writes': int(w_cam),
        'w_camera_write_per100': 100.0 * w_cam / max(len(w_steps), 1),
        'o_wrong_writes': int(o_wrong),
        'delay_physics': delays['physics'], 'delay_camera': delays['camera'],
        'delay_default': delays['default'],
        'delay_physics_mean': float(np.mean(delays['physics'])) if delays['physics'] else None,
        'delay_camera_mean': float(np.mean(delays['camera'])) if delays['camera'] else None,
        'delay_default_mean': float(np.mean(delays['default'])) if delays['default'] else None,
        'post_recovery_failure': float(np.mean(post_rec)) if post_rec else None,
        'writes_total': len(commits), 'rollbacks_total': len(rollbacks),
        'commits_by_rule': commits_by_rule,
        'probe_count': sum(1 for r in rows if r['probe'] != 'skip'),
        'cost': float(sum(float(r['cost']) for r in rows)),
    }


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _aggregate_recomputed(stats_list):
    n = len(stats_list)
    by_group = {}
    for g in sorted(set(s['group'] for s in stats_list)):
        ss = [s for s in stats_list if s['group'] == g]
        by_group[g] = {
            'n_sequences': len(ss),
            'hit': _mean([s['hit'] for s in ss]),
            'primary_failure': _mean([s['primary_failure'] for s in ss]),
            'primary_hit': _mean([s['primary_hit'] for s in ss]),
            'stable_group_hit': _mean([s['stable_group_hit'] for s in ss]),
            'cost_mean': _mean([s['cost'] for s in ss]),
            'probe_count_mean': _mean([s['probe_count'] for s in ss]),
        }
    rec = [by_group[g] for g in P.PRIMARY_GROUPS if g in by_group]
    if len(rec) == len(P.PRIMARY_GROUPS):
        primary_failure = float(np.mean([g['primary_failure'] for g in rec]))
        primary_hit = float(np.mean([g['primary_hit'] for g in rec]))
    else:
        primary_failure = primary_hit = None
    stable_group_vals = [s['stable_group_hit'] for s in stats_list
                         if s['group'] == 'stable' and s['stable_group_hit'] is not None]
    stable_state_n = int(sum(s['stable_state_n'] for s in stats_list))
    stable_false_writes = int(sum(s['stable_false_writes'] for s in stats_list))
    stable_alarms = int(sum(s['stable_alarms'] for s in stats_list))
    glitch_events = int(sum(s['n_glitches'] for s in stats_list))
    glitch_wrong = int(sum(s['glitch_wrong_writes'] for s in stats_list))
    s_steps = int(sum(s['s_state_steps'] for s in stats_list))
    s_phys = int(sum(s['s_physics_writes'] for s in stats_list))
    w_steps = int(sum(s['w_state_steps'] for s in stats_list))
    w_cam = int(sum(s['w_camera_writes'] for s in stats_list))
    return {
        'n_sequences': n,
        'hit': _mean([s['hit'] for s in stats_list]),
        'primary_failure': primary_failure, 'primary_hit': primary_hit,
        'primary_groups': {g: {'primary_failure': by_group[g]['primary_failure'],
                               'primary_hit': by_group[g]['primary_hit']}
                           for g in P.PRIMARY_GROUPS if g in by_group},
        'stable_group_hit': float(np.mean(stable_group_vals)) if stable_group_vals else None,
        'stable_state_hit': _mean([s['stable_state_hit'] for s in stats_list]),
        'stable_state_n': stable_state_n,
        'stable_false_writes': stable_false_writes,
        'stable_false_write_per100': 100.0 * stable_false_writes / max(stable_state_n, 1),
        'stable_alarms': stable_alarms,
        'stable_alarm_per100': 100.0 * stable_alarms / max(stable_state_n, 1),
        'n_glitches': glitch_events, 'glitch_wrong_writes': glitch_wrong,
        'glitch_wrong_write_rate': (glitch_wrong / max(glitch_events, 1)) if glitch_events else None,
        'glitch_error_duration_mean': _mean([s['glitch_error_duration_mean'] for s in stats_list]),
        's_state_steps': s_steps, 's_physics_writes': s_phys,
        's_physics_write_per100': 100.0 * s_phys / max(s_steps, 1),
        'w_state_steps': w_steps, 'w_camera_writes': w_cam,
        'w_camera_write_per100': 100.0 * w_cam / max(w_steps, 1),
        'o_wrong_writes': int(sum(s['o_wrong_writes'] for s in stats_list)),
        'delay_physics_mean': _mean([s['delay_physics_mean'] for s in stats_list]),
        'delay_camera_mean': _mean([s['delay_camera_mean'] for s in stats_list]),
        'delay_default_mean': _mean([s['delay_default_mean'] for s in stats_list]),
        'post_recovery_failure': _mean([s['post_recovery_failure'] for s in stats_list]),
        'writes_total': int(sum(s['writes_total'] for s in stats_list)),
        'writes_per_seq': float(np.mean([s['writes_total'] for s in stats_list])),
        'rollbacks_total': int(sum(s['rollbacks_total'] for s in stats_list)),
        'rollbacks_per_seq': float(np.mean([s['rollbacks_total'] for s in stats_list])),
        'probe_count_mean': _mean([s['probe_count'] for s in stats_list]),
        'probe_total': int(sum(s['probe_count'] for s in stats_list)),
        'cost_mean': _mean([s['cost'] for s in stats_list]),
        'cost_total': float(sum(s['cost'] for s in stats_list)),
        'by_group': by_group,
    }


def _verify_body(run, ck, details):
    # ---- stage 01/02 readiness + read-only source ----
    try:
        run2, src, audit, env = F._verify_run(str(run.relative_to(CM.ROOT)).replace('\\', '/'))
        ck.check('stage01_02_readiness', True,
                 'audit blocked=%s acceptance=%s' % (
                     audit.get('blocked'), all(audit.get('acceptance', {}).values())
                     if isinstance(audit.get('acceptance'), dict) else audit.get('acceptance')))
    except Exception as exc:  # noqa: BLE001
        ck.check('stage01_02_readiness', False, '%s: %s' % (type(exc).__name__, exc))
        raise
    cur_hw05 = CM.code_digests()
    ck.check('source_hw05_readonly', cur_hw05 == env.get('hw05_code_sha256'),
             'hw05 code digests equal env snapshot')
    src_dir = CM.ROOT / 'results' / 'hw05_02'
    src_bad = []
    for name, digest in (env.get('source_sha256') or {}).items():
        if digest is not None:
            if not (src_dir / name).is_file() or CM.sha(src_dir / name) != digest:
                src_bad.append(name)
    ck.check('source_hw05_02_readonly', not src_bad, 'files=%d bad=%s' % (
        len([v for v in (env.get('source_sha256') or {}).values() if v is not None]), src_bad))

    # ---- required files ----
    missing = []
    for name in REQUIRED:
        p = run / name
        if not p.is_file() or CM.is_link(p) or p.stat().st_size <= 0:
            missing.append(name)
    ck.check('required_outputs_present', not missing, 'missing=%s' % missing)
    ck.check('env_run_matches', env.get('run_rel') == str(run.relative_to(CM.ROOT)).replace('\\', '/'),
             'run_rel=%s' % env.get('run_rel'))
    ck.check('env_numpy_matches', env.get('numpy') == np.__version__,
             'env=%s current=%s' % (env.get('numpy'), np.__version__))

    # ---- frozen file and digests ----
    proto = EV.load_protocol()
    frozen = CM.read_json(run / 'frozen.json')
    proto_sha = CM.sha(CM.check_path('hw05r/protocol.json'))
    ck.check('frozen_protocol_sha', proto_sha == frozen.get('protocol_sha256'),
             'protocol_sha256=%s' % proto_sha[:16])
    cur_r = CM.hw05r_digests()
    fz_r = frozen.get('code_sha256', {}).get('hw05r', {})
    diff_r = [k for k in sorted(set(cur_r) | set(fz_r)) if cur_r.get(k) != fz_r.get(k)]
    ck.check('frozen_hw05r_code_digests', not diff_r, 'files=%d diff=%s' % (len(cur_r), diff_r))
    fz_5 = frozen.get('code_sha256', {}).get('hw05', {})
    diff_5 = [k for k in sorted(set(cur_hw05) | set(fz_5)) if cur_hw05.get(k) != fz_5.get(k)]
    ck.check('frozen_hw05_code_digests', not diff_5, 'files=%d diff=%s' % (len(cur_hw05), diff_5))
    fd = frozen.get('file_digests', {})
    ck.check('frozen_dev_report_digest',
             CM.sha(run / 'dev_report.json') == fd.get('dev_report.json'),
             'dev_report.json')
    ck.check('frozen_tune_report_digest',
             CM.sha(run / 'tune_report.json') == fd.get('tune_report.json'),
             'tune_report.json')
    ck.check('frozen_protocol_file_digest', fd.get('protocol.json') == proto_sha,
             'protocol.json')
    ck.check('frozen_seeds_counts_match_protocol',
             frozen.get('seeds') == proto['seeds'] and frozen.get('counts') == proto['counts'],
             'seeds/counts identical to protocol')
    ck.check('frozen_methods_match_protocol',
             list(frozen.get('methods', [])) == list(proto['policy']['methods']),
             'methods=%d' % len(frozen.get('methods', [])))
    cand = frozen.get('candidate_method')
    control = frozen.get('strongest_fair_control')
    ck.check('frozen_candidate_and_control',
             cand in P.METHODS and control in P.METHODS and cand != control and control != 'true_goal',
             'candidate=%s control=%s' % (cand, control))
    sel = frozen.get('selected_params', {})
    ck.check('frozen_selected_params',
             all(k in sel for k in P.DEFAULT_PARAMS) and
             float(sel.get('write_cost', -1)) in [float(v) for v in P.WRITE_COST_GRID] and
             float(sel.get('rollback_margin', -1)) in [float(v) for v in P.ROLLBACK_MARGIN_GRID] and
             float(frozen.get('fixed_conf_threshold', -1)) in [float(v) for v in P.FIXED_CONF_GRID],
             'write_cost=%s rollback_margin=%s fixed_conf=%s' % (
                 sel.get('write_cost'), sel.get('rollback_margin'), frozen.get('fixed_conf_threshold')))

    # ---- load formal outputs ----
    metrics = CM.read_json(run / 'metrics.json')
    replay = CM.read_json(run / 'replay.json')
    actions = CM.read_jsonl(run / 'actions.jsonl')
    versions = CM.read_jsonl(run / 'versions.jsonl')
    cf_rows = CM.read_jsonl(run / 'counterfactual.jsonl')
    ck.check('metrics_identity_links',
             metrics.get('candidate_method') == cand and
             metrics.get('strongest_fair_control') == control and
             metrics.get('protocol_sha256') == proto_sha and
             metrics.get('frozen_sha256') == CM.sha(run / 'frozen.json') and
             metrics.get('selected_params') == sel and
             float(metrics.get('fixed_conf_threshold')) == float(frozen.get('fixed_conf_threshold')),
             'candidate=%s control=%s' % (cand, control))
    ck.check('method_matrix_complete',
             set(metrics.get('method_matrix', {}).keys()) == set(P.METHODS),
             'methods=%s' % sorted(metrics.get('method_matrix', {}).keys()))

    # ---- regenerate formal tasks and check dedup ----
    formal_seed = int(frozen['seeds']['formal'])
    seqs = T.make_split(formal_seed, int(frozen['counts']['formal_total']))
    seqs_dev = T.make_split(int(frozen['seeds']['dev']), int(frozen['counts']['dev']))
    seqs_tune = T.make_split(int(frozen['seeds']['tune']), int(frozen['counts']['tune']))
    dedup = T.dedup_report({'dev': seqs_dev, 'tune': seqs_tune, 'formal': seqs})
    ck.check('formal_dedup_and_composition',
             dedup['ok'] and dedup == metrics.get('dedup') and len(seqs) == 256 and
             all(sum(1 for s in seqs if s['group'] == g) == 64 for g in T.GROUPS) and
             [int(s['idx']) for s in seqs] == list(range(256)),
             'unique=%d total=%d' % (dedup['n_unique_signatures'], dedup['n_sequences_total']))
    seqs_by_idx = {int(s['idx']): s for s in seqs}

    # ---- actions rows: completeness, invariants, independent scoring ----
    rows_by_method = {}
    for r in actions:
        rows_by_method.setdefault(r['method'], []).append(r)
    ck.check('actions_methods_and_counts',
             set(rows_by_method.keys()) == {cand, control} and
             all(len(v) == 256 * T.STEPS for v in rows_by_method.values()),
             'methods=%s counts=%s' % (sorted(rows_by_method.keys()),
                                       {k: len(v) for k, v in rows_by_method.items()}))
    by_method_seq = {}
    violations = []
    for m, rows in rows_by_method.items():
        d = {}
        for r in rows:
            d.setdefault(int(r['seq']), []).append(r)
        for idx, rr in d.items():
            rr.sort(key=lambda x: int(x['step']))
            if len(rr) != T.STEPS or [int(x['step']) for x in rr] != list(range(T.STEPS)):
                violations.append('%s seq %d: incomplete steps' % (m, idx))
        by_method_seq[m] = d
    for m, d in by_method_seq.items():
        for idx in range(256):
            if idx not in d:
                violations.append('%s seq %d: missing sequence' % (m, idx))
                continue
            seq = seqs_by_idx[idx]
            rows = d[idx]
            if not rows:
                continue
            prev_events = 0
            n_probe = 0
            for r in rows:
                t = int(r['step'])
                if bool(r['scored']) != (t >= T.WARMUP):
                    violations.append('%s seq %d t%d: scored flag' % (m, idx, t))
                if r['group'] != seq['group']:
                    violations.append('%s seq %d t%d: group' % (m, idx, t))
                if r['state'] != seq['states'][t]:
                    violations.append('%s seq %d t%d: state' % (m, idx, t))
                if bool(r['glitch']) != bool(seq['glitch'][t]):
                    violations.append('%s seq %d t%d: glitch' % (m, idx, t))
                if abs(float(r['y']) - float(seq['readings'][t])) > 1e-12:
                    violations.append('%s seq %d t%d: y' % (m, idx, t))
                if r['probe'] not in PROBE_NAMES + ['skip']:
                    violations.append('%s seq %d t%d: probe' % (m, idx, t))
                exp_cost = float(B.probe_cost(r['probe'], L0)) if r['probe'] != 'skip' else 0.0
                if abs(float(r['cost']) - exp_cost) > 1e-12:
                    violations.append('%s seq %d t%d: cost' % (m, idx, t))
                if r['probe'] != 'skip':
                    n_probe += 1
                if not (0 <= int(r['action']) < len(IMPULSES)):
                    violations.append('%s seq %d t%d: action' % (m, idx, t))
                for k in ('pW', 'eW', 'a', 's'):
                    if not np.isfinite(float(r['model'][k])):
                        violations.append('%s seq %d t%d: model %s' % (m, idx, t, k))
                p_ph = np.asarray(r['p_ph'], dtype=float)
                if p_ph.shape != (3,) or p_ph.min() < -1e-12 or abs(p_ph.sum() - 1.0) > 1e-6:
                    violations.append('%s seq %d t%d: p_ph' % (m, idx, t))
                if not (-1e-9 <= float(r['p_change']) <= 1.0 + 1e-9 and
                        -1e-9 <= float(r['p_out']) <= 1.0 + 1e-9):
                    violations.append('%s seq %d t%d: p_change/p_out' % (m, idx, t))
                if t < T.WARMUP and (r['committed'] or r['rollback']):
                    violations.append('%s seq %d t%d: event before warmup' % (m, idx, t))
                mb, mo = r['model_before'], r['model']
                if not (r['committed'] or r['rollback']):
                    if any(abs(float(mb[k]) - float(mo[k])) > 1e-12 for k in ('pW', 'eW', 'a', 's')):
                        violations.append('%s seq %d t%d: model changed without event' % (m, idx, t))
                    if int(r['version']) != int(r['model_version_before']):
                        violations.append('%s seq %d t%d: version changed without event' % (m, idx, t))
                else:
                    if int(r['version']) == int(r['model_version_before']):
                        violations.append('%s seq %d t%d: event without version change' % (m, idx, t))
                    prev_events += 1
                if r['committed']:
                    if r['rule'] not in ALLOWED_RULES:
                        violations.append('%s seq %d t%d: rule %s' % (m, idx, t, r['rule']))
                if r['rollback']:
                    ev = r.get('rollback_evidence')
                    if not isinstance(ev, dict) or int(ev.get('n_obs', 0)) < 3 or \
                            len(ev.get('pairs_new', [])) < 3 or \
                            not (float(ev['diff']) > float(ev['rollback_margin'])):
                        violations.append('%s seq %d t%d: rollback evidence' % (m, idx, t))
                if m == 'bma':
                    if r['act_source'] != 'bma':
                        violations.append('%s seq %d t%d: bma act_source' % (m, idx, t))
                elif r['act_source'] not in ('committed', 'temp_mix'):
                    violations.append('%s seq %d t%d: act_source' % (m, idx, t))
            if n_probe > 8:
                violations.append('%s seq %d: probe count %d > 8' % (m, idx, n_probe))
            if prev_events != len([v for v in versions if v.get('method') == m and
                                   int(v.get('seq', -1)) == idx and v.get('type') != 'initial']):
                violations.append('%s seq %d: version event count mismatch' % (m, idx))
    ck.check('actions_rows_invariants', not violations,
             'violations=%d first=%s' % (len(violations), violations[:5]))

    # independent scoring check on all actions + counterfactual rows
    cf_by_seq = {}
    cf_viol = []
    for row in cf_rows:
        cf_by_seq.setdefault(int(row['seq']), {})[int(row['step'])] = row
        seq = seqs_by_idx.get(int(row['seq']))
        if seq is None:
            cf_viol.append('unknown seq %s' % row.get('seq'))
            continue
        t = int(row['step'])
        if row['group'] != seq['group'] or row['state'] != seq['states'][t]:
            cf_viol.append('cf meta seq %d t%d' % (int(row['seq']), t))
        p_ph = np.asarray(row['p_ph'], dtype=float)
        if p_ph.shape != (3,) or abs(p_ph.sum() - 1.0) > 1e-6:
            cf_viol.append('cf p_ph seq %d t%d' % (int(row['seq']), t))
        if set(row.get('cf', {}).keys()) != {'keep', 'physics', 'camera', 'mix', 'committed_exp_loss'}:
            cf_viol.append('cf keys seq %d t%d' % (int(row['seq']), t))
    ck.check('counterfactual_structure',
             len(cf_rows) == 256 * T.STEPS and not cf_viol and
             all(len(v) == T.STEPS for v in cf_by_seq.values()),
             'rows=%d violations=%d first=%s' % (len(cf_rows), len(cf_viol), cf_viol[:5]))

    mismatches = []
    checked_hits = 0
    for idx in range(256):
        seq = seqs_by_idx[idx]
        world = seq['world']
        per_t = {}
        for m in (cand, control):
            rows = by_method_seq.get(m, {}).get(idx, [])
            for r in rows:
                per_t.setdefault(int(r['step']), []).append(
                    (int(r['action']), bool(r['hit']), '%s/act' % m))
        for t, row in cf_by_seq.get(idx, {}).items():
            for mapping in ('keep', 'physics', 'camera', 'mix'):
                c = row['cf'][mapping]
                per_t.setdefault(int(t), []).append(
                    (int(c['action']), bool(c['hit']), 'cf/%s' % mapping))
        for t in range(T.STEPS):
            checks = per_t.get(t)
            if not checks:
                continue
            acts = sorted(set(a for a, _, _ in checks))
            _, _, ok = world.terminal_true(seq['states'][t], IMPULSES[np.asarray(acts)],
                                           float(seq['goals'][t]), float(seq['task_m'][t]),
                                           float(seq['task_mu'][t]))
            ok = np.asarray(ok, dtype=bool).reshape(-1)
            ok_map = {a: bool(ok[i]) for i, a in enumerate(acts)}
            for a, h, label in checks:
                checked_hits += 1
                if bool(h) != ok_map[a]:
                    mismatches.append('seq %d t%d %s action %d reported %s true %s' % (
                        idx, t, label, a, h, ok_map[a]))
    ck.check('independent_true_scoring', not mismatches,
             'checked=%d mismatches=%d first=%s' % (checked_hits, len(mismatches), mismatches[:5]))

    # ---- recompute metrics for candidate and control from actions rows ----
    recomputed = {}
    metric_fields = [
        'hit', 'primary_failure', 'primary_hit', 'stable_group_hit', 'stable_state_n',
        'stable_false_writes', 'stable_false_write_per100', 'stable_alarms',
        'glitch_wrong_writes', 'glitch_wrong_write_rate', 's_physics_write_per100',
        'w_camera_write_per100', 'o_wrong_writes', 'delay_physics_mean', 'delay_camera_mean',
        'delay_default_mean', 'post_recovery_failure', 'writes_total', 'writes_per_seq',
        'rollbacks_total', 'rollbacks_per_seq', 'probe_count_mean', 'cost_mean',
    ]
    mism_metric = []
    for m in (cand, control):
        seq_stats = []
        for idx in range(256):
            rows = by_method_seq.get(m, {}).get(idx, [])
            seq_stats.append(_recompute_seq_stats(seqs_by_idx[idx], rows))
        agg = _aggregate_recomputed(seq_stats)
        recomputed[m] = {'aggregate': agg, 'seq_stats': seq_stats}
        mm = metrics['method_matrix'][m]
        for f in metric_fields:
            if not _close(agg.get(f), mm.get(f), 1e-9):
                mism_metric.append('%s.%s recomputed=%s metrics=%s' % (m, f, agg.get(f), mm.get(f)))
        for g in P.PRIMARY_GROUPS:
            for f in ('primary_failure', 'primary_hit'):
                if not _close(agg['primary_groups'][g][f], mm['by_group'][g][f], 1e-9):
                    mism_metric.append('%s.%s.%s mismatch' % (m, g, f))
        vec = metrics.get('seq_vectors', {}).get(m, {})
        rec_fail = [s['primary_failure'] if s['primary_failure'] is not None else 0.0
                    for s in seq_stats]
        rec_hit = [s['primary_hit'] if s['primary_hit'] is not None else 0.0
                   for s in seq_stats]
        rec_groups = [s['group'] for s in seq_stats]
        if vec.get('groups') != rec_groups:
            mism_metric.append('%s seq_vectors.groups mismatch' % m)
        if any(not _close(a, b, 1e-12) for a, b in zip(rec_fail, vec.get('primary_failure', []))):
            mism_metric.append('%s seq_vectors.primary_failure mismatch' % m)
        if any(not _close(a, b, 1e-12) for a, b in zip(rec_hit, vec.get('primary_hit', []))):
            mism_metric.append('%s seq_vectors.primary_hit mismatch' % m)
    ck.check('metrics_recomputed_from_actions', not mism_metric,
             'mismatches=%d first=%s' % (len(mism_metric), mism_metric[:5]))

    # ---- primary comparison and formal checks recomputed ----
    cand_stats = recomputed[cand]['seq_stats']
    ctrl_stats = recomputed[control]['seq_stats']
    rec_groups = [s['group'] for s in cand_stats if s['group'] in P.PRIMARY_GROUPS]
    ctrl_fail = [s['primary_failure'] for s in ctrl_stats if s['group'] in P.PRIMARY_GROUPS]
    cand_fail = [s['primary_failure'] for s in cand_stats if s['group'] in P.PRIMARY_GROUPS]
    boot = P.stratified_bootstrap_failure(ctrl_fail, cand_fail, rec_groups,
                                          n_boot=int(proto['formal_thresholds']['bootstrap_resamples']),
                                          seed=int(frozen['seeds']['bootstrap']))
    prim = metrics['primary']
    thr = proto['formal_thresholds']
    cand_agg = recomputed[cand]['aggregate']
    ctrl_agg = recomputed[control]['aggregate']
    stable_drop = float((ctrl_agg['stable_group_hit'] or 0.0) - (cand_agg['stable_group_hit'] or 0.0))
    checks_rec = {
        'delta_ge_min': bool(boot['diff'] >= float(thr['min_delta_failure_reduction'])),
        'ci_lower_gt_zero': bool(boot['lo'] > float(thr['bootstrap_ci_lower_gt'])),
        'stable_hit_drop_le_limit': bool(stable_drop <= float(thr['stable_group_hit_drop_limit'])),
        'stable_false_write_le_limit': bool(cand_agg['stable_false_write_per100'] <=
                                            float(thr['stable_false_write_per100_limit'])),
        'budget_not_increased': bool((cand_agg['probe_count_mean'] or 0.0) <=
                                     (ctrl_agg['probe_count_mean'] or 0.0) + 1e-9 and
                                     (cand_agg['probe_count_mean'] or 0.0) <= 8 + 1e-9),
        'cost_not_increased': bool((cand_agg['cost_mean'] or 0.0) <=
                                   (ctrl_agg['cost_mean'] or 0.0) + 1e-12),
    }
    prim_ok = (
        _close(boot['diff'], prim['diff_failure_reduction'], 1e-12) and
        _close(boot['lo'], prim['ci95'][0], 1e-12) and
        _close(boot['hi'], prim['ci95'][1], 1e-12) and
        prim['checks'] == checks_rec and
        bool(prim['passed']) == bool(all(checks_rec.values())) and
        _close(prim['candidate_primary_failure'], cand_agg['primary_failure'], 1e-12) and
        _close(prim['control_primary_failure'], ctrl_agg['primary_failure'], 1e-12) and
        _close(prim['stable_hit_drop'], stable_drop, 1e-12) and
        prim['candidate'] == cand and prim['control'] == control)
    ck.check('primary_and_formal_checks_recomputed', prim_ok,
             'diff=%.6f ci=[%.6f, %.6f] passed=%s checks=%s' % (
                 boot['diff'], boot['lo'], boot['hi'], all(checks_rec.values()), checks_rec))
    details['primary'] = {
        'candidate': cand, 'control': control,
        'candidate_primary_failure': cand_agg['primary_failure'],
        'control_primary_failure': ctrl_agg['primary_failure'],
        'diff_failure_reduction': boot['diff'], 'ci95': [boot['lo'], boot['hi']],
        'group_diffs': dict(zip(P.PRIMARY_GROUPS, boot['group_diffs'])),
        'checks': checks_rec, 'passed': bool(all(checks_rec.values())),
        'stable_hit_drop': stable_drop,
        'candidate_stable_false_write_per100': cand_agg['stable_false_write_per100'],
        'candidate_probe_count_mean': cand_agg['probe_count_mean'],
        'control_probe_count_mean': ctrl_agg['probe_count_mean'],
        'candidate_cost_mean': cand_agg['cost_mean'],
        'control_cost_mean': ctrl_agg['cost_mean'],
        'candidate_hit_68': cand_agg['hit'], 'control_hit_68': ctrl_agg['hit'],
        'candidate_writes_per_seq': cand_agg['writes_per_seq'],
        'candidate_rollbacks_per_seq': cand_agg['rollbacks_per_seq'],
    }

    # ---- version chains ----
    ver_by = {}
    for v in versions:
        ver_by.setdefault(v.get('method'), {}).setdefault(int(v.get('seq', -1)), []).append(v)
    ver_viol = []
    if set(ver_by.keys()) != {cand, control}:
        ver_viol.append('methods=%s' % sorted(ver_by.keys()))
    for m, d in ver_by.items():
        for idx in range(256):
            vs = sorted(d.get(idx, []), key=lambda x: (int(x.get('step', -1)), int(x.get('event', 0))))
            if not vs or vs[0].get('type') != 'initial' or int(vs[0].get('step', 0)) != -1:
                ver_viol.append('%s seq %d: initial event missing' % (m, idx))
                continue
            if [int(x.get('event', -1)) for x in vs] != list(range(len(vs))):
                ver_viol.append('%s seq %d: event numbering' % (m, idx))
            rows = by_method_seq.get(m, {}).get(idx, [])
            row_by_step = {int(r['step']): r for r in rows}
            n_commit = sum(1 for x in vs if x.get('type') == 'commit')
            n_rb = sum(1 for x in vs if x.get('type') == 'rollback')
            if n_commit != sum(1 for r in rows if r['committed'] and r['rule'] != 'rollback'):
                ver_viol.append('%s seq %d: commit count' % (m, idx))
            if n_rb != sum(1 for r in rows if r['rollback']):
                ver_viol.append('%s seq %d: rollback count' % (m, idx))
            for v in vs[1:]:
                t = int(v['step'])
                r = row_by_step.get(t)
                if r is None:
                    ver_viol.append('%s seq %d: event step %d missing row' % (m, idx, t))
                    continue
                if v.get('type') == 'commit':
                    if not r['committed'] or r['rule'] != v.get('rule'):
                        ver_viol.append('%s seq %d t%d: commit mismatch' % (m, idx, t))
                    if int(v.get('model_version', -1)) != int(r['version']):
                        ver_viol.append('%s seq %d t%d: commit version' % (m, idx, t))
                    if v.get('gate') is None:
                        ver_viol.append('%s seq %d t%d: commit gate missing' % (m, idx, t))
                    for k in ('ph', 'conf', 'probe', 'probe_reading', 'y_regular', 'p_change',
                              'p_out', 'alarm'):
                        if k not in v:
                            ver_viol.append('%s seq %d t%d: commit missing %s' % (m, idx, t, k))
                elif v.get('type') == 'rollback':
                    if not r['rollback']:
                        ver_viol.append('%s seq %d t%d: rollback mismatch' % (m, idx, t))
                    ev = r.get('rollback_evidence') or {}
                    if int(v.get('rollback_to', -1)) != int(ev.get('target_version', -2)):
                        ver_viol.append('%s seq %d t%d: rollback target' % (m, idx, t))
                    if not r['committed'] and int(v.get('model_version', -1)) != int(r['version']):
                        ver_viol.append('%s seq %d t%d: rollback version' % (m, idx, t))
                else:
                    ver_viol.append('%s seq %d t%d: unknown type %s' % (m, idx, t, v.get('type')))
    ck.check('version_chains_consistent', not ver_viol,
             'events=%d violations=%d first=%s' % (len(versions), len(ver_viol), ver_viol[:5]))

    # ---- counterfactual summary ----
    cf_sum = {}
    for mapping in ('keep', 'physics', 'camera', 'mix'):
        hits = []
        for row in cf_rows:
            t = int(row['step'])
            if t >= T.WARMUP:
                hits.append(bool(row['cf'][mapping]['hit']))
        cf_sum[mapping] = float(np.mean(hits)) if hits else None
    actual_scored_hits = []
    for r in rows_by_method.get(cand, []):
        if r['scored']:
            actual_scored_hits.append(bool(r['hit']))
    cf_sum['actual_candidate'] = float(np.mean(actual_scored_hits)) if actual_scored_hits else None
    # committed-step counterfactual action must equal actual action
    cf_act_bad = 0
    for r in rows_by_method.get(cand, []):
        if r['act_source'] == 'committed':
            row = cf_by_seq.get(int(r['seq']), {}).get(int(r['step']))
            if row is None or int(row['cf']['keep']['action']) != int(r['action']):
                cf_act_bad += 1
    ck.check('counterfactual_keep_matches_committed_action', cf_act_bad == 0,
             'mismatches=%d summary=%s' % (cf_act_bad, {k: round(v, 4) for k, v in cf_sum.items() if v is not None}))
    details['counterfactual_summary'] = cf_sum

    # ---- negative control and stress groups ----
    neg = metrics.get('negative_control_true_goal', {})
    tg = metrics['method_matrix'].get('true_goal', {})
    ck.check('negative_control_true_goal',
             _close(neg.get('primary_failure'), tg.get('primary_failure'), 1e-12) and
             _close(neg.get('hit'), tg.get('hit'), 1e-12) and
             cand != 'true_goal' and control != 'true_goal',
             'true_goal primary_failure=%s' % neg.get('primary_failure'))
    stress = metrics.get('stress', {})
    s_bad = []
    bm = stress.get('by_mechanism', {})
    if set(bm.keys()) != set(T.STRESS_MECH):
        s_bad.append('mechanisms=%s' % sorted(bm.keys()))
    mech_pf = []
    for mech in T.STRESS_MECH:
        rec = bm.get(mech, {})
        for m in (cand, control):
            mm = rec.get(m)
            if not mm or mm.get('n_sequences') != 64 or mm.get('primary_failure') is None or \
                    (mm.get('probe_count_mean') or 0.0) > 8 + 1e-9:
                s_bad.append('%s/%s' % (mech, m))
        if rec.get(cand) and rec.get(control):
            mech_pf.append(rec[cand]['primary_failure'])
    pooled = stress.get('pooled', {})
    for m in (cand, control):
        mm = pooled.get(m)
        if not mm or mm.get('n_sequences') != 256 or mm.get('primary_failure') is None:
            s_bad.append('pooled/%s' % m)
    if len(mech_pf) == 4 and pooled.get(cand):
        if abs(float(np.mean(mech_pf)) - float(pooled[cand]['primary_failure'])) > 1e-9:
            s_bad.append('pooled candidate primary_failure not mean of mechanisms')
    ck.check('stress_groups_consistent', not s_bad,
             'mechanisms=%d violations=%s' % (len(bm), s_bad[:5]))
    details['stress'] = {
        'candidate_pooled_primary_failure': (pooled.get(cand) or {}).get('primary_failure'),
        'control_pooled_primary_failure': (pooled.get(control) or {}).get('primary_failure'),
        'candidate_by_mechanism': {k: (bm.get(k, {}).get(cand) or {}).get('primary_failure')
                                   for k in T.STRESS_MECH},
        'control_by_mechanism': {k: (bm.get(k, {}).get(control) or {}).get('primary_failure')
                                 for k in T.STRESS_MECH},
    }

    # ---- replay cases ----
    r_bad = []
    cases = replay.get('cases', {})
    if set(cases.keys()) != {'fixed_correct', 'wrong_write', 'deferred', 'recovered'}:
        r_bad.append('cases=%s' % sorted(cases.keys()))
    cand_rows_by_seq = {}
    for r in rows_by_method.get(cand, []):
        cand_rows_by_seq.setdefault(int(r['seq']), {})[int(r['step'])] = r
    for kind in ('fixed_correct', 'wrong_write', 'deferred', 'recovered'):
        c = cases.get(kind)
        if not isinstance(c, dict):
            r_bad.append('%s missing' % kind)
            continue
        idx = int(c.get('seq', -1))
        seq = seqs_by_idx.get(idx)
        if seq is None:
            r_bad.append('%s invalid seq' % kind)
            continue
        if c.get('group') != seq['group'] or len(c.get('rows', [])) != T.STEPS or \
                len(c.get('versions', [])) < 1:
            r_bad.append('%s structure' % kind)
            continue
        st = c.get('stats', {})
        if kind == 'fixed_correct':
            if not (seq['group'] in P.PRIMARY_GROUPS and int(st.get('writes_total', 0)) >= 1 and
                    float(st.get('primary_hit') or 0.0) >= 0.95 and
                    ((st.get('delay_physics_mean') is not None and st['delay_physics_mean'] <= 2.0) or
                     (st.get('delay_camera_mean') is not None and st['delay_camera_mean'] <= 2.0))):
                r_bad.append('fixed_correct criteria')
        elif kind == 'wrong_write':
            if not c.get('wrong_steps'):
                r_bad.append('wrong_write criteria')
        elif kind == 'deferred':
            ds = c.get('deferred_step')
            if not (isinstance(ds, dict) and isinstance(ds.get('gate'), dict) and
                    ds['gate'].get('selected') is None and ds['gate'].get('gates')):
                r_bad.append('deferred criteria')
        elif kind == 'recovered':
            if not (c.get('rollback_steps') and st.get('post_recovery_failure') is not None and
                    float(st['post_recovery_failure']) <= 0.1):
                r_bad.append('recovered criteria')
        for row in c.get('rows', []):
            t = int(row['step'])
            ref = cand_rows_by_seq.get(idx, {}).get(t)
            if ref is None:
                r_bad.append('%s row t%d missing in actions' % (kind, t))
                break
            for k in ('action', 'hit', 'committed', 'rule', 'rollback', 'version', 'act_source'):
                if row.get(k) != ref.get(k):
                    r_bad.append('%s row t%d %s mismatch' % (kind, t, k))
                    break
            if any(abs(float(row['model'][k]) - float(ref['model'][k])) > 1e-12 for k in ('pW', 'eW', 'a', 's')):
                r_bad.append('%s row t%d model mismatch' % (kind, t))
                break
        if c.get('states') != ''.join(seq['states']):
            r_bad.append('%s states mismatch' % kind)
        if any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(c.get('readings', []), seq['readings'])):
            r_bad.append('%s readings mismatch' % kind)
    html_path = run / 'replay.html'
    html_txt = html_path.read_text('utf8') if html_path.is_file() else ''
    html_ok = all(t in html_txt for t in ('案例一：改对', '案例二：误改', '案例三：暂缓', '案例四：恢复'))
    ck.check('replay_cases_and_html', not r_bad and html_ok,
             'violations=%d html_ok=%s html_bytes=%d' % (len(r_bad), html_ok, len(html_txt)))
    details['replay_cases'] = {k: {'seq': v.get('seq'), 'group': v.get('group'),
                                   'baseline': v.get('baseline')}
                               for k, v in cases.items() if isinstance(v, dict)}

    # ---- tune / dev selection records ----
    dev_rep = CM.read_json(run / 'dev_report.json')
    tune_rep = CM.read_json(run / 'tune_report.json')
    ck.check('selection_records_consistent',
             tune_rep.get('candidate_method') == cand and
             tune_rep.get('strongest_control') == control and
             tune_rep.get('selected_params') == sel and
             bool(dev_rep.get('room_check_failure_gt_0_02')) is True,
             'dev_room=%s tune_ties=%s tune_identical=%s' % (
                 dev_rep.get('room_check_failure_gt_0_02'),
                 tune_rep.get('ties_strongest_control'),
                 tune_rep.get('identical_actions_to')))
    details['selection'] = {
        'dev_room_check': dev_rep.get('room_check_failure_gt_0_02'),
        'dev_strongest_control': dev_rep.get('strongest_control_on_dev'),
        'tune_candidate': tune_rep.get('candidate_method'),
        'tune_strongest_control': tune_rep.get('strongest_control'),
        'tune_ties_strongest_control': tune_rep.get('ties_strongest_control'),
        'tune_identical_actions_to': tune_rep.get('identical_actions_to'),
        'tune_incremental_claim_terminated': tune_rep.get('incremental_claim_terminated'),
        'tune_overly_conservative_stop': tune_rep.get('overly_conservative_stop'),
    }
    details['counts'] = {
        'formal_sequences': 256, 'actions_rows': len(actions),
        'versions_rows': len(versions), 'counterfactual_rows': len(cf_rows),
        'scored_hits_checked': checked_hits,
    }


def _write_outputs(run, ck, details, error, selftest_res, selftest_log, elapsed):
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    header = [
        'HW-05R offline self-test log',
        'run: %s' % str(run.relative_to(CM.ROOT)).replace('\\', '/'),
        'verified_at_utc: %s' % now,
        'python: %s' % sys.version,
        'numpy: %s' % np.__version__,
        'command: python -B -X utf8 -m hw05r.verify --run %s' % str(run.relative_to(CM.ROOT)).replace('\\', '/'),
        'elapsed_sec: %.3f' % elapsed,
        '',
    ]
    test_log = '\n'.join(header) + selftest_log
    CM.write_text(run / 'test_log.txt', test_log)

    file_info = {}
    for p in sorted(run.iterdir()):
        if p.is_file() and p.name not in ('SHA256SUMS.txt', 'verify.json'):
            file_info[p.name] = {'sha256': CM.sha(p), 'bytes': p.stat().st_size}
    passed_checks = sum(1 for v in ck.items.values() if v['ok'])
    selftest_ok = bool(selftest_res) and all(r['ok'] for r in selftest_res)
    overall = bool(ck.passed and selftest_ok and error is None)
    verify = {
        'protocol_version': 'hw05r-1',
        'run': str(run.relative_to(CM.ROOT)).replace('\\', '/'),
        'verified_at_utc': now,
        'elapsed_sec': round(elapsed, 3),
        'command': 'python -B -X utf8 -m hw05r.verify --run %s' % str(run.relative_to(CM.ROOT)).replace('\\', '/'),
        'python': sys.version,
        'numpy': np.__version__,
        'overall_passed': overall,
        'error': error,
        'checks_total': len(ck.items),
        'checks_passed': passed_checks,
        'checks': ck.items,
        'selftest': {
            'n_tests': len(selftest_res),
            'passed': sum(1 for r in selftest_res if r['ok']),
            'ok': selftest_ok,
            'results': selftest_res,
        },
        'recomputed': details,
        'files_checked': file_info,
        'outputs_written': OUTPUTS,
        'notes': [
            'verify.py only reads hw05/, results/hw05_02/ and earlier HW-05R outputs.',
            'It writes only test_log.txt, verify.json and SHA256SUMS.txt in exclusive mode.',
            'Primary metric recomputed from raw per-step actions rows and independent true-state scoring.',
        ],
    }
    CM.dump_json(run / 'verify.json', verify)
    lines = []
    for p in sorted(run.iterdir()):
        if p.is_file() and p.name != 'SHA256SUMS.txt':
            lines.append('%s  %s' % (CM.sha(p), p.name))
    CM.write_text(run / 'SHA256SUMS.txt', '\n'.join(lines) + '\n')
    return verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=DEFAULT_RUN)
    args = ap.parse_args()
    run = CM.existing_run(args.run)
    existing = [n for n in OUTPUTS if (run / n).exists()]
    if existing:
        raise SystemExit('refusing to overwrite existing verify outputs: ' + ', '.join(existing))
    t_start = time.time()
    ck = Checker()
    details = {}
    error = None
    try:
        _verify_body(run, ck, details)
    except Exception as exc:  # noqa: BLE001
        error = '%s: %s' % (type(exc).__name__, exc)
        ck.check('verify_body_completed', False, error + ' | ' + traceback.format_exc().strip().splitlines()[-1])
    selftest_res, selftest_log = ST.run_all(verbose=False, run_rel=args.run)
    elapsed = time.time() - t_start
    verify = _write_outputs(run, ck, details, error, selftest_res, selftest_log, elapsed)
    print('verify', 'PASS' if verify['overall_passed'] else 'FAIL',
          'run=%s checks=%d/%d selftest=%d/%d elapsed=%.1fs' % (
              args.run, verify['checks_passed'], verify['checks_total'],
              verify['selftest']['passed'], verify['selftest']['n_tests'], elapsed))
    if error:
        print('error:', error)
    failed = [k for k, v in ck.items.items() if not v['ok']]
    if failed:
        print('failed checks:', failed)
    for r in selftest_res:
        if not r['ok']:
            print('failed selftest:', r['name'], r['detail'])
    raise SystemExit(0 if verify['overall_passed'] else 1)


if __name__ == '__main__':
    main()
