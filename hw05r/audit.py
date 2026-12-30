"""HW-05R / 01. Independent re-audit of HW-05_02: digests, recomputed metrics, event timing.

Reads results/hw05_02 (read-only), regenerates the hidden environments from the frozen seeds,
replays archived actions, and writes a fresh results/hw05r_<id>/ with:
  env.json, audit.json, per_event.csv, errors.md

Usage:
  python -B -X utf8 -m hw05r.audit --source results/hw05_02 --out results/hw05r_01
"""
import argparse
import collections
import json
import math
import time
from pathlib import Path
import numpy as np

from . import common as CM
from hw05 import world as W
from hw05 import stream as S
from hw05 import detect as DT
from hw05 import evaluate as E
from hw05 import repair as R
from hw05 import belief as B
from hw05 import config as C
from hw05 import design as D
from hw05 import kinematics as K

ROOT = CM.ROOT
CFG = C.CFG
SIG = W.SIGMA
STEPS = S.STEPS
WARMUP = S.WARMUP
CAUSES = ('W', 'S', 'O')
DETECTORS = list(DT.DETECTORS)
STRESS_GROUPS = list(CFG['stress']['groups'])
ALARM_WINDOW = int(CFG['detect']['alarm_window'])
FAR_LIMIT = float(CFG['detect']['far_limit']) * 100.0
RECALL_TARGET = float(CFG['detect']['recall_target'])


# ------------------------------------------------------------------ event timing

def event_outcomes(alarm, events):
    """Score onset and recovery events on a 1-D alarm array.

    Onset (new caliber): a new rising edge inside [tau, tau+2].
    Recovery (new caliber): alarm was on at tau-1 and switches off inside [tau, tau+2].
    Recoveries with alarm off at tau-1 are listed separately (pre_off) and never credited.
    """
    alarm = np.asarray(alarm, dtype=bool)
    T = len(alarm)
    rows = []
    for tau, typ in events:
        win = list(range(int(tau), min(int(tau) + ALARM_WINDOW, T)))
        flags = [bool(alarm[t]) for t in win]
        old = any(flags)
        first_on = next((t for t in win if alarm[t]), None)
        if typ == 'onset':
            rise = [t for t in win if alarm[t] and (t == 0 or not alarm[t - 1])]
            rows.append({
                'type': 'onset', 'step': int(tau), 'window': win, 'window_alarm': flags,
                'old_hit': bool(old), 'new_hit': bool(rise),
                'rising_step': int(rise[0]) if rise else None, 'falling_step': None,
                'pre_alarm': None, 'pre_off': False,
                'delay_old': int(first_on - tau) if first_on is not None else None,
                'delay_new': int(rise[0] - tau) if rise else None,
            })
        elif typ == 'recovery':
            pre = bool(alarm[tau - 1]) if tau > 0 else False
            off = [t for t in win if not alarm[t]]
            new = bool(pre and off)
            rows.append({
                'type': 'recovery', 'step': int(tau), 'window': win, 'window_alarm': flags,
                'old_hit': bool(old), 'new_hit': new,
                'rising_step': None, 'falling_step': int(off[0]) if new else None,
                'pre_alarm': pre, 'pre_off': not pre,
                'delay_old': int(first_on - tau) if first_on is not None else None,
                'delay_new': int(off[0] - tau) if new else None,
            })
        else:
            raise ValueError(typ)
    return rows


def summarize_event_rows(rows):
    s = {'n_onset': 0, 'n_recovery': 0, 'onset_old': 0, 'onset_rising': 0,
         'recovery_old': 0, 'recovery_falling': 0, 'pre_off': 0,
         'old_total': 0, 'new_total': 0, 'onset_delays_new': [], 'recovery_delays_new': []}
    for r in rows:
        if r['type'] == 'onset':
            s['n_onset'] += 1
            s['onset_old'] += int(r['old_hit'])
            s['onset_rising'] += int(r['new_hit'])
            if r['delay_new'] is not None:
                s['onset_delays_new'].append(r['delay_new'])
        else:
            s['n_recovery'] += 1
            s['recovery_old'] += int(r['old_hit'])
            s['recovery_falling'] += int(r['new_hit'])
            s['pre_off'] += int(r['pre_off'])
            if r['delay_new'] is not None:
                s['recovery_delays_new'].append(r['delay_new'])
    s['old_total'] = s['onset_old'] + s['recovery_old']
    s['new_total'] = s['onset_rising'] + s['recovery_falling']
    n = s['n_onset'] + s['n_recovery']
    s['recall_old'] = s['old_total'] / n if n else None
    s['recall_new'] = s['new_total'] / n if n else None
    s['onset_recall_old'] = s['onset_old'] / s['n_onset'] if s['n_onset'] else None
    s['onset_recall_new'] = s['onset_rising'] / s['n_onset'] if s['n_onset'] else None
    s['recovery_recall_old'] = s['recovery_old'] / s['n_recovery'] if s['n_recovery'] else None
    s['recovery_recall_new'] = s['recovery_falling'] / s['n_recovery'] if s['n_recovery'] else None
    return s


# ------------------------------------------------------------------ digests and scope

def _current_old_scope():
    """Same pre-HW-05 scope as hw05.world.old_files, extended to skip hw05r/ and results/hw05r_*."""
    out = {}
    skip_dirs = {'hw05', 'hw05r', '__pycache__', '.git', '.workbuddy', 'node_modules'}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        parts = rel.split('/')
        if parts[0] in skip_dirs or any(x == '__pycache__' for x in parts):
            continue
        if parts[0] == 'results' and len(parts) > 1 and (parts[1].startswith('hw05_')
                                                          or parts[1].startswith('hw05r_')):
            continue
        if parts[0] == '研究' and parts[-1].startswith('HW05'):
            continue
        out[rel] = CM.sha(p)
    return out


def digest_checks(source, frozen, env):
    out = {}
    # 1. SHA256SUMS.txt (29 entries)
    sums = []
    for line in (source / 'SHA256SUMS.txt').read_text('utf8').splitlines():
        if not line.strip():
            continue
        dig, name = line.split(None, 1)
        sums.append((name.strip(), dig.strip()))
    mism = []
    for name, dig in sums:
        p = source / name
        if not p.is_file() or CM.sha(p) != dig:
            mism.append(name)
    out['sha256sums'] = {'count': len(sums), 'mismatches': mism, 'ok': len(sums) == 29 and not mism}

    # 2. frozen code digests (15) and protocol digest
    code_mism = []
    for name, dig in frozen['code_sha256'].items():
        p = CM.HW05_DIR / name
        if not p.is_file() or CM.sha(p) != dig:
            code_mism.append(name)
    proto_now = CM.sha(CM.HW05_DIR / 'protocol.json')
    out['frozen_code'] = {
        'count': len(frozen['code_sha256']), 'mismatches': code_mism,
        'protocol_sha256_now': proto_now,
        'protocol_matches_frozen': proto_now == frozen['protocol_sha256'],
        'ok': len(frozen['code_sha256']) == 15 and not code_mism and proto_now == frozen['protocol_sha256'],
    }

    # 3. frozen input files (10)
    file_mism = []
    for name, dig in frozen['file_digests'].items():
        p = source / name
        if not p.is_file() or CM.sha(p) != dig:
            file_mism.append(name)
    out['frozen_inputs'] = {'count': len(frozen['file_digests']), 'mismatches': file_mism,
                            'ok': len(frozen['file_digests']) == 10 and not file_mism}

    # 4. pre-existing project files (182)
    stored = env['old_files']
    old_mism = []
    for rel, dig in stored.items():
        p = ROOT / rel
        if not p.is_file() or CM.sha(p) != dig:
            old_mism.append(rel)
    cur = _current_old_scope()
    extras = sorted(k for k in cur if k not in stored)
    missing = sorted(k for k in stored if k not in cur)
    known_new = [k for k in extras if k.startswith('tasks/WorkBuddy交接/20261229-1108-')]
    unexpected = [k for k in extras if k not in known_new]
    out['old_files'] = {
        'count': len(stored), 'mismatches': old_mism, 'missing': missing,
        'extras': extras, 'extras_known_new_handoff': known_new,
        'extras_unexpected': unexpected,
        'ok': len(stored) == 182 and not old_mism and not missing and not unexpected,
    }
    out['all_ok'] = all(out[k]['ok'] for k in ('sha256sums', 'frozen_code', 'frozen_inputs', 'old_files'))
    return out


# ------------------------------------------------------------------ sample alignment

def regen_environments(frozen):
    seed = CFG['seeds']['online']['formal']
    n = CFG['counts']['online']['formal']
    seqs = S.make_split(seed, n)
    stress = {}
    for g in STRESS_GROUPS:
        stress[g] = S.make_split(CFG['seeds']['stress'], CFG['counts']['stress'], stress=g)
    return seqs, stress


def alignment_checks(source, seqs, stress_seqs):
    issues = []
    # detection_formal.jsonl
    rows = CM.read_jsonl(source / 'detection_formal.jsonl')
    if len(rows) != len(seqs) * STEPS:
        issues.append('detection_formal rows %d != %d' % (len(rows), len(seqs) * STEPS))
    bad = 0
    for r in rows:
        s = seqs[r['seq']]
        if (r['step'] != r['step'] or r['group'] != s['group'] or r['stress'] != 'main'
                or abs(float(r['y']) - float(s['readings'][r['step']])) > 1e-12):
            bad += 1
    if bad:
        issues.append('detection_formal misaligned rows: %d' % bad)
    # detection_stress.jsonl (global seq = group index * 32 + local)
    srows = CM.read_jsonl(source / 'detection_stress.jsonl')
    per = CFG['counts']['stress']
    bad_s = 0
    for r in srows:
        gi = STRESS_GROUPS.index(r['stress'])
        s = stress_seqs[r['stress']][r['seq'] - gi * per]
        if abs(float(r['y']) - float(s['readings'][r['step']])) > 1e-12 or r['group'] != s['group']:
            bad_s += 1
    if bad_s:
        issues.append('detection_stress misaligned rows: %d' % bad_s)
    # holdout.jsonl
    hrows = CM.read_jsonl(source / 'holdout.jsonl')
    if len(hrows) != len(seqs) * STEPS:
        issues.append('holdout rows %d != %d' % (len(hrows), len(seqs) * STEPS))
    caches = [E.seq_cache(s) for s in seqs]
    bad_h = 0
    action_mismatch = 0
    for r in hrows:
        i, t = int(r['seq']), int(r['step'])
        s = seqs[i]
        if (s['group'] != r['group'] or s['states'][t] != r['state']
                or bool(s['glitch'][t]) != bool(r['glitch'])
                or abs(float(s['readings'][t]) - float(r['y'])) > 1e-12
                or bool(r['scored']) != bool(t >= WARMUP)):
            bad_h += 1
        ok_new = bool(caches[i]['true_ok'][t][int(r['new_action'])])
        ok_old = bool(caches[i]['true_ok'][t][int(r['old_action'])])
        if ok_new != bool(r['hit_new']) or ok_old != bool(r['hit_old']):
            action_mismatch += 1
    if bad_h:
        issues.append('holdout misaligned rows: %d' % bad_h)
    if action_mismatch:
        issues.append('holdout action replay mismatches: %d' % action_mismatch)
    # probes / scoring
    probes = CM.read_jsonl(source / 'probes_formal.jsonl')
    scoring = CM.read_jsonl(source / 'scoring_formal.jsonl')
    if len(probes) != CFG['counts']['controlled']['formal']:
        issues.append('probes_formal count %d' % len(probes))
    if len(scoring) != 3 * CFG['counts']['controlled']['formal']:
        issues.append('scoring_formal count %d' % len(scoring))
    return {
        'detection_formal_rows': len(rows), 'detection_stress_rows': len(srows),
        'holdout_rows': len(hrows), 'probes_formal_rows': len(probes),
        'scoring_formal_rows': len(scoring),
        'detection_formal_misaligned': bad, 'detection_stress_misaligned': bad_s,
        'holdout_misaligned': bad_h, 'holdout_action_replay_mismatches': action_mismatch,
        'issues': issues, 'ok': not issues,
    }, caches


# ------------------------------------------------------------------ recompute hits / actions

def holdout_summary(source, hrows, caches, transfer):
    hit_new = sum(int(r['hit_new']) for r in hrows if r['scored'])
    hit_old = sum(int(r['hit_old']) for r in hrows if r['scored'])
    n = sum(1 for r in hrows if r['scored'])
    rescued = sum(int(r['rescued']) for r in hrows if r['scored'])
    harmed = sum(int(r['harmed']) for r in hrows if r['scored'])
    per_seq = collections.defaultdict(list)
    for r in hrows:
        if r['scored']:
            per_seq[int(r['seq'])].append(int(r['hit_new']))
    seq_hits = [float(np.mean(per_seq[i])) for i in range(len(per_seq))]
    return {
        'rows': len(hrows), 'scored': n,
        'hit_new_total': hit_new, 'hit_old_shadow_total': hit_old,
        'rescued_vs_shadow': rescued, 'harmed_vs_shadow': harmed,
        'hit_rate_mean_seq': float(np.mean(seq_hits)),
        'summary_hit': float(transfer['online']['probe_methods']['proposed']['hit']),
        'summary_matches': abs(float(np.mean(seq_hits)) -
                               float(transfer['online']['probe_methods']['proposed']['hit'])) < 1e-12,
    }


def replay_actions(source, seqs, stress_seqs, caches):
    """Replay every archived action against the regenerated hidden world."""
    actions = collections.defaultdict(dict)
    n_rows = 0
    with (source / 'actions.jsonl').open(encoding='utf8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            actions[r['run']][(int(r['seq']), int(r['step']))] = int(r['action'])
            n_rows += 1
    stress_caches = {}
    for g in STRESS_GROUPS:
        stress_caches[g] = [E.seq_cache(s) for s in stress_seqs[g]]

    def replay_main(run):
        d = actions[run]
        hits = n = 0
        fails = collections.Counter()
        fails_state = collections.Counter()
        rec_post = 0
        rec_steps = {}
        for i, s in enumerate(seqs):
            rs = [e['step'] for e in s['events'] if e['type'] == 'recovery']
            rec_steps[i] = rs[0] if rs else None
        for (i, t), a in d.items():
            s = seqs[i]
            ok = bool(caches[i]['true_ok'][t][a])
            hits += int(ok)
            n += 1
            if not ok:
                fails[s['group']] += 1
                fails_state[s['states'][t]] += 1
                if rec_steps[i] is not None and t >= rec_steps[i] and s['states'][t] == 'N':
                    rec_post += 1
        return {'run': run, 'n': n, 'hits': hits, 'fails': n - hits,
                'hit_rate': hits / n if n else None,
                'fails_by_group': dict(fails), 'fails_by_state': dict(fails_state),
                'recover_post_N_fails': rec_post}

    def replay_stress(run, g):
        d = actions[run]
        cs = stress_caches[g]
        hits = n = 0
        for (i, t), a in d.items():
            hits += int(bool(cs[i]['true_ok'][t][a]))
            n += 1
        return {'run': run, 'n': n, 'hits': hits, 'fails': n - hits,
                'hit_rate': hits / n if n else None}

    results = {}
    for run in sorted(actions):
        if run.startswith('stress:'):
            _, g, kind = run.split(':')
            results[run] = replay_stress(run, g)
        else:
            results[run] = replay_main(run)

    # compare with transfer summaries
    tr = CM.read_json(source / 'transfer.json')
    on = tr['online']
    expect = {}
    for k, v in on['probe_methods'].items():
        expect['probe:' + k] = v['hit']
    for k, v in on['repair_methods'].items():
        expect['repair:' + k] = v['hit']
    for k, v in on['detectors'].items():
        expect['det:' + k] = v['hit']
    for k, v in on['budgets'].items():
        expect['budget:' + k] = v['hit']
    expect['oracle:forced_timing'] = on['oracle']['forced_timing']['hit']
    for g, v in tr['stress'].items():
        expect['stress:%s:proposed' % g] = v['proposed']['hit']
        expect['stress:%s:baseline' % g] = v['baseline']['hit']
    diffs = {}
    for run, exp in expect.items():
        if run in results:
            diffs[run] = abs(results[run]['hit_rate'] - float(exp))
    return {
        'n_rows': n_rows, 'n_runs': len(actions),
        'runs': results,
        'summary_compare': {'checked': len(diffs), 'max_abs_diff': max(diffs.values()) if diffs else None,
                            'over_tol': sorted(k for k, v in diffs.items() if v > 1e-12)},
        'key_numbers': {
            'proposed_hits': results['probe:proposed']['hits'],
            'frozen_hits': results['repair:frozen']['hits'],
            'mix_hits': results['repair:mix']['hits'],
            'targeted_hits': results['probe:proposed']['hits'],
            'mix_fails': results['repair:mix']['fails'],
            'mix_recover_post_N_fails': results['repair:mix']['recover_post_N_fails'],
            'targeted_fails': results['probe:proposed']['fails'],
            'targeted_recover_post_N_fails': results['probe:proposed']['recover_post_N_fails'],
            'frozen_fails': results['repair:frozen']['fails'],
            'n_scored': results['probe:proposed']['n'],
        },
    }


def frozen_vs_candidate(actions, seqs, caches):
    """Step-by-step frozen model vs candidate: difference, rescued, harmed."""
    prop = actions['probe:proposed']
    froz = actions['repair:frozen']
    rescued = harmed = diff = n = 0
    for i, s in enumerate(seqs):
        for t in range(WARMUP, STEPS):
            a_p = prop[(i, t)]
            a_f = froz[(i, t)]
            ok_p = bool(caches[i]['true_ok'][t][a_p])
            ok_f = bool(caches[i]['true_ok'][t][a_f])
            rescued += int((not ok_f) and ok_p)
            harmed += int(ok_f and (not ok_p))
            diff += int(ok_p) - int(ok_f)
            n += 1
    return {'scored': n, 'hit_diff': diff, 'rescued': rescued, 'harmed': harmed}


# ------------------------------------------------------------------ controlled check

def controlled_check(source):
    probes = CM.read_jsonl(source / 'probes_formal.jsonl')
    scoring = CM.read_jsonl(source / 'scoring_formal.jsonl')
    by_triple = collections.defaultdict(dict)
    for r in scoring:
        by_triple[int(r['triple'])][r['true_cause']] = r
    L0 = {int(p['triple']): float(p['L0']) for p in probes}
    chosen = {int(p['triple']): p['chosen_probe'] for p in probes}
    n_triples = len(probes)

    def summarize(choice_fn, rule_key='0.0'):
        conf = np.zeros((3, 3), dtype=int)
        und = np.zeros(3, dtype=int)
        hit = 0
        n = 0
        errw = 0
        for i in range(n_triples):
            pr = choice_fn(i)
            for ci, cause in enumerate(CAUSES):
                o = by_triple[i][cause]['all_probe_outcomes'][pr]
                p = o['p']
                pred = int(o['pred'])
                undec = max(p) < float(CFG['design']['undecided'])
                if undec:
                    und[ci] += 1
                else:
                    conf[ci, pred] += 1
                rule = o['rule_by_lam'][rule_key]
                v = o['verif'][rule]
                hit += int(bool(v['hit1']))
                n += 1
                if (rule == 'physics' and cause != 'W') or (rule == 'camera' and cause != 'S'):
                    errw += 1
        P, Rc, F = [], [], []
        for k in range(3):
            t = conf[k, k]
            col = conf[:, k].sum()
            row = conf[k].sum() + und[k]
            pr_ = t / col if col else 0.0
            rc = t / row if row else 0.0
            P.append(pr_)
            Rc.append(rc)
            F.append(2 * pr_ * rc / (pr_ + rc) if pr_ + rc else 0.0)
        return {'hit': hit / n, 'macro_f1': float(np.mean(F)),
                'confusion_rows_true_cols_pred': conf.tolist(),
                'undecided_by_cause': und.tolist(), 'error_write_count': int(errw),
                'precision': P, 'recall': Rc, 'f1': F, 'n_tasks': n}

    def farmove(l0):
        return 'move_high' if l0 < 0.50 else 'move_low'

    agree = sum(1 for i in range(n_triples) if chosen[i] == farmove(L0[i]))
    strata = {}
    for l0 in sorted(set(L0.values())):
        ids = [i for i in range(n_triples) if L0[i] == l0]
        strata[str(l0)] = {
            'n': len(ids),
            'chosen_counts': dict(collections.Counter(chosen[i] for i in ids)),
            'farmove_counts': dict(collections.Counter(farmove(L0[i]) for i in ids)),
            'agree': sum(1 for i in ids if chosen[i] == farmove(L0[i])),
        }
    cand = summarize(lambda i: chosen[i])
    farm = summarize(lambda i: farmove(L0[i]))
    diag = CM.read_json(source / 'diagnosis_formal.json')
    prop = diag['methods']['proposed']
    return {
        'n_triples': n_triples, 'n_tasks': len(scoring),
        'candidate': cand, 'farmove': farm,
        'move_low': summarize(lambda i: 'move_low'),
        'move_high': summarize(lambda i: 'move_high'),
        'retest': summarize(lambda i: 'retest'),
        'farmove_agreement': agree,
        'farmove_agreement_rate': agree / n_triples,
        'strata_by_L0': strata,
        'all_disagreements_at_L0_055': bool(
            all(chosen[i] == farmove(L0[i]) for i in range(n_triples) if abs(L0[i] - 0.55) > 1e-12)),
        'matches_diagnosis_proposed': {
            'macro_f1': abs(cand['macro_f1'] - float(prop['macro_f1'])) < 1e-12,
            'final_hit': abs(cand['hit'] - float(prop['final_hit'])) < 1e-12,
            'error_write_count': int(cand['error_write_count']) == int(prop['error_write_count']),
            'confusion': cand['confusion_rows_true_cols_pred'] == prop['confusion_rows_true_cols_pred'],
        },
        'proposed_reported': {'macro_f1': float(prop['macro_f1']), 'final_hit': float(prop['final_hit']),
                              'error_write_count': int(prop['error_write_count'])},
    }


# ------------------------------------------------------------------ detection old + new

def make_events(seqs):
    ev = []
    for i, s in enumerate(seqs):
        for e in s['events']:
            tau = int(e['step'])
            if e['type'] == 'onset':
                ev.append({'seq': i, 'group': s['group'], 'type': 'onset', 'step': tau,
                           'cause': s['states'][tau]})
            elif e['type'] == 'recovery':
                ev.append({'seq': i, 'group': s['group'], 'type': 'recovery', 'step': tau,
                           'cause': s['states'][tau - 1]})
            elif e['type'] == 'glitch':
                ev.append({'seq': i, 'group': s['group'], 'type': 'glitch', 'step': tau,
                           'cause': None})
    return ev


def detection_audit(source, frozen, seqs, caches):
    readings = np.array([s['readings'] for s in seqs])
    det_formal = CM.read_json(source / 'detection_formal.json')
    events = make_events(seqs)
    change_events = [(e['seq'], e['step'], e['type']) for e in events if e['type'] in ('onset', 'recovery')]
    out = {'by_detector': {}}
    per_event_rows = []
    for name in DETECTORS:
        params = frozen['detect']['params'][name]
        d = DT.run_detector(name, params, readings)
        alarm = d['alarm']
        old_m = DT.evaluate(seqs, {name: d}, [name])[name]
        rep = det_formal['metrics'][name]
        old_diff = max(abs(old_m['far_per100'] - rep['far_per100']),
                       abs(old_m['recall3'] - rep['recall3']),
                       abs(old_m['glitch_wrong_write_rate'] - rep['glitch_wrong_write_rate']))
        # new event caliber
        rows = []
        for e in events:
            if e['type'] not in ('onset', 'recovery'):
                continue
            r = event_outcomes(alarm[e['seq']], [(e['step'], e['type'])])[0]
            r.update(e)
            rows.append(r)
        summ = summarize_event_rows(rows)
        # stable FAR incl / excl glitch (main denominator = incl, as in hw05.detect.evaluate)
        incl_n = incl_a = excl_n = excl_a = 0
        for i, s in enumerate(seqs):
            states = s['states']
            glitch = s['glitch']
            csteps = [e['step'] for e in s['events'] if e['type'] in ('onset', 'recovery')]
            cw = set()
            for tau in csteps:
                for tt in range(tau, min(tau + ALARM_WINDOW, STEPS)):
                    cw.add(tt)
            for t in range(WARMUP, STEPS):
                if states[t] == 'N' and t not in cw:
                    incl_n += 1
                    incl_a += int(alarm[i, t])
                    if not glitch[t]:
                        excl_n += 1
                        excl_a += int(alarm[i, t])
        out['by_detector'][name] = {
            'params': params,
            'old_metrics_recomputed': {
                'far_per100': old_m['far_per100'], 'recall3': old_m['recall3'],
                'hits': int(old_m['hits']), 'misses': int(old_m['misses']),
                'n_change_events': int(old_m['n_change_events']),
                'glitch_wrong_write_rate': old_m['glitch_wrong_write_rate'],
                'stable_steps': int(old_m['stable_steps']), 'alarms_stable': int(old_m['alarms_stable']),
                'repeated_alarms': int(old_m['repeated_alarms']),
            },
            'old_metrics_reported': {k: rep[k] for k in ('far_per100', 'recall3', 'hits', 'misses',
                                                         'n_change_events', 'glitch_wrong_write_rate',
                                                         'stable_steps', 'alarms_stable', 'repeated_alarms')},
            'old_metrics_max_abs_diff': float(old_diff),
            'new_event_caliber': summ,
            'stable_far': {
                'main_including_glitch': {'alarms': incl_a, 'steps': incl_n,
                                          'far_per100': 100.0 * incl_a / max(incl_n, 1)},
                'excluding_glitch_steps': {'alarms': excl_a, 'steps': excl_n,
                                           'far_per100': 100.0 * excl_a / max(excl_n, 1)},
                'main_denominator_note': 'main caliber keeps the original denominator including glitch steps',
            },
            'event_rows': rows,
        }
        per_event_rows.extend(rows)

    # versions: actual commits and reverts for the main targeted run
    versions = collections.defaultdict(list)
    for v in CM.read_jsonl(source / 'versions.jsonl'):
        if int(v['step']) >= 0:
            versions[int(v['seq'])].append(v)
    commit_rows = []
    counts = collections.Counter()
    for e in events:
        if e['type'] not in ('onset', 'recovery'):
            continue
        tau = e['step']
        win = list(range(tau, min(tau + ALARM_WINDOW, STEPS)))
        vv = [v for v in versions[e['seq']] if int(v['step']) in win]
        if e['type'] == 'onset':
            want = 'physics' if e['cause'] == 'W' else 'camera'
            good = [v for v in vv if v['rule'] == want]
        else:
            want = 'keep'
            good = [v for v in vv if v['rule'] == 'keep'
                    and abs(float(v['params']['pW']) - 0.0) < 1e-9
                    and abs(float(v['params']['eW']) - W.E0) < 1e-9
                    and abs(float(v['params']['a']) - 0.0) < 1e-9
                    and abs(float(v['params']['s']) - 1.0) < 1e-9]
        rec = {'seq': e['seq'], 'group': e['group'], 'type': e['type'], 'step': tau,
               'cause': e['cause'], 'want_rule': want, 'ok': bool(good),
               'commit_step': int(good[0]['step']) if good else None,
               'delay': int(good[0]['step']) - tau if good else None,
               'commits_in_window': [(int(v['step']), v['rule']) for v in vv]}
        commit_rows.append(rec)
        counts[(e['type'], e['cause'], bool(good))] += 1
    out['commits'] = {
        'rows': commit_rows,
        'summary': {f'{k[0]}_{k[1]}_{"ok" if k[2] else "miss"}': v for k, v in sorted(counts.items())},
        'total_commits_by_rule': dict(collections.Counter(v['rule'] for vs in versions.values() for v in vs)),
        'n_sequences_with_commits': len(versions),
    }
    return out, per_event_rows


# ------------------------------------------------------------------ BOCPD fixed-outlier reference

def _npdf(x, mean, var):
    return math.exp(-0.5 * (x - mean) ** 2 / var) / math.sqrt(2.0 * math.pi * var)


def _log_marginal(n, S, SS, v0):
    if n == 0:
        return 0.0
    return -0.5 * (n * math.log(2.0 * math.pi) + math.log(1.0 + n * v0)
                   + (SS - S * S / n) + S * S / (n * (1.0 + n * v0)))


def bocpd_fixed_outlier_dp(z, flags, h, v0=4.0):
    """Exact BOCPD recursion when outlier marks are fixed: outliers do not transition or update."""
    z = [float(x) for x in z]
    flags = [bool(f) for f in flags]
    P = np.array([1.0])
    Ssum = np.array([0.0])
    for t, zt in enumerate(z):
        if flags[t]:
            continue
        n_old = len(P)
        s_prev = np.arange(n_old, dtype=float)
        v = 1.0 / (1.0 / v0 + s_prev)
        lik = np.array([_npdf(zt, v[i] * Ssum[i], 1.0 + v[i]) for i in range(n_old)])
        Pnew = np.zeros(n_old + 1)
        Pnew[1:] += P * (1.0 - h) * lik
        lik0 = _npdf(zt, 0.0, 1.0 + v0)
        Pnew[1] += h * P.sum() * lik0
        Z = Pnew.sum()
        Pnew /= Z
        Snew = np.zeros(n_old + 1)
        Snew[1] = zt
        if n_old > 1:
            Snew[2:] = Ssum[1:] + zt
        P, Ssum = Pnew, Snew
    return P, Ssum


def bocpd_fixed_outlier_exhaustive(z, flags, h, v0=4.0):
    """Enumerate every changepoint subset on non-outlier steps (short T only)."""
    z = [float(x) for x in z]
    flags = [bool(f) for f in flags]
    T = len(z)
    trans = [t for t in range(1, T) if not flags[t]]
    M = len(trans)
    P = np.zeros(T + 1)
    S_by_s = {}
    for mask in range(1 << M):
        C = {trans[j] for j in range(M) if (mask >> j) & 1}
        segs = []
        cur = []
        for t in range(T):
            if t in C:
                segs.append(cur)
                cur = []
            if not flags[t]:
                cur.append(z[t])
        segs.append(cur)
        logprior = len(C) * math.log(h) + (M - len(C)) * math.log(1.0 - h)
        loglik = 0.0
        for seg in segs:
            n = len(seg)
            S = sum(seg)
            SS = sum(x * x for x in seg)
            loglik += _log_marginal(n, S, SS, v0)
        w = math.exp(logprior + loglik)
        s_final = len(segs[-1])
        P[s_final] += w
        S_by_s[s_final] = sum(segs[-1])
    Z = P.sum()
    P /= Z
    return P, S_by_s


def bocpd_legacy_fixed_flags(z, flags, h, v0=4.0):
    """Replicate hw05.detect._bocpd outlier branch with fixed outlier flags.

    State is the step-run-length; on an outlier the state is frozen, but the raw prefix
    sum still includes the outlier, so later predictive means use the wrong readings.
    """
    z = [float(x) for x in z]
    flags = [bool(f) for f in flags]
    cs = np.concatenate([[0.0], np.cumsum(z)])
    P = np.array([1.0])
    for t, zt in enumerate(z):
        if flags[t]:
            # state unchanged; outlier value enters cs (raw prefix), so nothing to update in P
            continue
        n_old = len(P)  # s = 0..t
        s_prev = np.arange(n_old, dtype=float)
        v = 1.0 / (1.0 / v0 + s_prev)
        S_prev = np.array([cs[t] - cs[t - int(s)] for s in s_prev])
        lik = np.array([_npdf(zt, v[i] * S_prev[i], 1.0 + v[i]) for i in range(n_old)])
        Pnew = np.zeros(n_old + 1)
        Pnew[1:] += P * (1.0 - h) * lik
        lik0 = _npdf(zt, 0.0, 1.0 + v0)
        Pnew[1] += h * P.sum() * lik0
        Pnew /= Pnew.sum()
        P = Pnew
    # posterior run means using raw prefix sums over last s raw readings
    s = np.arange(len(P), dtype=float)
    v = 1.0 / (1.0 / v0 + s)
    S_raw = np.array([cs[len(z)] - cs[len(z) - int(k)] if k > 0 else 0.0 for k in s])
    means = v * S_raw
    return P, s, means, v


def bocpd_reference_block():
    v0 = float(CFG['detect']['tau_sigma']) ** 2
    h = 0.05
    cases = {
        'single_outlier': {'z': [0.1, -0.2, 8.0, 0.05, -0.1], 'flags': [0, 0, 1, 0, 0]},
        'consecutive_outliers': {'z': [0.1, 6.0, -7.0, 0.2], 'flags': [0, 1, 1, 0]},
        'outlier_first': {'z': [9.0, 0.1, -0.1, 0.05], 'flags': [1, 0, 0, 0]},
    }
    out = {'v0': v0, 'h': h, 'cases': {}}
    for name, c in cases.items():
        z, flags = c['z'], c['flags']
        P_dp, S_dp = bocpd_fixed_outlier_dp(z, flags, h, v0)
        P_ex, S_ex = bocpd_fixed_outlier_exhaustive(z, flags, h, v0)
        n_pad = max(len(P_dp), len(P_ex))
        a = np.zeros(n_pad)
        b = np.zeros(n_pad)
        a[:len(P_dp)] = P_dp
        b[:len(P_ex)] = P_ex
        max_p = float(np.max(np.abs(a - b)))
        s_dom = int(np.argmax(P_dp))
        n_eff = s_dom
        S_dom = float(S_dp[s_dom]) if s_dom < len(S_dp) else 0.0
        v_dom = 1.0 / (1.0 / v0 + s_dom)
        mean_dom = v_dom * S_dom
        P_leg, s_leg, means_leg, v_leg = bocpd_legacy_fixed_flags(z, flags, h, v0)
        s_leg_dom = int(np.argmax(P_leg))
        # reference invariance to the value of flagged outliers
        z2 = list(z)
        for i, f in enumerate(flags):
            if f:
                z2[i] = 100.0 if z2[i] >= 0 else -100.0
        P_dp2, _ = bocpd_fixed_outlier_dp(z2, flags, h, v0)
        inv = float(np.max(np.abs(P_dp - P_dp2)))
        valid_sum = sum(z[i] for i in range(len(z)) if not flags[i])
        out['cases'][name] = {
            'z': z, 'flags': flags,
            'dp_vs_exhaustive_max_abs_p': max_p,
            'posterior_over_s': P_dp.tolist(),
            'dominant_s': s_dom,
            'effective_count': n_eff,
            'effective_sum': S_dom,
            'valid_sum_all': valid_sum,
            'posterior_mean': mean_dom,
            'posterior_var': v_dom,
            'legacy_dominant_s': s_leg_dom,
            'legacy_mean_at_reference_s': float(means_leg[s_dom]) if s_dom < len(means_leg) else None,
            'legacy_p_at_reference_s': float(P_leg[s_dom]) if s_dom < len(P_leg) else None,
            'legacy_mean_at_its_dominant_s': float(means_leg[s_leg_dom]) if s_leg_dom < len(means_leg) else None,
            'reference_invariant_to_outlier_value_max_abs_p': inv,
            'ok': bool(max_p < 1e-12 and inv < 1e-15),
        }
    out['ok'] = all(v['ok'] for v in out['cases'].values())
    return out


# ------------------------------------------------------------------ calibration formula

def calibration_block():
    m, mu, e0, e1, L0v = W.M0, W.MU0, W.E0, W.E1, W.L0
    s = (e1 / e0) ** 2
    a = L0v * (1.0 - s)
    phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    binary_equal = phi(a / (2.0 * SIG))
    old_wrong = phi(a / SIG)
    # three-class equal priors W(0), S(a), O(0): optimal threshold for S vs {W,O}
    thr = a / 2.0 + (SIG ** 2) * math.log(2.0) / a
    p_s_correct = phi((a - thr) / SIG)
    p_other_correct = phi(thr / SIG)
    three_class = (1.0 / 3.0) * p_s_correct + (2.0 / 3.0) * p_other_correct
    return {
        'a': a, 'sigma': SIG, 'delta_over_sigma': a / SIG, 'delta_over_2sigma': a / (2.0 * SIG),
        'binary_equal_prior_correct': binary_equal,
        'binary_equal_prior_phi_a_over_2sigma': binary_equal,
        'old_formula_phi_a_over_sigma': old_wrong,
        'three_class_equal_prior_1to2_threshold': thr,
        'three_class_equal_prior_correct': three_class,
        'target_approx': 0.95869,
        'ok': bool(abs(binary_equal - 0.95869) < 5e-5),
        'note': ('Equal-prior binary Gaussian classification with means 0 and a and variance sigma^2 '
                 'has accuracy Phi(a/(2 sigma)); the old audit used Phi(a/sigma). For three equal '
                 'priors W/S/O the S-vs-others threshold is a/2 + sigma^2 ln(2)/a.'),
    }


# ------------------------------------------------------------------ stress alarm check

def stress_check(source, frozen):
    dg = CM.read_json(source / 'detection_stress_groups.json')['groups']
    tr = CM.read_json(source / 'transfer.json')
    main = frozen['detect']['main_detector']
    rows = {}
    old_trigger = False
    new_trigger = False
    for g in STRESS_GROUPS:
        dm = dg[g][main]
        perf = tr['stress'][g]['proposed']
        reasons = []
        if perf['hit'] < 0.80:
            reasons.append('hit<0.80')
        if dm['far_per100'] > FAR_LIMIT:
            reasons.append('far>%.1f' % FAR_LIMIT)
        if dm['recall3'] < RECALL_TARGET:
            reasons.append('recall<%.2f' % RECALL_TARGET)
        old_trigger = old_trigger or bool(perf['hit'] < 0.80)
        new_trigger = new_trigger or bool(reasons)
        rows[g] = {
            'proposed_hit': perf['hit'], 'baseline_hit': tr['stress'][g]['baseline']['hit'],
            'harmed': perf['harmed'], 'cost_mean': perf['cost_mean'],
            'detector': main,
            'far_per100': dm['far_per100'], 'recall3': dm['recall3'],
            'glitch_wrong_write_rate': dm['glitch_wrong_write_rate'],
            'stable_alarms': dm['alarms_stable'], 'stable_steps': dm['stable_steps'],
            'old_trigger_reason_hit_lt_0.80': bool(perf['hit'] < 0.80),
            'revised_trigger_reasons': reasons,
        }
    return {
        'rows': rows,
        'old_withdrawal_condition_triggered': old_trigger,
        'revised_withdrawal_condition_triggered': new_trigger,
        'condition': ('old hw05.verify only tested proposed hit < 0.80; revised also checks '
                      'detection FAR > 2/100 and recall < 0.80 per stress group'),
        'ok': True,
    }


# ------------------------------------------------------------------ piecewise linear vs true smooth

class LawWorld(S.TruthWorld):
    """smooth_wall stress world with an explicitly named restitution family."""

    def __init__(self, m, mu, e0, e1, L0v, family, smooth):
        super().__init__(m, mu, e0, e1, L0v, kind='smooth', smooth=smooth)
        self.family = family

    def law_for(self, state):
        c, w, hi0, hi1, lo = self.smooth
        hi = hi1 if state == 'W' else hi0
        return (c, w, self.family, hi, lo)


def make_smooth_sequence(seed, idx, group, family):
    """Replicates hw05.stream.make_sequence for stress='smooth_wall' with a named law family."""
    sidx = STRESS_GROUPS.index('smooth_wall') + 1
    rng = S._rng(seed, idx, 0, sidx)
    m, mu, e0, L0v = W.M0, W.MU0, W.E0, W.L0
    delta = float(rng.uniform(*CFG['controlled']['delta']))
    e1 = e0 - delta
    c, w = CFG['stress']['smooth_wall']['c'], CFG['stress']['smooth_wall']['w']
    hi0, hi1 = CFG['stress']['smooth_wall']['hi']
    smooth = (c, w, hi0, hi1, CFG['stress']['smooth_wall']['lo'])
    causes = ['W']
    world = LawWorld(m, mu, e0, e1, L0v, family, smooth)
    states = ['N'] * STEPS
    glitch = [False] * STEPS
    events = []
    if group == 'glitch':
        for t in S._glitch_steps(rng):
            glitch[t] = True
            events.append({'step': t, 'type': 'glitch'})
    elif group in ('change', 'recover'):
        tau = int(rng.integers(CFG['online']['change_start'][0], CFG['online']['change_start'][1] + 1))
        cause = causes[int(rng.integers(0, len(causes)))]
        if group == 'change':
            states[tau:] = [cause] * (STEPS - tau)
            events.append({'step': tau, 'type': 'onset'})
        else:
            dur = int(rng.integers(CFG['online']['recover_duration'][0],
                                   CFG['online']['recover_duration'][1] + 1))
            states[tau:tau + dur] = [cause] * dur
            events.append({'step': tau, 'type': 'onset'})
            events.append({'step': tau + dur, 'type': 'recovery'})
    rng_read = S._rng(seed, idx, 1, sidx)
    noise = rng_read.normal(0.0, SIG, STEPS)
    means = np.array([world.mean_reading(st, L0v, W.J0) for st in states])
    matched_offset = float(world.mean_reading('W', L0v, W.J0) - world.mean_reading('N', L0v, W.J0))
    offsets = np.zeros(STEPS)
    for t in range(STEPS):
        if glitch[t]:
            offsets[t] = matched_offset
    readings = means + noise + offsets
    probe_noise = rng_read.normal(0.0, SIG, size=(STEPS, len(S.PROBE_NAMES)))
    probe_means = {st: {p: world.mean_probe(st, p) for p in S.PROBE_NAMES} for st in ('N', 'W', 'S')}
    rng_task = S._rng(seed, idx, 3, sidx)
    goals = rng_task.uniform(*CFG['evaluate']['verify']['goals'], STEPS)
    task_m = rng_task.uniform(*CFG['evaluate']['verify']['slider_m'], STEPS)
    task_mu = rng_task.uniform(*CFG['evaluate']['verify']['slider_mu'], STEPS)
    ruler_x = rng_task.uniform(*CFG['evaluate']['verify']['ruler'], STEPS)
    ruler_eps = rng_task.normal(0.0, SIG, STEPS)
    stop_wall = rng_task.uniform(*CFG['evaluate']['verify']['stop_wall'], STEPS)
    stop_J = rng_task.uniform(*CFG['evaluate']['verify']['stop_impulse'], STEPS)
    return {
        'idx': int(idx), 'seed': int(seed), 'group': group, 'stress': 'smooth_wall',
        'delta': delta, 'e1': e1, 'mu': mu, 'm': m, 'e0': e0, 'L0': L0v,
        'kind': 'smooth', 'cam_bias': 0.0, 'smooth': smooth,
        'states': states, 'glitch': glitch, 'events': events,
        'means': means, 'noise': noise, 'offsets': offsets, 'readings': readings,
        'probe_noise': probe_noise, 'probe_means': probe_means,
        'matched_offset': matched_offset,
        'goals': goals, 'task_m': task_m, 'task_mu': task_mu,
        'ruler_x': ruler_x, 'ruler_eps': ruler_eps, 'stop_wall': stop_wall, 'stop_J': stop_J,
        'world': world,
    }


def _smooth_split(seed, n, family):
    groups = CFG['online']['groups']
    per = n // len(groups)
    out = []
    for g_i, g in enumerate(groups):
        for k in range(per):
            out.append(make_smooth_sequence(seed, g_i * per + k, g, family))
    return out


def law_comparison(source, frozen, stress_seqs):
    """Piecewise-linear vs true logistic restitution under the same smooth_wall stress seeds."""
    seed = CFG['seeds']['stress']
    n = CFG['counts']['stress']
    params = frozen['detect']['params']
    main = frozen['detect']['main_detector']
    shallow = frozen['design']['shallow']
    lam = float(frozen['design']['lam_star'])
    lowconf = float(frozen['online']['lowconf_threshold'])
    budget = int(frozen['online']['budget_main'])
    out = {'families': {}, 'note': ('hw05 stream.py law_for returns family "linear" (piecewise linear) '
                                    'for the group named smooth_wall; here the same seeds are run with '
                                    'family "linear" (named piecewise_linear) and family "smooth" (logistic).')}
    for fam, label in (('linear', 'piecewise_linear'), ('smooth', 'smooth_logistic')):
        seqs = _smooth_split(seed, n, fam)
        # verify the linear replication matches the hw05 stress sequences exactly
        if fam == 'linear':
            ref = stress_seqs['smooth_wall']
            max_y = max(float(np.max(np.abs(seqs[i]['readings'] - ref[i]['readings']))) for i in range(n))
            out['linear_replication_max_abs_reading_diff'] = max_y
        readings = np.array([s['readings'] for s in seqs])
        det = DT.run_detector(main, params[main], readings)
        old_m = DT.evaluate(seqs, {main: det}, [main])[main]
        ev_rows = []
        for i, s in enumerate(seqs):
            for e in s['events']:
                if e['type'] in ('onset', 'recovery'):
                    r = event_outcomes(det['alarm'][i], [(e['step'], e['type'])])[0]
                    r.update({'seq': i, 'group': s['group'], 'cause': s['states'][e['step']] if e['type'] == 'onset' else s['states'][e['step'] - 1]})
                    ev_rows.append(r)
        ev_sum = summarize_event_rows(ev_rows)
        prop = E.run_one(seqs, params, main, 'proposed', budget, 'targeted', lam, shallow,
                         lowconf, seed, method_code=0)
        base = E.run_one(seqs, params, main, 'multi_task', budget, 'targeted', lam, shallow,
                         lowconf, seed, method_code=1)
        out['families'][label] = {
            'family': fam,
            'law': {'c': CFG['stress']['smooth_wall']['c'], 'w': CFG['stress']['smooth_wall']['w'],
                    'hi': CFG['stress']['smooth_wall']['hi'], 'lo': CFG['stress']['smooth_wall']['lo']},
            'detection': {'far_per100': old_m['far_per100'], 'recall3': old_m['recall3'],
                          'glitch_wrong_write_rate': old_m['glitch_wrong_write_rate'],
                          'hits_old': int(old_m['hits']), 'n_change_events': int(old_m['n_change_events']),
                          'new_event': ev_sum},
            'proposed': {'hit': prop['metrics']['hit'], 'hit_old': prop['metrics']['hit_old'],
                         'harmed': prop['metrics']['harmed'], 'cost_mean': prop['metrics']['cost_mean'],
                         'probe_count_mean': prop['metrics']['probe_count_mean'],
                         'stable_hit': prop['metrics']['stable_hit'],
                         'glitch_wrong_write_rate': prop['metrics']['glitch_wrong_write_rate']},
            'baseline_multi_task': {'hit': base['metrics']['hit'], 'cost_mean': base['metrics']['cost_mean']},
        }
    out['ok'] = True
    return out


# ------------------------------------------------------------------ selftests

def selftests():
    checks = {}

    def expect(name, got, want):
        checks[name] = {'got': got, 'want': want, 'ok': got == want}

    # 1 all on
    rows = event_outcomes([1, 1, 1, 1, 1], [(2, 'onset'), (2, 'recovery')])
    expect('all_on_onset_old', rows[0]['old_hit'], True)
    expect('all_on_onset_new', rows[0]['new_hit'], False)
    expect('all_on_recovery_old', rows[1]['old_hit'], True)
    expect('all_on_recovery_new', rows[1]['new_hit'], False)
    # 2 all off
    rows = event_outcomes([0, 0, 0, 0, 0], [(2, 'onset'), (2, 'recovery')])
    expect('all_off_onset_old', rows[0]['old_hit'], False)
    expect('all_off_onset_new', rows[0]['new_hit'], False)
    expect('all_off_recovery_pre_off', rows[1]['pre_off'], True)
    expect('all_off_recovery_new', rows[1]['new_hit'], False)
    # 3 first onset (rising edge) and pre-existing alarm at onset
    rows = event_outcomes([0, 0, 1, 0, 0], [(2, 'onset')])
    expect('first_onset_old', rows[0]['old_hit'], True)
    expect('first_onset_new', rows[0]['new_hit'], True)
    expect('first_onset_delay', rows[0]['delay_new'], 0)
    rows = event_outcomes([1, 1, 1, 0, 0], [(1, 'onset')])
    expect('pre_lit_onset_old', rows[0]['old_hit'], True)
    expect('pre_lit_onset_new', rows[0]['new_hit'], False)
    # 4 recovery: on before tau, off inside the 3-step window
    rows = event_outcomes([1, 1, 0, 0, 0], [(2, 'recovery')])
    expect('recovery_old', rows[0]['old_hit'], False)
    expect('recovery_new', rows[0]['new_hit'], True)
    expect('recovery_delay', rows[0]['delay_new'], 0)
    rows = event_outcomes([1, 1, 1, 0, 0], [(2, 'recovery')])
    expect('recovery_window_old', rows[0]['old_hit'], True)
    expect('recovery_window_new', rows[0]['new_hit'], True)
    expect('recovery_window_delay', rows[0]['delay_new'], 1)
    rows = event_outcomes([1, 1, 1, 1, 1, 0], [(2, 'recovery')])
    expect('recovery_late_old', rows[0]['old_hit'], True)
    expect('recovery_late_new', rows[0]['new_hit'], False)
    # 5 consecutive bad points: no extra rising edges, recovery clears
    rows = event_outcomes([0, 0, 1, 1, 1, 0, 0], [(2, 'onset'), (3, 'onset'), (5, 'recovery')])
    expect('consecutive_onset2_new', rows[0]['new_hit'], True)
    expect('consecutive_onset3_new', rows[1]['new_hit'], False)
    expect('consecutive_recovery5_new', rows[2]['new_hit'], True)
    expect('consecutive_recovery5_old', rows[2]['old_hit'], False)
    checks['ok'] = all(v['ok'] for k, v in checks.items() if k != 'ok')
    return checks


# ------------------------------------------------------------------ errors.md

def write_errors_md(path, audit):
    dc = audit['digest_checks']
    det = audit['recomputed']['detection']['by_detector']
    bm = det['bocpd_mix']
    bp = det['bocpd']
    ctrl = audit['recomputed']['controlled']
    st = audit['stress_alarm_check']
    cal = audit['calibration_formula']
    law = audit['law_comparison']['families']
    lines = []
    A = lines.append
    A('# HW-05R / 01 旧账重放差异清单（errors.md）')
    A('')
    A('- 来源：`%s`（只读）；输出：`%s`；生成时间：%s' % (audit['source_rel'], audit['run_rel'], audit['timestamp']))
    A('- 摘要核对：SHA256SUMS %d 项、冻结代码 %d 项、冻结输入 %d 项、旧项目文件 %d 项；全部一致=%s'
      % (dc['sha256sums']['count'], dc['frozen_code']['count'], dc['frozen_inputs']['count'],
         dc['old_files']['count'], dc['all_ok']))
    A('')
    A('## 1. 恢复召回口径（原口径把“仍在亮灯”算作恢复成功）')
    A('')
    A('- 源码位置：`hw05/detect.py:273-291`（窗口内任意 alarm 即计 hit）。')
    A('- 原字段/原值：`recall3 = 94/96 = 0.979`（onset 62/64、recovery 32/32；恢复前一步 32/32 均已亮灯）。')
    A('- 修订字段/修订值（bocpd_mix）：onset 窗口报警 %d/64，onset 新上升沿 %d/64；recovery 窗口亮灯 %d/32，三步内灭灯 %d/32，恢复前未报警 %d；合计旧口径 %d/96、新口径 %d/96。'
      % (bm['new_event_caliber']['onset_old'], bm['new_event_caliber']['onset_rising'],
         bm['new_event_caliber']['recovery_old'], bm['new_event_caliber']['recovery_falling'],
         bm['new_event_caliber']['pre_off'], bm['new_event_caliber']['old_total'],
         bm['new_event_caliber']['new_total']))
    A('- 对照（普通 bocpd）：旧口径 %d/96、新口径 %d/96（onset 上升沿 %d、recovery 灭灯 %d）；正式稳定误报 %d/%d = %.2f/100。'
      % (bp['new_event_caliber']['old_total'], bp['new_event_caliber']['new_total'],
         bp['new_event_caliber']['onset_rising'], bp['new_event_caliber']['recovery_falling'],
         bp['old_metrics_recomputed']['alarms_stable'], bp['old_metrics_recomputed']['stable_steps'],
         bp['old_metrics_recomputed']['far_per100']))
    A('- 公式：onset 新口径 = 窗口 [τ, τ+2] 内存在 alarm[t]=1 且 alarm[t-1]=0（t=0 视为上升沿）；recovery 新口径 = alarm[τ-1]=1 且窗口内存在 alarm[t]=0；alarm[τ-1]=0 的恢复单列 pre_off，不计成功。')
    A('- 差异：新口径下 bocpd_mix 88/96 低于普通 bocpd 92/96，原排名反转；原 97.9% 不宜直接用于答辩。')
    A('')
    A('## 2. 稳定误报分母（含毛刺 / 排除毛刺）')
    A('')
    A('- 源码位置：`hw05/detect.py:250-265`（主口径把 glitch 步计入稳定步分母与分子）。')
    A('- 主口径（保留原分母）：bocpd_mix %d/%d = %.2f/100 步；排除毛刺步：%d/%d = %.2f/100 步。'
      % (bm['stable_far']['main_including_glitch']['alarms'], bm['stable_far']['main_including_glitch']['steps'],
         bm['stable_far']['main_including_glitch']['far_per100'],
         bm['stable_far']['excluding_glitch_steps']['alarms'], bm['stable_far']['excluding_glitch_steps']['steps'],
         bm['stable_far']['excluding_glitch_steps']['far_per100']))
    A('- 普通 bocpd：含毛刺 %d/%d = %.2f/100；排除毛刺 %d/%d = %.2f/100。'
      % (bp['stable_far']['main_including_glitch']['alarms'], bp['stable_far']['main_including_glitch']['steps'],
         bp['stable_far']['main_including_glitch']['far_per100'],
         bp['stable_far']['excluding_glitch_steps']['alarms'], bp['stable_far']['excluding_glitch_steps']['steps'],
         bp['stable_far']['excluding_glitch_steps']['far_per100']))
    A('- 说明：主口径仍按原注册分母（含毛刺）报告 2.19/100（未达 ≤2）；排除毛刺后 1.75/100 仅作口径对照，不替换主检验。')
    A('')
    A('## 3. 压力组告警条件（只查命中不查误报）')
    A('')
    A('- 源码位置：`hw05/verify.py:1458-1460`（仅 `proposed hit < 0.80`）。')
    A('- 原字段/原值：撤回条件“仅精确匹配构造有效”标记为 未触发（所有压力组命中 ≥ 0.8888）。')
    A('- 修订字段/修订值：同时检查命中、稳定误报 > 2/100、召回 < 0.80；修订后 触发=%s。' % st['revised_withdrawal_condition_triggered'])
    for g, r in st['rows'].items():
        A('  - %s：proposed 命中 %.4f、FAR %.2f/100、召回 %.3f、毛刺错写率 %.3f；触发原因 %s'
          % (g, r['proposed_hit'], r['far_per100'], r['recall3'], r['glitch_wrong_write_rate'],
             ','.join(r['revised_trigger_reasons']) or '无'))
    A('- 差异：unknown_friction（FAR 69.81）与 smooth_wall（FAR 18.38）检测明显失准，原报告“未触发”与事实不符。')
    A('')
    A('## 4. 静态校准等先验概率公式')
    A('')
    A('- 源码位置：`hw05/audit.py:192`（使用 Φ(a/σ)）。')
    A('- 原字段/原值：`calibration_S_vs_others_ideal = %.6f`（Φ(a/σ)）。' % cal['old_formula_phi_a_over_sigma'])
    A('- 修订字段/修订值：等先验二分类最优正确率 Φ(a/(2σ)) = %.6f（a=%.12f, σ=%.3f）；旧公式高估。'
      % (cal['binary_equal_prior_correct'], cal['a'], cal['sigma']))
    A('- 三类等先验合并（W/S/O 各 1/3）需用 1:2 不等先验阈值 a/2 + σ² ln2 / a = %.6f，正确率 %.6f。'
      % (cal['three_class_equal_prior_1to2_threshold'], cal['three_class_equal_prior_correct']))
    A('- 说明：不改变物理等价式（同墙 W/S 差 6.66e-16），只修正信息上界数值。')
    A('')
    A('## 5. “smooth_wall”实际是分段线性律')
    A('')
    A('- 源码位置：`hw05/stream.py:38-41`（`law_for` 固定返回 `linear`），压力组名 `smooth_wall`。')
    A('- 修订：并列两组——名称准确的 `piecewise_linear`（family=linear）与真正平滑律 `smooth_logistic`（family=smooth，hw04 logistic）。')
    for lab in ('piecewise_linear', 'smooth_logistic'):
        f = law[lab]
        A('- %s：检测 FAR %.2f/100、召回 %.3f、新口径 %d/96；proposed 命中 %.4f（旧 %.4f）、基线 %.4f、成本 %.4f。'
          % (lab, f['detection']['far_per100'], f['detection']['recall3'],
             f['detection']['new_event']['new_total'], f['proposed']['hit'], f['proposed']['hit_old'],
             f['baseline_multi_task']['hit'], f['proposed']['cost_mean']))
    A('- 差异：原报告 smooth_wall 的压力结论只对应分段线性律；换成 logistic 平滑律后数值变化见上，不能把两者混称。')
    A('')
    A('## 6. BOCPD 离群分支的充分统计量不一致')
    A('')
    A('- 源码位置：`hw05/detect.py:88-121`（离群步冻结运行长度 P，但后续 S_s 仍用包含离群值的原始前缀和）。')
    ref = audit['bocpd_outlier_reference']
    for name, c in ref['cases'].items():
        A('- 例 %s：z=%s，固定离群标记=%s；参考后验主导有效计数 %d、有效和 %.4f、后验均值 %.6f、方差 %.6f；旧式实现在同一 s 的后验均值 %.6f；DP 与穷举最大差 %.2e；改变离群值后参考后验最大差 %.2e。'
          % (name, c['z'], c['flags'], c['effective_count'], c['effective_sum'],
             c['posterior_mean'], c['posterior_var'], c['legacy_mean_at_reference_s'],
             c['dp_vs_exhaustive_max_abs_p'], c['reference_invariant_to_outlier_value_max_abs_p']))
    A('- 公式：固定离群标记时，离群步不发生转移也不进入运行统计量；段边缘似然 p(y)=∫N(y|μ,1)N(μ|0,v0)dμ，穷举所有非离群变点子集与 DP 一致。')
    A('')
    A('## 7. 恢复后失败位置分解（探索性，原样本）')
    A('')
    acts = audit['recomputed']['actions_replay']['key_numbers']
    A('- 原样本 128 条、8704 个计分步：targeted 命中 %d（失败 %d），冻结 %d（失败 %d），mix 命中 %d（失败 %d）。'
      % (acts['proposed_hits'], acts['targeted_fails'], acts['frozen_hits'], acts['frozen_fails'],
         acts['mix_hits'], acts['mix_fails']))
    A('- mix 的 %d 次失败中 %d 次落在恢复序列恢复步之后的 N 段（targeted 为 %d 次）；targeted 与 mix 差 %d 次中的 %d 次（%.1f%%）位于恢复之后。'
      % (acts['mix_fails'], acts['mix_recover_post_N_fails'], acts['targeted_recover_post_N_fails'],
         acts['proposed_hits'] - acts['mix_hits'],
         acts['mix_recover_post_N_fails'],
         100.0 * acts['mix_recover_post_N_fails'] / max(acts['proposed_hits'] - acts['mix_hits'], 1)))
    A('- 注：此为位置分解，未证明回退的因果贡献；02 的 2×2 对照给出因果拆分。原样本分析仅作探索，不重选原主比较。')
    A('')
    A('## 8. 其它口径注记')
    A('')
    A('- `holdout.jsonl` 的 `hit_old` 是逐步影子旧模型（带前几步修正），不是全程冻结模型；全程冻结命中 %d/8704 需从 actions 重放。' % acts['frozen_hits'])
    A('- `pred` 是固定旧均值预测，`pred_model` 才是影子模型预测；两者不可混称。')
    A('- 在线第三类来自稳定态 N（`hw05/repair.py:29-36`），不能当作坏点 O 的独立识别率。')
    A('- 受控宏 F1 复核：proposed %.4f（命中 %.4f、错写 %d）；远移墙规则 %.4f（命中 %.4f，%d/512 与候选一致，全部差异位于 L0=0.55）。'
      % (ctrl['candidate']['macro_f1'], ctrl['candidate']['hit'], ctrl['candidate']['error_write_count'],
         ctrl['farmove']['macro_f1'], ctrl['farmove']['hit'], ctrl['farmove_agreement']))
    CM.write_text(path, '\n'.join(lines) + '\n')


# ------------------------------------------------------------------ main audit

def run(source_rel, out_rel):
    t0 = time.time()
    source_rel = str(source_rel).replace('\\', '/').rstrip('/')
    out_rel = str(out_rel).replace('\\', '/').rstrip('/')
    if not source_rel.startswith('results/hw05_') or source_rel.startswith('results/hw05r_'):
        raise ValueError('source must be an existing results/hw05_* directory')
    source = CM.check_path(source_rel)
    if not source.is_dir():
        raise ValueError('source directory missing: ' + source_rel)
    Rdir = CM.create_run(out_rel)
    env = CM.env_snapshot(source_rel, out_rel)
    CM.dump_json(Rdir / 'env.json', env)

    frozen = CM.read_json(source / 'frozen.json')
    source_env = CM.read_json(source / 'env.json')
    transfer = CM.read_json(source / 'transfer.json')
    metrics = CM.read_json(source / 'metrics.json')

    # 1. digests
    dig = digest_checks(source, frozen, source_env)

    # 2. regenerate environments and check alignment
    seqs, stress_seqs = regen_environments(frozen)
    align, caches = alignment_checks(source, seqs, stress_seqs)

    # 3. recompute archived numbers
    hrows = CM.read_jsonl(source / 'holdout.jsonl')
    hold = holdout_summary(source, hrows, caches, transfer)
    actions_rows = collections.defaultdict(dict)
    with (source / 'actions.jsonl').open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                actions_rows[r['run']][(int(r['seq']), int(r['step']))] = int(r['action'])
    replay = replay_actions(source, seqs, stress_seqs, caches)
    fvc = frozen_vs_candidate(actions_rows, seqs, caches)
    ctrl = controlled_check(source)
    det, per_event_rows = detection_audit(source, frozen, seqs, caches)
    det['commits'].pop('rows', None)

    # 4. reference blocks
    ref = bocpd_reference_block()
    cal = calibration_block()
    st = stress_check(source, frozen)
    law = law_comparison(source, frozen, stress_seqs)
    self = selftests()

    # 5. per_event.csv
    csv_fields = ['seq', 'group', 'event_type', 'step', 'cause', 'detector', 'old_hit', 'new_hit',
                  'rising_step', 'falling_step', 'pre_alarm', 'pre_off', 'delay_old', 'delay_new',
                  'window_alarm', 'commit_step', 'commit_rule', 'commit_ok', 'note']
    commit_by_key = {}
    # commit rows are for the main targeted run (versions.jsonl); recompute from detection audit
    versions = collections.defaultdict(list)
    for v in CM.read_jsonl(source / 'versions.jsonl'):
        if int(v['step']) >= 0:
            versions[int(v['seq'])].append(v)
    events_all = make_events(seqs)
    for e in events_all:
        if e['type'] in ('onset', 'recovery'):
            tau = e['step']
            win = list(range(tau, min(tau + ALARM_WINDOW, STEPS)))
            vv = [v for v in versions[e['seq']] if int(v['step']) in win]
            if e['type'] == 'onset':
                want = 'physics' if e['cause'] == 'W' else 'camera'
                good = [v for v in vv if v['rule'] == want]
            else:
                good = [v for v in vv if v['rule'] == 'keep']
            commit_by_key[(e['seq'], e['step'])] = (
                int(good[0]['step']) if good else None,
                good[0]['rule'] if good else '',
                bool(good),
            )
    rows_csv = []
    for name in DETECTORS:
        for r in det['by_detector'][name]['event_rows']:
            key = (r['seq'], r['step'])
            cstep, crule, cok = commit_by_key.get(key, (None, '', ''))
            rows_csv.append({
                'seq': r['seq'], 'group': r['group'], 'event_type': r['type'], 'step': r['step'],
                'cause': r['cause'], 'detector': name, 'old_hit': r['old_hit'], 'new_hit': r['new_hit'],
                'rising_step': r['rising_step'], 'falling_step': r['falling_step'],
                'pre_alarm': r['pre_alarm'], 'pre_off': r['pre_off'],
                'delay_old': r['delay_old'], 'delay_new': r['delay_new'],
                'window_alarm': ''.join('1' if x else '0' for x in r['window_alarm']),
                'commit_step': cstep if name == 'bocpd_mix' else '',
                'commit_rule': crule if name == 'bocpd_mix' else '',
                'commit_ok': cok if name == 'bocpd_mix' else '',
                'note': '',
            })
    CM.dump_csv(Rdir / 'per_event.csv', csv_fields, rows_csv)

    # 6. audit.json
    audit = {
        'stage': 'HW-05R 01 re-audit of HW-05_02',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'run_rel': out_rel, 'source_rel': source_rel,
        'env': {'python': env['python'], 'numpy': env['numpy'], 'platform': env['platform']},
        'digest_checks': dig,
        'sample_alignment': align,
        'old_report': {
            'primary_diff': transfer['primary']['diff'], 'primary_ci95': transfer['primary']['ci95'],
            'primary_passed': transfer['primary']['passed'],
            'detection_formal': {k: det['by_detector'][k]['old_metrics_reported'] for k in DETECTORS},
        },
        'recomputed': {
            'holdout': hold,
            'actions_replay': replay,
            'frozen_vs_candidate': fvc,
            'controlled': ctrl,
            'detection': det,
        },
        'bocpd_outlier_reference': ref,
        'calibration_formula': cal,
        'stress_alarm_check': st,
        'law_comparison': law,
        'selftests': self,
        'blocked': bool(not dig['all_ok'] or not align['ok']),
        'blocking_reasons': [k for k, ok in (('digest_checks', dig['all_ok']),
                                              ('sample_alignment', align['ok'])) if not ok],
        'elapsed_sec': time.time() - t0,
    }
    # key acceptance flags
    k = replay['key_numbers']
    audit['acceptance'] = {
        'digests_29_15_10_182': bool(dig['all_ok']),
        'hits_8677_7973_8423': bool(k['proposed_hits'] == 8677 and k['frozen_hits'] == 7973
                                    and k['mix_hits'] == 8423),
        'mix_post_recovery_fails_212': bool(k['mix_recover_post_N_fails'] == 212),
        'controlled_tasks_1536': bool(ctrl['n_tasks'] == 1536),
        'farmove_agreement_435': bool(ctrl['farmove_agreement'] == 435),
        'events_62_61_32_27': bool(
            det['by_detector']['bocpd_mix']['new_event_caliber']['onset_old'] == 62
            and det['by_detector']['bocpd_mix']['new_event_caliber']['onset_rising'] == 61
            and det['by_detector']['bocpd_mix']['new_event_caliber']['recovery_old'] == 32
            and det['by_detector']['bocpd_mix']['new_event_caliber']['recovery_falling'] == 27),
        'bocpd_new_92_of_96': bool(det['by_detector']['bocpd']['new_event_caliber']['new_total'] == 92),
        'outlier_reference_ok': bool(ref['ok']),
        'calibration_0_95869': bool(cal['ok']),
        'selftests_ok': bool(self['ok']),
        'stress_revised_triggered': bool(st['revised_withdrawal_condition_triggered']),
    }
    CM.dump_json(Rdir / 'audit.json', audit)
    write_errors_md(Rdir / 'errors.md', audit)

    print('audit written to', Rdir, 'elapsed=%.1fs' % audit['elapsed_sec'])
    print('  digests 29/15/10/182:', dig['sha256sums']['count'], dig['frozen_code']['count'],
          dig['frozen_inputs']['count'], dig['old_files']['count'], 'ok=', dig['all_ok'])
    print('  hits proposed/frozen/mix:', k['proposed_hits'], k['frozen_hits'], k['mix_hits'],
          'mix post-recovery fails:', k['mix_recover_post_N_fails'])
    print('  events bocpd_mix old/new:', det['by_detector']['bocpd_mix']['new_event_caliber']['old_total'],
          det['by_detector']['bocpd_mix']['new_event_caliber']['new_total'],
          'bocpd old/new:', det['by_detector']['bocpd']['new_event_caliber']['old_total'],
          det['by_detector']['bocpd']['new_event_caliber']['new_total'])
    print('  calibration binary:', cal['binary_equal_prior_correct'], 'old:', cal['old_formula_phi_a_over_sigma'])
    print('  blocked:', audit['blocked'], 'acceptance:', audit['acceptance'])
    return audit


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    run(args.source, args.out)
