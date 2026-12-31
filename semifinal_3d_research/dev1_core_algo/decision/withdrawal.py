"""Q4/02 randomized near/far S0->S1->S2 time-ordered withdrawal experiment (dev seed withheld, n=120)."""
import argparse
import csv
import json
import math
from collections import Counter

import numpy as np

from common_r import R_DIR, canonical_json, sha256_text, write_json
from paired import worlds as W
from paired import physics as PH
from decision import inference as INF
from decision import source_effect as SE

WD_SEED = None  # dev seed consumed and withheld from the public copy
WD_N = 120
WD_METHODS = ('mean_hit', 'worst_minimax', 'candidate_source')


def _ev_with(ev, extra):
    out = dict(ev)
    out['calibration'] = list(ev['calibration']) + list(extra)
    out['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in out.items()
                                                         if k != 'evidence_sha256'}))
    return out


def _leading(diag):
    if not diag.get('ok'):
        return 'unresolved'
    w_drag = 0.0; w_sensor = 0.0
    for h in diag['hypotheses']:
        w = float(h['weight']); name = h['name']
        if name in ('const_nom', 'linear_nom'):
            w_drag += w
        elif name == 'const_sensor':
            w_sensor += w
        else:
            if abs(float(h.get('k', 0.0))) >= 0.04:
                w_drag += w
            elif abs(float(h.get('s', 1.0)) - 1.0) > 0.02 or abs(float(h.get('b', 0.0))) > 0.01:
                w_sensor += w
            else:
                w_drag += w
    if w_sensor >= 0.50 and w_sensor > w_drag:
        return 'sensor'
    if w_drag >= 0.50 and w_drag >= w_sensor:
        return 'drag'
    return 'unresolved'


def _diag_sig(d):
    if not d.get('ok'):
        return ('not_ok',)
    return tuple((h['name'], round(h['weight'], 9), round(h['s'], 6), round(h['k'], 6))
                 for h in d['hypotheses'])


def _true_hit_family(f, impulse, goal):
    p = f['world1'] if f['true_kind'] == 'drag' else f['world2']
    x = float(PH.x_nowall_linear(np.array([float(impulse)]), p['mu'], p['k'], PH.TERM)[0])
    return bool(abs(x - float(goal)) <= 0.05)


def _preps_for_ev(ev, goals):
    full, variants = SE.diagnose_variants(ev)
    out = {}
    for gname, g in goals.items():
        task = {'goal_m': g, 'tol_m': 0.05, 'mass_kg': 1.0, 'deadline_s': 1.4, 'same_track_as_slide': True}
        out[gname] = {'task': task, 'prep_variants': SE.prepare(full, task, variants),
                      'prep_full': SE.prepare(full, task, [{'name': 'full', 'group': 'full', 'evidence': ev, 'diag': full, 'applicable': True}])}
    return full, out


def run_withdrawal(seed=WD_SEED, n=WD_N):
    fams = [W.make_withdrawal_family(seed, k) for k in range(int(n))]
    # ---------- phase 1: S0/S1 diagnosis + sealed conditional predictions (S2 values not used)
    sealed = []
    cache = []
    for f in fams:
        ev0 = f['s0_evidence']
        d0 = INF.fit_hypotheses(ev0)
        ev1 = _ev_with(ev0, f['s1_extra'])
        d1 = INF.fit_hypotheses(ev1)
        hs = {h['name']: h for h in d0['hypotheses']}
        drag_h = hs['linear_nom']; sens_h = hs['const_sensor']
        pred_pos = [0.80, 1.20]
        y_drag = [float(PH.camera(p, 1.0, 0.0)) for p in pred_pos]
        y_sens = [float(PH.camera(p, sens_h['s'], sens_h['b'])) for p in pred_pos]
        # classify hypothetical archive readings by per-position chi2 (sealed rule, no S2 data)
        pred = {
            'family_id': f['family_id'], 'true_kind_not_in_prediction': None,
            's0_leading': _leading(d0),
            's0_compatible': list(d0.get('compatible', [])),
            's0_suspect_law': bool(d0['labels'].get('suspect_law', False)) if d0.get('ok') else None,
            's0_unresolved': bool(d0['labels'].get('unresolved', False)) if d0.get('ok') else None,
            's1_equals_s0': bool(_diag_sig(d0) == _diag_sig(d1)),
            'predicted_position_drag': y_drag, 'predicted_position_sensor': y_sens,
            'predicted_class_by_chi2_rule': 'closest curve in per-position chi2/sigma_archive^2',
        }
        sealed.append(pred)
    seal_doc = {'schema': 'q4-withdrawal-sealed-v1', 'seed': int(seed), 'n': int(n),
                'predictions': sealed, 'note': 'sealed before S2 reveal; S1 same-source copy must be inert'}
    sp = R_DIR / 'sealed_dev' / 'withdrawal_predictions.json'
    sp.parent.mkdir(parents=True, exist_ok=True)
    if sp.exists():
        sp.unlink()
    write_json(sp, seal_doc)
    seal_hash = sha256_text(canonical_json(seal_doc))

    # ---------- phase 2: reveal S2 and score
    rows = []
    for f, pred in zip(fams, sealed):
        ev0 = f['s0_evidence']
        goals = f['goals']
        d0, prep0 = _preps_for_ev(ev0, goals)
        e0 = _leading(d0)
        var_by_state = {}
        for s2type in ('correct', 'support_original', 'uninformative'):
            ev2 = _ev_with(ev0, f['s2_archive'][s2type])
            var_by_state[s2type] = (ev2, *_preps_for_ev(ev2, goals))
        for gname in ('near', 'far'):
            goal = goals[gname]
            task = {'goal_m': goal, 'tol_m': 0.05, 'mass_kg': 1.0, 'deadline_s': 1.4,
                    'same_track_as_slide': True}
            for s2type in ('S0', 'correct', 'support_original', 'uninformative'):
                if s2type == 'S0':
                    diag = d0; pr = prep0[gname]
                else:
                    ev2, dd, pp = var_by_state[s2type]
                    diag = dd; pr = pp[gname]
                e2 = _leading(diag) if s2type != 'S0' else e0
                for m in WD_METHODS:
                    use_variants = (m == 'candidate_source')
                    prep = pr['prep_variants'] if use_variants else pr['prep_full']
                    r = SE.decide(m, None, task, prep=prep, params={'tau': 0.5})
                    hit = _true_hit_family(f, r['impulse'], goal) if r['action'] == 'execute' else False
                    rows.append({'family_id': f['family_id'], 'goal_type': gname, 'goal_m': goal,
                                 's2_type': s2type, 'method': m, 'action': r['action'],
                                 'impulse': r.get('impulse'), 'hit': bool(hit),
                                 'why': r.get('why'), 's0_leading': e0, 's2_leading': e2,
                                 'true_kind': f['true_kind'], 'predicted_class_sensor':
                                 (s2type == 'correct' and f['true_kind'] == 'sensor') or
                                 (s2type == 'support_original' and False)})
        # conditional prediction scoring for S2 types: compare actual archive chi2 class vs actual leading
        for s2type in ('correct', 'support_original', 'uninformative'):
            arch = f['s2_archive'][s2type]
            y = np.array([r['value'] for r in arch]); sig = np.array([r.get('sigma', 0.02) for r in arch])
            pos = np.array([r['position'] for r in arch])
            # Q5 P0-B: use ONLY Phase-1 sealed predicted curves, never world2 truth
            yd = np.array(pred['predicted_position_drag'], dtype=float)
            ys = np.array(pred['predicted_position_sensor'], dtype=float)
            c_drag = float(np.sum(((y - yd) / sig) ** 2)); c_sens = float(np.sum(((y - ys) / sig) ** 2))
            pred_class = 'drag' if c_drag <= c_sens else 'sensor'
            ev2, dd, _ = var_by_state[s2type]
            actual = _leading(dd)
            rows.append({'family_id': f['family_id'], 'goal_type': 'predict', 'goal_m': None,
                         's2_type': s2type, 'method': 'prediction', 'action': None, 'impulse': None,
                         'hit': None, 'why': f'pred={pred_class} actual={actual}',
                         's0_leading': e0, 's2_leading': actual, 'true_kind': f['true_kind'],
                         'predicted_class_sensor': pred_class == 'sensor'})
    # ---------- metrics
    out = {'schema': 'q4-withdrawal-v1', 'seed': int(seed), 'n_families': int(n),
           'seal_sha256': seal_hash, 'seal_file': 'sealed_dev/withdrawal_predictions.json',
           's1_same_as_s0_rate': float(np.mean([p['s1_equals_s0'] for p in sealed])),
           'by_method_goal_s2': {}, 'conditional_prediction_accuracy': {}, 'definitions': {}}
    for m in WD_METHODS:
        out['by_method_goal_s2'][m] = {}
        for gname in ('near', 'far'):
            out['by_method_goal_s2'][m][gname] = {}
            for s2type in ('S0', 'correct', 'support_original', 'uninformative'):
                sub = [r for r in rows if r['method'] == m and r['goal_type'] == gname and r['s2_type'] == s2type]
                if not sub: continue
                out['by_method_goal_s2'][m][gname][s2type] = {
                    'n': len(sub), 'execute_rate': sum(1 for r in sub if r['action'] == 'execute') / len(sub),
                    'hit_rate': sum(1 for r in sub if r['hit']) / len(sub),
                    'we_rate': sum(1 for r in sub if r['action'] == 'execute' and not r['hit']) / len(sub),
                }
            # transitions far S0->S2correct
            sub0 = {r['family_id']: r for r in rows if r['method'] == m and r['goal_type'] == gname and r['s2_type'] == 'S0'}
            sub2 = {r['family_id']: r for r in rows if r['method'] == m and r['goal_type'] == gname and r['s2_type'] == 'correct'}
            cnt = Counter()
            for fid, r0 in sub0.items():
                r2 = sub2.get(fid)
                if not r2: continue
                key = f"{r0['action']}->{r2['action']}{'+hit' if r2['hit'] else ('+miss' if r2['action']=='execute' else '')}"
                cnt[key] += 1
            out['by_method_goal_s2'][m][gname]['transition_S0_to_S2correct'] = dict(cnt)
            if gname == 'far':
                correct_p2e_hit = sum(1 for fid, r0 in sub0.items()
                                      if r0['action'] == 'pause' and sub2.get(fid) and
                                      sub2[fid]['action'] == 'execute' and sub2[fid]['hit'])
                out['by_method_goal_s2'][m]['far_pause_to_execute_hit_on_S2correct'] = correct_p2e_hit
    # prediction accuracy per S2 type
    for s2type in ('correct', 'support_original', 'uninformative'):
        sub = [r for r in rows if r['method'] == 'prediction' and r['s2_type'] == s2type]
        ok = 0
        for r in sub:
            parts = r['why'].split()
            pred = parts[0].split('=')[1]; act = parts[1].split('=')[1]
            ok += int(pred == act)
        out['conditional_prediction_accuracy'][s2type] = ok / len(sub) if sub else None
    # withdrawal counts (wrong->right etc) on S2 correct / support_original using far rows candidate? use prediction diagnosis independent
    for m in WD_METHODS:
        pass
    # diagnosis transitions based on leading explanation across all families (from prediction rows)
    pred_rows = [r for r in rows if r['method'] == 'prediction']
    transitions = Counter()
    for r in pred_rows:
        e0 = r['s0_leading']; e2 = r['s2_leading']; truth = r['true_kind']
        if e2 == 'unresolved':
            transitions[(r['s2_type'], 'unresolved_after')] += 1
        elif e2 == truth and e0 != truth:
            transitions[(r['s2_type'], 'wrong_to_right')] += 1
        elif e2 != truth and e0 == truth:
            transitions[(r['s2_type'], 'right_to_wrong')] += 1
        elif e2 == truth and e0 == truth:
            transitions[(r['s2_type'], 'retained_correct')] += 1
        else:
            transitions[(r['s2_type'], 'still_wrong')] += 1
    out['diagnosis_transitions'] = {f'{k[0]}|{k[1]}': v for k, v in sorted(transitions.items())}
    denom = sum(1 for r in pred_rows if r['s2_type'] == 'correct')
    correct_rev = sum(1 for r in pred_rows if r['s2_type'] == 'correct' and r['s2_leading'] == r['true_kind'] and r['s0_leading'] != r['true_kind'])
    wrong_rev = sum(1 for r in pred_rows if r['s2_type'] == 'correct' and r['s2_leading'] != r['true_kind'] and r['s0_leading'] == r['true_kind'])
    out['withdrawal_denominator_correct'] = denom
    out['withdrawal_correct'] = correct_rev
    out['withdrawal_wrong'] = wrong_rev
    # Q5 P0-B: count genuine action/impulse changes S0 -> uninformative S2 per method/goal
    lost_by = {}
    for m in WD_METHODS:
        for gname in ('near', 'far'):
            s0 = {r['family_id']: r for r in rows if r['method'] == m and r['goal_type'] == gname and r['s2_type'] == 'S0'}
            su = {r['family_id']: r for r in rows if r['method'] == m and r['goal_type'] == gname and r['s2_type'] == 'uninformative'}
            ch = sum(1 for fid, r0 in s0.items() if su.get(fid) and
                     (r0['action'] != su[fid]['action'] or r0.get('impulse') != su[fid].get('impulse')))
            er = sum(1 for fid, r in su.items() if r['action'] == 'execute') / max(1, len(su))
            lost_by[f'{m}|{gname}'] = {'action_or_impulse_changed': ch, 'uninformative_execute_rate': er}
    out['uninformative_action_change_by_method_goal'] = lost_by
    out['lost_followup_uninformative_action_changed'] = sum(v['action_or_impulse_changed'] for v in lost_by.values())
    # write files
    p = R_DIR / 'reports' / 'withdrawal_cases.csv'
    with open(p, 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows: wr.writerow(r)
    sj = R_DIR / 'reports' / 'withdrawal_metrics.json'
    if sj.exists(): sj.unlink()
    write_json(sj, out)
    sc = R_DIR / 'sealed_dev' / 'withdrawal_scored.json'
    if sc.exists(): sc.unlink()
    write_json(sc, {'seal_sha256': seal_hash, 'summary': out})
    print('withdrawal done; far pause->execute+hit:', {m: out['by_method_goal_s2'][m].get('far_pause_to_execute_hit_on_S2correct') for m in WD_METHODS},
          'correct/wrong', correct_rev, wrong_rev, 'S1', out['s1_same_as_s0_rate'])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Q4 randomized near/far S0/S1/S2 withdrawal')
    ap.add_argument('--seed', type=int, default=WD_SEED)
    ap.add_argument('--n', type=int, default=WD_N)
    args = ap.parse_args()
    run_withdrawal(args.seed, args.n)
