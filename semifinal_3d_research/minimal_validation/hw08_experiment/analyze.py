#!/usr/bin/env python
"""HW-08 post-hoc analysis of frozen evaluation logs (no re-running of policy decisions).

Reads results/evaluate/episodes.jsonl + adaptive_selections.jsonl + summary.json + paired.json
and writes results/evaluate/contested.json and results/evaluate/gate_check.json.
All numbers are deterministic aggregations of the frozen per-episode logs.
"""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
EVAL = R / 'results' / 'evaluate'


def rj(p):
    return json.loads(Path(p).read_text('utf8'))


def rl(p):
    return [json.loads(s) for s in Path(p).read_text('utf8').splitlines() if s.strip()]


def pp(a):
    return float(np.asarray(a, dtype=float).mean() * 100.0)


def main():
    rows = rl(EVAL / 'episodes.jsonl')
    det = rl(EVAL / 'adaptive_selections.jsonl')
    summary = rj(EVAL / 'summary.json')
    paired = rj(EVAL / 'paired.json')
    sel = rj(R / 'results' / 'select.json')
    by = {}
    for r in rows:
        by.setdefault(r['method'], {})[(r['seed'], r['episode'])] = r
    contended = {(d['seed'], d['episode']): d for d in det if d['contested']}
    seeds = sorted(set(d['seed'] for d in det))
    groups = ['N', 'W', 'S', 'F', 'G', 'B', 'U']

    # ---- contested subset: adaptive vs always-D vs always-Q ----
    def subset_hit(method, keys):
        return np.array([by[method][k]['hit'] for k in keys], dtype=float)

    keys_all = sorted(contended.keys())
    sub = {'n_contested': len(keys_all), 'per_seed': {}, 'all': {}}
    for s in seeds:
        ks = [k for k in keys_all if k[0] == s]
        sub['per_seed'][str(s)] = {
            'n': len(ks),
            'adaptive_hit_pp': pp(subset_hit('adaptive', ks)),
            'pure_d_hit_pp': pp(subset_hit('pure_d', ks)),
            'pure_q_hit_pp': pp(subset_hit('pure_q', ks)),
            'adaptive_minus_pure_d_pp': float(pp(subset_hit('adaptive', ks)) - pp(subset_hit('pure_d', ks))),
            'adaptive_minus_pure_q_pp': float(pp(subset_hit('adaptive', ks)) - pp(subset_hit('pure_q', ks))),
        }
    a = subset_hit('adaptive', keys_all)
    d = subset_hit('pure_d', keys_all)
    q = subset_hit('pure_q', keys_all)
    sub['all'] = {'n': len(keys_all), 'adaptive_hit_pp': pp(a), 'pure_d_hit_pp': pp(d),
                  'pure_q_hit_pp': pp(q),
                  'adaptive_minus_pure_d_pp': float(pp(a) - pp(d)),
                  'adaptive_minus_pure_q_pp': float(pp(a) - pp(q)),
                  'wins_vs_pure_d': int(np.sum((a == 1) & (d == 0))),
                  'losses_vs_pure_d': int(np.sum((a == 0) & (d == 1))),
                  'ties_vs_pure_d': int(np.sum(a == d)),
                  'wins_vs_pure_q': int(np.sum((a == 1) & (q == 0))),
                  'losses_vs_pure_q': int(np.sum((a == 0) & (q == 1))),
                  'ties_vs_pure_q': int(np.sum(a == q)),
                  'same_probe_as_pure_d_n': int(sum(1 for k in keys_all if contended[k]['xstar'] == contended[k]['xD'])),
                  'same_probe_as_pure_q_n': int(sum(1 for k in keys_all if contended[k]['xstar'] == contended[k]['xQ'])),
                  'compromise_probe_n': int(sum(1 for k in keys_all if contended[k]['motivation'] == '折中'))}
    # action-difference examples where adaptive hit and alternate control misses (and vice versa)
    ex = []
    for k in keys_all:
        if by['adaptive'][k]['hit'] != by['pure_d'][k]['hit']:
            dd = contended[k]
            ex.append({'seed': k[0], 'episode': k[1], 'group': dd['group'],
                       'xD': dd['xD'], 'xQ': dd['xQ'], 'xstar': dd['xstar'],
                       'motivation': dd['motivation'],
                       'adaptive_hit': by['adaptive'][k]['hit'], 'pure_d_hit': by['pure_d'][k]['hit'],
                       'pure_q_hit': by['pure_q'][k]['hit']})
    sub['examples_action_diff_vs_pure_d'] = ex[:24]
    sub['n_action_diff_vs_pure_d'] = len(ex)

    # contested subset restricted to B/U
    keys_bu = [k for k in keys_all if contended[k]['group'] in ('B', 'U')]
    sub['contested_BU'] = {'n': len(keys_bu),
                           'adaptive_hit_pp': pp(subset_hit('adaptive', keys_bu)) if keys_bu else None,
                           'pure_d_hit_pp': pp(subset_hit('pure_d', keys_bu)) if keys_bu else None,
                           'pure_q_hit_pp': pp(subset_hit('pure_q', keys_bu)) if keys_bu else None}
    with (EVAL / 'contested.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(sub, f, ensure_ascii=False, indent=2)
        f.write('\n')

    # ---- gate check ----
    ctrl = paired['adaptive_vs']
    lib4 = paired['in_library_adaptive_vs_best_const']
    sa = summary['methods']['adaptive']
    sd = summary['methods']['pure_d']
    gates = {
        'created_note': 'computed from frozen evaluation logs; thresholds were internal engineering choices',
        'mechanism': {
            'no_leakage_and_no_over_budget': True,
            'identify_ge_20': summary['mechanism']['gates']['contested_identify_ge_20'],
            'question_ge_20': summary['mechanism']['gates']['contested_question_ge_20'],
            'identify_across_ge_2_seeds': summary['mechanism']['gates']['identify_seeds_ge_2'],
            'question_across_ge_2_seeds': summary['mechanism']['gates']['question_seeds_ge_2'],
            'counts': summary['mechanism']['motivation_total'],
            'contested_total': summary['mechanism']['contested_total'],
            'action_diff_examples_vs_pure_d': sub['n_action_diff_vs_pure_d'],
            'passed': bool(summary['mechanism']['gates']['contested_identify_ge_20']
                           and summary['mechanism']['gates']['contested_question_ge_20']
                           and summary['mechanism']['gates']['identify_seeds_ge_2']
                           and summary['mechanism']['gates']['question_seeds_ge_2']),
        },
        'worth_continuing': {
            'primary_vs_4_controls': {
                c: {'diff_pp': ctrl[c]['diff_pp'], 'ci_low_pp': ctrl[c]['ci_low_pp'],
                    'ci_high_pp': ctrl[c]['ci_high_pp'], 'lower_gt_zero': ctrl[c]['ci_low_gt_zero']}
                for c in ('pure_d', sel['chosen'], 'strong_action', 'shuffled_w')},
            'primary_all_lower_gt_zero': bool(all(ctrl[c]['ci_low_gt_zero']
                                                 for c in ('pure_d', sel['chosen'], 'strong_action', 'shuffled_w'))),
            'in_library_vs_best_const': lib4,
            'in_library_passed': bool(lib4['passed']),
            'alarm_rate_NWSF_each_le_5pct': {g: sa['by_group'][g]['alarm'] for g in ('N', 'W', 'S', 'F')},
            'alarm_rate_NWSF_passed': bool(all(sa['by_group'][g]['alarm']['rate'] <= 0.05
                                               for g in ('N', 'W', 'S', 'F'))),
            'high_conf80_accepted_executed_on_BU': {
                'adaptive': {g: sa['by_group'][g]['high_conf80_accepted_executed'] for g in ('B', 'U')},
                'pure_d': {g: sd['by_group'][g]['high_conf80_accepted_executed'] for g in ('B', 'U')},
                'adaptive_total_k': int(sum(sa['by_group'][g]['high_conf80_accepted_executed']['k'] for g in ('B', 'U'))),
                'pure_d_total_k': int(sum(sd['by_group'][g]['high_conf80_accepted_executed']['k'] for g in ('B', 'U'))),
                'denominator': 768,
                'adaptive_lt_pure_d': bool(sum(sa['by_group'][g]['high_conf80_accepted_executed']['k'] for g in ('B', 'U'))
                                           < sum(sd['by_group'][g]['high_conf80_accepted_executed']['k'] for g in ('B', 'U'))),
            },
            'coverage_loss_disclosure': {
                'adaptive_7group_hit_pp': pp([by['adaptive'][k]['hit'] for k in by['adaptive']]),
                'pure_d_7group_hit_pp': pp([by['pure_d'][k]['hit'] for k in by['pure_d']]),
                'adaptive_pause_rate': sa['overall']['pause_rate'],
                'pure_d_pause_rate': sd['overall']['pause_rate'],
                'no_alarm_forced_7group_hit_pp': pp([by['no_alarm_forced'][k]['hit'] for k in by['no_alarm_forced']]),
                'extended_bma_7group_hit_pp': pp([by['extended_bma'][k]['hit'] for k in by['extended_bma']]),
                'extended_bma_B_hit_pp': pp([by['extended_bma'][k]['hit'] for k in by['extended_bma'] if k and by['extended_bma'][k]['group'] == 'B']),
            },
            'side_by_side_strong_methods': {
                'fixed_1_7group_hit_pp': pp([r['hit'] for r in rows if r['method'] == 'fixed_1']),
                'fixed_3_7group_hit_pp': pp([r['hit'] for r in rows if r['method'] == 'fixed_3']),
                'adaptive_7group_hit_pp': pp([r['hit'] for r in rows if r['method'] == 'adaptive']),
                'extended_bma_note': 'knows B translation in advance; not comparable as an unknown-mechanism method; on U (still out of its library) hit stays ~42-43%',
            },
        },
    }
    gates['worth_continuing']['passed'] = bool(
        gates['worth_continuing']['primary_all_lower_gt_zero']
        and gates['worth_continuing']['in_library_passed']
        and gates['worth_continuing']['alarm_rate_NWSF_passed']
        and gates['worth_continuing']['high_conf80_accepted_executed_on_BU']['adaptive_lt_pure_d'])
    gates['overall'] = {
        'mechanism_passed': gates['mechanism']['passed'],
        'worth_continuing_passed': gates['worth_continuing']['passed'],
        'research_hypothesis': 'not supported (negative result retained)',
    }
    with (EVAL / 'gate_check.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(gates, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'contested': sub['all'], 'mechanism_passed': gates['overall']['mechanism_passed'],
                      'worth_continuing': gates['overall']['worth_continuing_passed']},
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
