"""HW-06 harness: dev causal check, calib & freeze, single-shot formal blind test.

Usage:
  python -B -X utf8 -m hw06.evaluate --run results/hw06_01 --split dev
  python -B -X utf8 -m hw06.evaluate --run results/hw06_01 --split calib
  python -B -X utf8 -m hw06.evaluate --run results/hw06_01 --split formal
"""
import argparse
import time
import numpy as np
from hw05 import detect as DT
from hw06 import common as CM
from hw06 import dev_study as DS
from hw06 import physics as PH
from hw06 import policy as P
from hw06 import tasks as T

GROUPS = T.GROUPS
KNOWN_GROUPS = T.KNOWN_GROUPS
METHODS = ('old_bma', 'alarm_abstain', 'fixed_probe', 'pre_expanded_bma', 'active_question_revise')


def _batch_det(seqs):
    readings = np.array([s['readings'] for s in seqs], dtype=float)
    out = DT.run_detector('bocpd_mix', {'theta': 0.3}, readings)
    return [{k: out[k][i] for k in ('p_change', 'p_out', 'alarm', 'suspicion', 'z')}
            for i in range(len(seqs))]


def _aggregate_group(ss):
    n = len(ss)
    if n == 0:
        return {}
    hc_n = int(sum(x['n_hc_all'] for x in ss))
    hc_err = int(sum(x['n_hc_err_all'] for x in ss))
    hc_w5_n = int(sum(x['n_hc_win5'] for x in ss))
    hc_w5_err = int(sum(x['n_hc_err_win5'] for x in ss))
    exec_w5 = [x['exec_fail_win5'] for x in ss if x['exec_fail_win5'] is not None]
    exec_a5 = [x['exec_hit_after5'] for x in ss if x['exec_hit_after5'] is not None]
    delays = [x['ood_delay'] for x in ss if x['ood_delay'] is not None]
    return {
        'n_sequences': n,
        'hit_all': float(np.mean([x['hit_all'] for x in ss])),
        'fail_all': float(np.mean([x['fail_all'] for x in ss])),
        'hit_win5': float(np.mean([x['hit_win5'] for x in ss])),
        'fail_win5': float(np.mean([x['fail_win5'] for x in ss])),
        'hit_after5': float(np.mean([x['hit_after5'] for x in ss])),
        'fail_after5': float(np.mean([x['fail_after5'] for x in ss])),
        'coverage_all': float(np.mean([x['coverage_all'] for x in ss])),
        'coverage_win5': float(np.mean([x['coverage_win5'] for x in ss])),
        'exec_fail_win5_mean': float(np.mean(exec_w5)) if exec_w5 else None,
        'exec_hit_after5_mean': float(np.mean(exec_a5)) if exec_a5 else None,
        'any_alarm_rate': float(np.mean([x['any_alarm'] for x in ss])),
        'ood_flag_rate': float(np.mean([x['ood_flagged'] for x in ss])),
        'ood_in_win5_rate': float(np.mean([x['ood_in_win5'] for x in ss])),
        'ood_early_fp_rate': float(np.mean([x['ood_early_fp'] for x in ss])),
        'ood_unresolved_rate': float(np.mean([x['ood_unresolved'] for x in ss])),
        'ood_delay_mean': float(np.mean(delays)) if delays else None,
        'ood_delay_median': float(np.median(delays)) if delays else None,
        'friction_attr_rate': float(np.mean([x['friction_attributed'] for x in ss])),
        'attr_early_fp_rate': float(np.mean([x['attr_early_fp'] for x in ss])),
        'wrong_friction_write_rate': float(np.mean([x['wrong_friction_write'] for x in ss])),
        'probes_used_mean': float(np.mean([x['probes_used'] for x in ss])),
        'total_cost_mean': float(np.mean([x['total_cost'] for x in ss])),
        'n_hc_all': hc_n,
        'n_hc_err_all': hc_err,
        'hc_err_rate_all': float(hc_err / hc_n) if hc_n else None,
        'n_hc_win5': hc_w5_n,
        'n_hc_err_win5': hc_w5_err,
        'hc_err_rate_win5': float(hc_w5_err / hc_w5_n) if hc_w5_n else None,
    }


def _aggregate_method(stats_list):
    by_group = {}
    for g in GROUPS:
        gs = [x for x in stats_list if x['group'] == g]
        if gs:
            by_group[g] = _aggregate_group(gs)
    known = [x for x in stats_list if x['group'] in KNOWN_GROUPS]
    return {
        'n_sequences': len(stats_list),
        'by_group': by_group,
        'known_overall_hit_all': float(np.mean([x['hit_all'] for x in known])) if known else None,
        'known_max_ood_fp': max((by_group[g]['ood_flag_rate'] for g in KNOWN_GROUPS if g in by_group), default=None),
        'probes_used_mean': float(np.mean([x['probes_used'] for x in stats_list])),
        'total_cost_mean': float(np.mean([x['total_cost'] for x in stats_list])),
    }


def _eval_method(seqs, dets, method, params, collect_rows=False):
    stats = []
    rows_by_seq = {} if collect_rows else None
    for s, d in zip(seqs, dets):
        res = P.run_policy(s, method, params, det=d)
        stats.append(res['summary'])
        if collect_rows:
            rows_by_seq[int(s['idx'])] = res['rows']
    return stats, _aggregate_method(stats), rows_by_seq


def run_calib(run_rel='results/hw06_01'):
    run = CM.existing_run(run_rel)
    if (run / 'calib.json').exists() or (run / 'frozen.json').exists():
        raise ValueError('calib.json or frozen.json already exists; refusing overwrite')
    if not (run / 'dev.json').is_file():
        raise ValueError('dev.json missing; run --split dev first')
    dev_doc = CM.read_json(run / 'dev.json')
    if not dev_doc.get('recovery_gate_passed', False):
        raise RuntimeError('Task 02 recovery gate did not pass (<5pp); halt for re-plan.')

    proto = T.load_protocol()
    t0 = time.time()
    c_seed = int(proto['seeds']['calib'])
    c_per = int(proto['counts']['calib_per_group'])
    seqs_calib = T.make_split(c_seed, c_per, proto=proto)
    seqs_dev = T.make_split(int(proto['seeds']['dev']), int(proto['counts']['dev_per_group']), proto=proto)
    seqs_pair = T.make_split(int(proto['seeds']['dev_oracle_pair']), int(proto['counts']['dev_oracle_pair']),
                             groups=('ref_friction',), proto=proto)
    dedup = T.dedup_report({'dev_pair': seqs_pair, 'dev': seqs_dev, 'calib': seqs_calib})
    if not dedup['ok']:
        raise ValueError('duplicate signatures in calib: %r' % dedup['duplicates'][:3])

    dets = _batch_det(seqs_calib)
    grid = proto['calib_grid']
    fp_max = float(proto['thresholds']['questioning']['known_group_ood_fp_max'])
    budget_main = int(proto['budgets']['main'])

    # Step A: calibrate active_question_revise (trig_z, trig_consec, c_ood, c_ver)
    # Keep grid compact and fast; check c_ver on ref_friction + camera_shift after selecting trig/c_ood.
    stage1_rows = []
    best_s1 = None
    for tz in grid['trig_z']:
        for tc in grid['trig_consec']:
            for c_ood in grid['c_ood']:
                par = {
                    'trig_z': float(tz), 'trig_consec': int(tc),
                    'c_ood': float(c_ood), 'c_ver': 3.0, 'budget': budget_main,
                }
                stats, agg, _ = _eval_method(seqs_calib, dets, 'active_question_revise', par)
                max_fp = agg['known_max_ood_fp']
                rec5 = agg['by_group']['ref_friction']['ood_in_win5_rate']
                rec_all = agg['by_group']['ref_friction']['ood_flag_rate']
                shift_attr = agg['by_group']['camera_shift']['friction_attr_rate']
                f_fail5 = agg['by_group']['ref_friction']['fail_win5']
                feasible = bool(max_fp <= fp_max)
                row = {
                    'trig_z': float(tz), 'trig_consec': int(tc), 'c_ood': float(c_ood),
                    'max_known_ood_fp': float(max_fp),
                    'known_fp_by_group': {g: agg['by_group'][g]['ood_flag_rate'] for g in KNOWN_GROUPS},
                    'ref_friction_ood_recall5': float(rec5),
                    'ref_friction_ood_recall_all': float(rec_all),
                    'ref_friction_fail_win5': float(f_fail5),
                    'camera_shift_attr_rate': float(shift_attr),
                    'known_hit_all': float(agg['known_overall_hit_all']),
                    'feasible': feasible,
                }
                stage1_rows.append(row)
                # Prefer feasible, maximize ref_friction recall@5, tie-break lower max_fp, higher known_hit, lower shift_attr
                key = (0 if feasible else 1, -rec5, -agg['known_overall_hit_all'], max_fp, shift_attr, -f_fail5)
                if best_s1 is None or key < best_s1[0]:
                    best_s1 = (key, row)
    sel_s1 = best_s1[1]

    # Step B: calibrate c_ver keeping (trig_z, trig_consec, c_ood) fixed
    ver_rows = []
    best_ver = None
    for cv in grid['c_ver']:
        par = {
            'trig_z': sel_s1['trig_z'], 'trig_consec': sel_s1['trig_consec'],
            'c_ood': sel_s1['c_ood'], 'c_ver': float(cv), 'budget': budget_main,
        }
        _, agg, _ = _eval_method(seqs_calib, dets, 'active_question_revise', par)
        f_fail5 = agg['by_group']['ref_friction']['fail_win5']
        f_attr = agg['by_group']['ref_friction']['friction_attr_rate']
        shift_attr = agg['by_group']['camera_shift']['friction_attr_rate']
        row = {
            'c_ver': float(cv),
            'ref_friction_fail_win5': float(f_fail5),
            'ref_friction_attr_rate': float(f_attr),
            'camera_shift_attr_rate': float(shift_attr),
            'camera_shift_unresolved': float(agg['by_group']['camera_shift']['ood_unresolved_rate']),
            'known_hit_all': float(agg['known_overall_hit_all']),
        }
        ver_rows.append(row)
        # Minimize ref_friction fail_win5 + penalty on camera_shift false friction attribution
        key = (shift_attr, f_fail5, -f_attr, float(cv))
        if best_ver is None or key < best_ver[0]:
            best_ver = (key, row)
    sel_cv = float(best_ver[1]['c_ver'])

    # Step C: calibrate t_fixed for fixed_probe using same c_ood & c_ver
    fp_rows = []
    best_tf = None
    for tf in grid['t_fixed']:
        par = {
            'trig_z': sel_s1['trig_z'], 'trig_consec': sel_s1['trig_consec'],
            'c_ood': sel_s1['c_ood'], 'c_ver': sel_cv, 't_fixed': int(tf), 'budget': budget_main,
        }
        _, agg, _ = _eval_method(seqs_calib, dets, 'fixed_probe', par)
        f_fail5 = agg['by_group']['ref_friction']['fail_win5']
        max_fp = agg['known_max_ood_fp']
        row = {
            't_fixed': int(tf),
            'max_known_ood_fp': float(max_fp),
            'ref_friction_ood_recall5': float(agg['by_group']['ref_friction']['ood_in_win5_rate']),
            'ref_friction_fail_win5': float(f_fail5),
            'known_hit_all': float(agg['known_overall_hit_all']),
        }
        fp_rows.append(row)
        key = (f_fail5, max_fp, int(tf))
        if best_tf is None or key < best_tf[0]:
            best_tf = (key, row)
    sel_tf = int(best_tf[1]['t_fixed'])

    selected_params = {
        'trig_z': sel_s1['trig_z'],
        'trig_consec': sel_s1['trig_consec'],
        'c_ood': sel_s1['c_ood'],
        'c_ver': sel_cv,
        't_fixed': sel_tf,
        'budget': budget_main,
        'allow_second_cal': False,
        'mu_hat_clip': list(proto['ranges']['mu_hat_clip']),
        'high_conf_threshold': float(proto['high_conf_def']['threshold']),
    }

    # Evaluate all 5 methods on calib for full transparency
    calib_methods = {}
    for m in METHODS:
        _, agg, _ = _eval_method(seqs_calib, dets, m, selected_params)
        calib_methods[m] = agg

    calib_out = {
        'protocol_version': proto['protocol_version'],
        'calib_seed': c_seed,
        'calib_per_group': c_per,
        'dedup': dedup,
        'stage1_grid_count': len(stage1_rows),
        'stage1_top5': sorted(stage1_rows, key=lambda r: (0 if r['feasible'] else 1,
                                                          -r['ref_friction_ood_recall5'],
                                                          r['max_known_ood_fp']))[:5],
        'stage1_selected': sel_s1,
        'c_ver_grid': ver_rows,
        'selected_c_ver': sel_cv,
        't_fixed_grid': fp_rows,
        'selected_t_fixed': sel_tf,
        'selected_params': selected_params,
        'methods_summary': calib_methods,
        'elapsed_sec': time.time() - t0,
    }
    CM.dump_json(run / 'calib.json', calib_out)

    frozen = {
        'protocol_version': proto['protocol_version'],
        'protocol_sha256': CM.sha(CM.check_path(T.PROTOCOL_REL)),
        'hw06_code_sha256': CM.dir_digests(CM.HW06_DIR, ('.py', '.json')),
        'protected_sha256': CM.protected_digests(),
        'seeds': proto['seeds'],
        'counts': proto['counts'],
        'methods': list(METHODS),
        'budgets': proto['budgets'],
        'selected_params': selected_params,
        'high_conf_def': proto['high_conf_def'],
        'thresholds': proto['thresholds'],
        'calib_json_sha256': CM.sha(run / 'calib.json'),
        'dev_json_sha256': CM.sha(run / 'dev.json'),
        'selection_basis': (
            'Stage 1: grid search (trig_z, trig_consec, c_ood) subject to max known-group OOD FP <= 5% '
            'on calib, maximizing ref_friction OOD recall in first 5 steps. '
            'Stage 2: choose c_ver minimizing camera_shift false friction attribution then ref_friction fail_win5. '
            'Stage 3: choose t_fixed for fixed_probe minimizing ref_friction fail_win5 under same c_ood and c_ver.'
        ),
    }
    CM.dump_json(run / 'frozen.json', frozen)
    return calib_out, frozen


def check_frozen(run, proto):
    if not (run / 'frozen.json').is_file():
        raise ValueError('frozen.json missing; run --split calib first')
    frozen = CM.read_json(run / 'frozen.json')
    if CM.sha(CM.check_path(T.PROTOCOL_REL)) != frozen['protocol_sha256']:
        raise ValueError('protocol.json changed after freeze')
    cur_code = CM.dir_digests(CM.HW06_DIR, ('.py', '.json'))
    if cur_code != frozen['hw06_code_sha256']:
        raise ValueError('hw06 code changed after freeze')
    cur_prot = CM.protected_digests()
    if cur_prot != frozen['protected_sha256']:
        raise ValueError('protected read-only file changed after freeze')
    return frozen


def _select_replay_cases(seqs, rows_by_seq, stats):
    """Select 4 honest replay cases: 1 success, 1 failure, 1 camera_shift counterexample, 1 low-signal mu~0.30."""
    by_idx = {int(s['idx']): s for s in seqs}

    def _pack(s_stat, kind, reason):
        idx = int(s_stat['seq'])
        seq = by_idx[idx]
        rows = rows_by_seq[idx]
        # Store compact steps around warmup/tau/end to keep replay.json clean and small
        return {
            'kind': kind,
            'reason': reason,
            'seq': idx,
            'group': seq['group'],
            'tau': int(seq['tau']),
            'delta': float(seq['delta']),
            'mu_new': float(seq['mu_new']),
            'shift_bias': float(seq['shift_bias']),
            'summary': s_stat,
            'events': seq['events'],
            'mu_ref_vec': [float(v) for v in seq['mu_ref_vec']],
            'e_vec': [float(v) for v in seq['e_vec']],
            'a_vec': [float(v) for v in seq['a_vec']],
            's_vec': [float(v) for v in seq['s_vec']],
            'rows': rows,
        }

    rf = sorted([x for x in stats if x['group'] == 'ref_friction'], key=lambda x: x['seq'])
    cs = sorted([x for x in stats if x['group'] == 'camera_shift'], key=lambda x: x['seq'])

    # 1. Success: friction attributed, ood_in_win5, low fail_after5
    succ_cands = [x for x in rf if x['ood_in_win5'] and x['friction_attributed'] and x['fail_after5'] <= 0.15]
    succ = succ_cands[0] if succ_cands else rf[0]

    # 2. Failure: ref_friction NOT flagged in win5 (or unresolved / missed)
    fail_cands = [x for x in rf if (not x['ood_in_win5']) or (not x['friction_attributed'])]
    fail = fail_cands[0] if fail_cands else sorted(rf, key=lambda x: -x['fail_win5'])[0]

    # 3. Camera shift counterexample: prefer negative bias caught by independent verification!
    cs_neg = [x for x in cs if by_idx[x['seq']]['shift_bias'] < 0 and x['ood_unresolved']]
    cs_pick = cs_neg[0] if cs_neg else cs[0]

    # 4. Low-signal mu closest to 0.30
    low_pick = min(rf, key=lambda x: abs(by_idx[x['seq']]['mu_new'] - 0.30))

    return {
        'success': _pack(succ, 'success', 'ref_friction detected via free_anchor and verified on independent reading'),
        'failure': _pack(fail, 'failure', 'ref_friction missed/unattributed/unresolved (honest failure case)'),
        'camera_shift_counterexample': _pack(cs_pick, 'camera_shift_counterexample',
                                             'pure camera shift rejected by anchor sign or independent verification'),
        'low_signal_mu030': _pack(low_pick, 'low_signal_mu030',
                                  'ref_friction near mu=0.30 (~2.04 sigma nominal anchor deviation)'),
    }


def run_formal(run_rel='results/hw06_01'):
    run = CM.existing_run(run_rel)
    for fn in ('metrics.json', 'actions.jsonl', 'replay.json'):
        if (run / fn).exists():
            raise ValueError('refusing to overwrite formal output: ' + fn)
    proto = T.load_protocol()
    frozen = check_frozen(run, proto)
    t0 = time.time()

    f_seed = int(frozen['seeds']['formal'])
    f_per = int(frozen['counts']['formal_per_group'])
    seqs_formal = T.make_split(f_seed, f_per, proto=proto)
    seqs_dev = T.make_split(int(frozen['seeds']['dev']), int(frozen['counts']['dev_per_group']), proto=proto)
    seqs_pair = T.make_split(int(frozen['seeds']['dev_oracle_pair']), int(frozen['counts']['dev_oracle_pair']),
                             groups=('ref_friction',), proto=proto)
    seqs_calib = T.make_split(int(frozen['seeds']['calib']), int(frozen['counts']['calib_per_group']), proto=proto)
    dedup = T.dedup_report({'dev_pair': seqs_pair, 'dev': seqs_dev, 'calib': seqs_calib, 'formal': seqs_formal})
    if not dedup['ok']:
        raise ValueError('duplicate signatures in formal: %r' % dedup['duplicates'][:3])

    dets = _batch_det(seqs_formal)
    par_main = dict(frozen['selected_params'])
    par_main['budget'] = int(frozen['budgets']['main'])
    par_main['allow_second_cal'] = False

    method_aggs = {}
    method_stats = {}
    cand_rows = None
    all_action_rows = []
    for m in METHODS:
        keep_rows = (m in ('active_question_revise', 'old_bma', 'pre_expanded_bma', 'fixed_probe', 'alarm_abstain'))
        stats, agg, rmap = _eval_method(seqs_formal, dets, m, par_main, collect_rows=keep_rows)
        method_aggs[m] = agg
        method_stats[m] = stats
        if m == 'active_question_revise':
            cand_rows = rmap
        # Save compact step logs for all 5 methods so verify.py can recompute 100% independently!
        for s_idx in sorted(rmap.keys()):
            for r in rmap[s_idx]:
                if not r['scored']:
                    continue
                all_action_rows.append({
                    'method': m,
                    'seq': r['seq'],
                    'group': r['group'],
                    'step': r['step'],
                    'tau': r['tau'],
                    'y': r['y'],
                    'alarm': r['alarm'],
                    'probe': r['probe'],
                    'probe_reading': r['probe_reading'],
                    'probe_resid': r['probe_resid'],
                    'pred_interval': r['pred_interval'],
                    'budget_remaining': r['budget_remaining'],
                    'ood_event_now': r['ood_event_now'],
                    'ood_flagged': r['ood_flagged'],
                    'ood_unresolved': r['ood_unresolved'],
                    'verified_now': r['verified_now'],
                    'verify_passed': r['verify_passed'],
                    'friction_attributed': r['friction_attributed'],
                    'mu_hat_active': r['mu_hat_active'],
                    'abstained': r['abstained'],
                    'action': r['action'],
                    'act_score': r['act_score'],
                    'hit': r['hit'],
                    'high_conf': r['high_conf'],
                    'high_conf_error': r['high_conf_error'],
                })

    # Paired comparisons on ref_friction first-5-step failure rate (5000 whole-seq bootstrap)
    b_seed = int(frozen['seeds']['bootstrap'])
    n_boot = int(frozen['thresholds']['recovery']['bootstrap_resamples'])

    def _rf_fail5(meth):
        return [x['fail_win5'] for x in method_stats[meth] if x['group'] == 'ref_friction']

    def _known_hit(meth):
        return [x['hit_all'] for x in method_stats[meth] if x['group'] in KNOWN_GROUPS]

    cmp_vs_old = P.paired_bootstrap(_rf_fail5('old_bma'), _rf_fail5('active_question_revise'), n_boot, b_seed)
    cmp_vs_fixed = P.paired_bootstrap(_rf_fail5('fixed_probe'), _rf_fail5('active_question_revise'), n_boot, b_seed + 1)
    cmp_vs_exp = P.paired_bootstrap(_rf_fail5('pre_expanded_bma'), _rf_fail5('active_question_revise'), n_boot, b_seed + 2)
    cmp_alarm_vs_old = P.paired_bootstrap(_rf_fail5('old_bma'), _rf_fail5('alarm_abstain'), n_boot, b_seed + 3)
    cmp_known_drop = P.paired_bootstrap(_known_hit('old_bma'), _known_hit('active_question_revise'), n_boot, b_seed + 4)

    # Stratified evaluation against frozen thresholds
    thr_q = frozen['thresholds']['questioning']
    thr_r = frozen['thresholds']['recovery']
    cand_agg = method_aggs['active_question_revise']
    known_fps = {g: cand_agg['by_group'][g]['ood_flag_rate'] for g in KNOWN_GROUPS}
    q_fp_ok = all(v <= float(thr_q['known_group_ood_fp_max']) for v in known_fps.values())
    q_rec5 = cand_agg['by_group']['ref_friction']['ood_in_win5_rate']
    q_rec_ok = bool(q_rec5 >= float(thr_q['ref_friction_ood_recall5_min']))
    questioning_passed = bool(q_fp_ok and q_rec_ok)

    known_drop = float(method_aggs['old_bma']['known_overall_hit_all'] - cand_agg['known_overall_hit_all'])
    recovery_passed = bool(
        cmp_vs_old['diff'] >= float(thr_r['min_delta_failure_reduction']) and
        cmp_vs_old['ci95'][0] > float(thr_r['bootstrap_ci_lower_gt']) and
        known_drop <= float(thr_r['known_group_hit_drop_max'])
    )
    beats_fixed = bool(cmp_vs_fixed['ci95'][0] > 0.0)
    beats_pre_expanded = bool(cmp_vs_exp['ci95'][0] > 0.0)

    # Secondary sensitivity: budget=2 (STRICTLY separate, never mixed into primary table)
    par_b2 = dict(par_main)
    par_b2['budget'] = int(frozen['budgets']['secondary_sensitivity'])
    par_b2['allow_second_cal'] = True
    b2_aggs = {}
    for m in ('old_bma', 'pre_expanded_bma', 'active_question_revise'):
        _, agg2, _ = _eval_method(seqs_formal, dets, m, par_b2, collect_rows=False)
        b2_aggs[m] = agg2

    # Save replay.json (4 cases from active_question_revise)
    replay_cases = _select_replay_cases(seqs_formal, cand_rows, method_stats['active_question_revise'])
    CM.dump_json(run / 'replay.json', {
        'protocol_version': proto['protocol_version'],
        'formal_seed': f_seed,
        'method': 'active_question_revise',
        'selected_params': par_main,
        'cases': replay_cases,
    })
    CM.dump_jsonl(run / 'actions.jsonl', all_action_rows)

    metrics_out = {
        'protocol_version': proto['protocol_version'],
        'protocol_sha256': frozen['protocol_sha256'],
        'frozen_sha256': CM.sha(run / 'frozen.json'),
        'formal_seed': f_seed,
        'formal_per_group': f_per,
        'formal_total': len(seqs_formal),
        'budget_main': par_main['budget'],
        'selected_params': par_main,
        'high_conf_def': frozen['high_conf_def'],
        'dedup': dedup,
        'methods': method_aggs,
        'paired_comparisons_ref_friction_win5': {
            'old_bma_minus_active': cmp_vs_old,
            'fixed_probe_minus_active': cmp_vs_fixed,
            'pre_expanded_bma_minus_active': cmp_vs_exp,
            'old_bma_minus_alarm_abstain': cmp_alarm_vs_old,
        },
        'known_overall_hit_drop_old_minus_active': cmp_known_drop,
        'verdicts': {
            'questioning': {
                'known_fp_by_group': known_fps,
                'known_fp_all_le_5pct': q_fp_ok,
                'ref_friction_ood_recall5': q_rec5,
                'ref_friction_ood_recall5_ge_70pct': q_rec_ok,
                'passed': questioning_passed,
            },
            'recovery': {
                'diff_vs_old_bma': cmp_vs_old['diff'],
                'ci95': cmp_vs_old['ci95'],
                'known_hit_drop': known_drop,
                'passed': recovery_passed,
            },
            'innovation_order': {
                '1_questioning_gate': questioning_passed,
                '2_recovery_vs_old_bma': recovery_passed,
                '3a_beats_fixed_probe_ci_gt_0': beats_fixed,
                '3b_beats_pre_expanded_bma_ci_gt_0': beats_pre_expanded,
            },
        },
        'secondary_sensitivity_budget2_do_not_mix': {
            'budget': par_b2['budget'],
            'allow_second_cal': True,
            'methods': b2_aggs,
        },
        'replay_cases_meta': {k: {'seq': v['seq'], 'group': v['group'], 'tau': v['tau'],
                                  'mu_new': v['mu_new'], 'shift_bias': v['shift_bias']}
                              for k, v in replay_cases.items()},
        'elapsed_sec': time.time() - t0,
    }
    CM.dump_json(run / 'metrics.json', metrics_out)
    return metrics_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', required=True, choices=['dev', 'calib', 'formal'])
    args = ap.parse_args()
    if args.split == 'dev':
        out = DS.run_dev_study(args.run, write=True)
        print('DEV DONE:', args.run)
        print('  isolation passed:', out['isolation_tests']['passed'])
        print('  anchor max old diff:', out['anchor_math_check']['max_old_diff'])
        print('  closed_bma fail_win5=%.4f  oracle fail_win5=%.4f  diff=%.4f CI=%s' % (
            out['paired_diff_win5']['ctrl_mean'], out['paired_diff_win5']['cand_mean'],
            out['paired_diff_win5']['diff'], out['paired_diff_win5']['ci95']))
        print('  recovery_gate_passed (>=0.05):', out['recovery_gate_passed'])
    elif args.split == 'calib':
        cal, frz = run_calib(args.run)
        print('CALIB DONE:', args.run)
        print('  selected_params:', cal['selected_params'])
        print('  stage1 selected:', cal['stage1_selected'])
        print('  c_ver_grid:', cal['c_ver_grid'])
    elif args.split == 'formal':
        m = run_formal(args.run)
        print('FORMAL DONE:', args.run, 'elapsed=%.1fs' % m['elapsed_sec'])
        print('  verdicts:', m['verdicts'])
        print('  vs old_bma:', m['paired_comparisons_ref_friction_win5']['old_bma_minus_active'])
        print('  vs fixed_probe:', m['paired_comparisons_ref_friction_win5']['fixed_probe_minus_active'])
        print('  vs pre_expanded_bma:', m['paired_comparisons_ref_friction_win5']['pre_expanded_bma_minus_active'])


if __name__ == '__main__':
    main()
