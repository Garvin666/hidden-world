"""HW-06 independent verifier: recomputes metrics from actions.jsonl and checks integrity.

Verifies:
  1. Protected read-only files/dirs unchanged relative to frozen.json and env.json.
  2. protocol.json and hw06/ code unchanged relative to frozen.json.
  3. Recomputes all primary/secondary/group metrics from actions.jsonl independently.
  4. Checks budget compliance, abstain==miss invariant, and replay.json consistency.
  5. Recomputes 5000-resample whole-sequence paired bootstrap CIs.
  6. Runs hw06.selftest suite.
  7. Writes verify.json and SHA256SUMS.txt (exclusive 'x').
"""
import argparse
import unittest
from collections import defaultdict
import numpy as np
from hw06 import common as CM
from hw06 import policy as P
from hw06 import selftest as ST
from hw06 import tasks as T


def verify_run(run_rel='results/hw06_01'):
    run = CM.existing_run(run_rel)
    for fn in ('env.json', 'dev.json', 'calib.json', 'frozen.json', 'metrics.json', 'actions.jsonl', 'replay.json'):
        if not (run / fn).is_file():
            raise ValueError('missing required run artifact: ' + fn)
    if (run / 'verify.json').exists() or (run / 'SHA256SUMS.txt').exists():
        raise ValueError('verify.json or SHA256SUMS.txt already exists; refusing overwrite')

    env = CM.read_json(run / 'env.json')
    frozen = CM.read_json(run / 'frozen.json')
    metrics = CM.read_json(run / 'metrics.json')
    replay = CM.read_json(run / 'replay.json')
    proto = T.load_protocol()

    checks = {}
    # 1. Integrity checks
    cur_proto = CM.sha(CM.check_path(T.PROTOCOL_REL))
    cur_code = CM.dir_digests(CM.HW06_DIR, ('.py', '.json'))
    cur_prot = CM.protected_digests()
    checks['protocol_sha_matches_frozen'] = (cur_proto == frozen['protocol_sha256'])
    checks['hw06_code_matches_frozen'] = (cur_code == frozen['hw06_code_sha256'])
    checks['protected_matches_frozen'] = (cur_prot == frozen['protected_sha256'])
    checks['protected_matches_env'] = (cur_prot == env['protected_sha256'])
    checks['metrics_frozen_sha_matches'] = (CM.sha(run / 'frozen.json') == metrics['frozen_sha256'])
    checks['calib_sha_matches_frozen'] = (CM.sha(run / 'calib.json') == frozen['calib_json_sha256'])
    checks['dev_sha_matches_frozen'] = (CM.sha(run / 'dev.json') == frozen['dev_json_sha256'])

    # 2. Independent recomputation from actions.jsonl
    rows = CM.read_jsonl(run / 'actions.jsonl')
    by_ms = defaultdict(list)
    budget_violations = 0
    abstain_violations = 0
    budget_main = int(frozen['budgets']['main'])
    for r in rows:
        by_ms[(r['method'], r['group'], int(r['seq']))].append(r)
        if r['budget_remaining'] < 0 or r['budget_remaining'] > budget_main:
            budget_violations += 1
        if r['abstained'] and (r['hit'] or r['action'] is not None):
            abstain_violations += 1

    max_metric_diff = 0.0
    max_probe_diff = 0.0
    seq_probe_violations = 0
    rf_fail5_by_method = defaultdict(list)
    known_hit_by_method = defaultdict(list)
    hc_violations = 0

    for m in frozen['methods']:
        for g in T.GROUPS:
            keys = sorted([k for k in by_ms.keys() if k[0] == m and k[1] == g], key=lambda x: x[2])
            seq_hit_all, seq_fail_w5, seq_hit_a5, seq_cov_all, seq_cov_w5 = [], [], [], [], []
            seq_ood, seq_ood_w5, seq_attr, seq_unres, seq_probes = [], [], [], [], []
            hc_n, hc_err = 0, 0
            for k in keys:
                rr = sorted(by_ms[k], key=lambda x: x['step'])
                tau = int(rr[0]['tau'])
                win5 = [x for x in rr if tau <= x['step'] < min(tau + 5, T.STEPS)]
                after5 = [x for x in rr if min(tau + 5, T.STEPS) <= x['step'] < T.STEPS]
                p_cnt = sum(1 for x in rr if x['probe'] != 'skip')
                if p_cnt > budget_main:
                    seq_probe_violations += 1
                seq_probes.append(p_cnt)
                ha = float(np.mean([x['hit'] for x in rr]))
                fw5 = 1.0 - float(np.mean([x['hit'] for x in win5]))
                ha5 = float(np.mean([x['hit'] for x in after5]))
                seq_hit_all.append(ha)
                seq_fail_w5.append(fw5)
                seq_hit_a5.append(ha5)
                seq_cov_all.append(float(np.mean([not x['abstained'] for x in rr])))
                seq_cov_w5.append(float(np.mean([not x['abstained'] for x in win5])))
                seq_ood.append(any(x['ood_flagged'] for x in rr))
                seq_ood_w5.append(any(x['ood_event_now'] or x['ood_flagged'] for x in win5))
                seq_attr.append(any(x['friction_attributed'] for x in rr))
                seq_unres.append(any(x['ood_unresolved'] for x in rr))
                for x in rr:
                    if x['high_conf'] and x['abstained']:
                        hc_violations += 1
                    if x['high_conf']:
                        hc_n += 1
                        if x['high_conf_error']:
                            hc_err += 1
                if g == 'ref_friction':
                    rf_fail5_by_method[m].append(fw5)
                if g in T.KNOWN_GROUPS:
                    known_hit_by_method[m].append(ha)

            mg = metrics['methods'][m]['by_group'][g]
            pairs = [
                (np.mean(seq_hit_all), mg['hit_all']),
                (np.mean(seq_fail_w5), mg['fail_win5']),
                (np.mean(seq_hit_a5), mg['hit_after5']),
                (np.mean(seq_cov_all), mg['coverage_all']),
                (np.mean(seq_cov_w5), mg['coverage_win5']),
                (np.mean(seq_ood), mg['ood_flag_rate']),
                (np.mean(seq_ood_w5), mg['ood_in_win5_rate']),
                (np.mean(seq_attr), mg['friction_attr_rate']),
                (np.mean(seq_unres), mg['ood_unresolved_rate']),
                (hc_n, mg['n_hc_all']),
                (hc_err, mg['n_hc_err_all']),
            ]
            for a, b in pairs:
                max_metric_diff = max(max_metric_diff, abs(float(a) - float(b)))
            max_probe_diff = max(max_probe_diff, abs(float(np.mean(seq_probes)) - float(mg['probes_used_mean'])))

    checks['actions_row_count_exact'] = (len(rows) == len(frozen['methods']) * int(metrics['formal_total']) * (T.STEPS - T.WARMUP))
    checks['budget_violations_zero'] = (budget_violations == 0 and seq_probe_violations == 0)
    checks['abstain_violations_zero'] = (abstain_violations == 0)
    checks['high_conf_violations_zero'] = (hc_violations == 0)
    checks['recomputed_metrics_match'] = (max_metric_diff <= 1e-12 and max_probe_diff <= 1e-12)

    # 3. Recompute bootstrap comparisons
    b_seed = int(frozen['seeds']['bootstrap'])
    n_boot = int(frozen['thresholds']['recovery']['bootstrap_resamples'])
    b_checks = {
        'old_bma_minus_active': P.paired_bootstrap(rf_fail5_by_method['old_bma'], rf_fail5_by_method['active_question_revise'], n_boot, b_seed),
        'fixed_probe_minus_active': P.paired_bootstrap(rf_fail5_by_method['fixed_probe'], rf_fail5_by_method['active_question_revise'], n_boot, b_seed + 1),
        'pre_expanded_bma_minus_active': P.paired_bootstrap(rf_fail5_by_method['pre_expanded_bma'], rf_fail5_by_method['active_question_revise'], n_boot, b_seed + 2),
        'old_bma_minus_alarm_abstain': P.paired_bootstrap(rf_fail5_by_method['old_bma'], rf_fail5_by_method['alarm_abstain'], n_boot, b_seed + 3),
    }
    max_boot_diff = 0.0
    for k, v in b_checks.items():
        ref = metrics['paired_comparisons_ref_friction_win5'][k]
        max_boot_diff = max(max_boot_diff, abs(v['diff'] - ref['diff']),
                            abs(v['ci95'][0] - ref['ci95'][0]), abs(v['ci95'][1] - ref['ci95'][1]))
    checks['bootstrap_recompute_exact'] = (max_boot_diff <= 1e-12)

    # 4. Replay consistency against actions.jsonl
    replay_mismatch = 0
    for cname, cdata in replay['cases'].items():
        key = ('active_question_revise', cdata['group'], int(cdata['seq']))
        act_map = {int(r['step']): r for r in by_ms[key]}
        for rr in cdata['rows']:
            if not rr['scored']:
                continue
            ref = act_map.get(int(rr['step']))
            if ref is None or ref['action'] != rr['action'] or ref['probe'] != rr['probe'] or ref['hit'] != rr['hit']:
                replay_mismatch += 1
    checks['replay_matches_actions'] = (replay_mismatch == 0)

    # 5. Run selftest suite
    suite = unittest.defaultTestLoader.loadTestsFromModule(ST)
    runner = unittest.TextTestRunner(verbosity=0)
    tres = runner.run(suite)
    checks['selftest_passed'] = tres.wasSuccessful()

    all_pass = bool(all(checks.values()))
    verify_out = {
        'run_rel': run_rel,
        'passed': all_pass,
        'checks': checks,
        'max_metric_diff': float(max_metric_diff),
        'max_probe_diff': float(max_probe_diff),
        'max_boot_diff': float(max_boot_diff),
        'budget_violations': int(budget_violations),
        'seq_probe_violations': int(seq_probe_violations),
        'abstain_violations': int(abstain_violations),
        'replay_mismatch': int(replay_mismatch),
        'selftest_run': tres.testsRun,
        'selftest_failures': len(tres.failures),
        'selftest_errors': len(tres.errors),
        'actions_row_count': len(rows),
    }
    CM.dump_json(run / 'verify.json', verify_out)

    # SHA256SUMS.txt covering all files in run dir (excluding itself)
    lines = []
    for p in sorted(run.iterdir()):
        if p.is_file() and p.name != 'SHA256SUMS.txt':
            lines.append(f'{CM.sha(p)}  {p.name}')
    CM.write_text(run / 'SHA256SUMS.txt', '\n'.join(lines) + '\n')
    return verify_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    args = ap.parse_args()
    out = verify_run(args.run)
    print('VERIFY:', 'PASS' if out['passed'] else 'FAIL', args.run)
    for k, v in out['checks'].items():
        print(' ', k, '=', v)
    print('  max_metric_diff=%.2e max_boot_diff=%.2e selftest=%d/%d' % (
        out['max_metric_diff'], out['max_boot_diff'],
        out['selftest_run'] - out['selftest_failures'] - out['selftest_errors'],
        out['selftest_run']))
    if not out['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
