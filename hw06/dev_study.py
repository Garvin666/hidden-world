"""HW-06 Task 02: dev causal benefit check (closed_bma vs diagnostic oracle_ref_mu_bma)."""
import numpy as np
from hw06 import audit_prev as AP
from hw06 import common as CM
from hw06 import physics as PH
from hw06 import policy as P
from hw06 import tasks as T


def run_dev_study(run_rel='results/hw06_01', write=True):
    proto = T.load_protocol()
    if write:
        run = CM.create_run(run_rel)
        CM.dump_json(run / 'env.json', CM.env_snapshot(run_rel))
    else:
        run = None

    audit = AP.audit_hw05r_unknown_friction()
    probe_table = PH.score_probes_4d()
    iso = P.isolation_tests(proto=proto)
    if not iso['passed']:
        raise RuntimeError('isolation tests failed: %r' % iso)

    # Dedicated paired dev sequences with mid-sequence ref_friction switch (normal warmup -> mu_new)
    n_pair = int(proto['counts']['dev_oracle_pair'])
    pair_seed = int(proto['seeds']['dev_oracle_pair'])
    seqs_pair = T.make_split(pair_seed, n_pair, groups=('ref_friction',), proto=proto)
    # Also generate main 6-group dev split for dedup check
    seqs_dev = T.make_split(int(proto['seeds']['dev']), int(proto['counts']['dev_per_group']), proto=proto)
    dedup = T.dedup_report({'dev_pair': seqs_pair, 'dev': seqs_dev})

    closed_s, oracle_s = [], []
    closed_det_rows, oracle_det_rows = [], []
    for s in seqs_pair:
        det = P._det_bocpd_mix(s['readings'])
        rc = P.run_policy(s, 'old_bma', {'budget': 1}, det=det, oracle_use_true_mu_ref=False)
        ro = P.run_policy(s, 'oracle_ref_mu_bma', {'budget': 1}, det=det, oracle_use_true_mu_ref=True)
        closed_s.append(rc['summary'])
        oracle_s.append(ro['summary'])
        if s['idx'] < 3:
            closed_det_rows.append({'seq': s['idx'], 'tau': s['tau'], 'mu_new': s['mu_new'],
                                    'sample_steps': [r for r in rc['rows'] if s['tau'] - 1 <= r['step'] < s['tau'] + 6]})
            oracle_det_rows.append({'seq': s['idx'], 'tau': s['tau'], 'mu_new': s['mu_new'],
                                    'sample_steps': [r for r in ro['rows'] if s['tau'] - 1 <= r['step'] < s['tau'] + 6]})

    b_seed = int(proto['seeds']['bootstrap'])
    n_boot = int(proto['thresholds']['recovery']['bootstrap_resamples'])
    boot_win5 = P.paired_bootstrap([x['fail_win5'] for x in closed_s],
                                   [x['fail_win5'] for x in oracle_s], n_boot=n_boot, seed=b_seed)
    boot_after5 = P.paired_bootstrap([x['fail_after5'] for x in closed_s],
                                     [x['fail_after5'] for x in oracle_s], n_boot=n_boot, seed=b_seed)
    boot_all = P.paired_bootstrap([x['fail_all'] for x in closed_s],
                                  [x['fail_all'] for x in oracle_s], n_boot=n_boot, seed=b_seed)

    # Diagnostic layer breakdown (misattribution -> camera inverse error -> task failure)
    def _diag(ss):
        return {
            'mean_pW_after': float(np.mean([x['mean_pW_after'] for x in ss])),
            'mean_pS_after': float(np.mean([x['mean_pS_after'] for x in ss])),
            'mean_goal_err_win5': float(np.mean([x['mean_goal_err_win5'] for x in ss if x['mean_goal_err_win5'] is not None])),
            'mean_goal_err_after5': float(np.mean([x['mean_goal_err_after5'] for x in ss if x['mean_goal_err_after5'] is not None])),
            'mean_e_hat_err_win5': float(np.mean([x['mean_e_hat_err_win5'] for x in ss if x['mean_e_hat_err_win5'] is not None])),
            'fail_win5': float(np.mean([x['fail_win5'] for x in ss])),
            'fail_after5': float(np.mean([x['fail_after5'] for x in ss])),
            'fail_all': float(np.mean([x['fail_all'] for x in ss])),
            'probes_used_mean': float(np.mean([x['probes_used'] for x in ss])),
        }

    # Check anchor exact mathematical identity under nominal mu0
    anchor_checks = {
        'J_anchor': PH.J_ANCHOR,
        'N_mean': PH.ref_probe_mean('free_anchor', PH.MU0, PH.E0, 0.0, 1.0),
        'W_mean': PH.ref_probe_mean('free_anchor', PH.MU0, 0.52, 0.0, 1.0),
        'S_mean': PH.ref_probe_mean('free_anchor', PH.MU0, PH.E0, *PH.camera_for_scale(0.52)),
        'F_030_mean': PH.ref_probe_mean('free_anchor', 0.30, PH.E0, 0.0, 1.0),
        'F_035_mean': PH.ref_probe_mean('free_anchor', 0.35, PH.E0, 0.0, 1.0),
        'F_040_mean': PH.ref_probe_mean('free_anchor', 0.40, PH.E0, 0.0, 1.0),
    }
    anchor_checks['max_old_diff'] = max(
        abs(anchor_checks['N_mean'] - PH.L0),
        abs(anchor_checks['W_mean'] - PH.L0),
        abs(anchor_checks['S_mean'] - PH.L0),
    )

    gate_min = float(proto['thresholds']['dev_oracle_recovery_min_pp'])
    recovery_gate_passed = bool(boot_win5['diff'] >= gate_min)

    dev_out = {
        'protocol_version': proto['protocol_version'],
        'protocol_sha256': CM.sha(CM.check_path(T.PROTOCOL_REL)),
        'diagnostic_warning': 'oracle_ref_mu_bma is diagnostic_only on dev split; NEVER used in formal policies.',
        'legacy_audit': audit,
        'anchor_math_check': anchor_checks,
        'probe_4d_table': probe_table,
        'isolation_tests': iso,
        'dedup_dev': dedup,
        'pair_seed': pair_seed,
        'n_pairs': n_pair,
        'closed_bma_diag': _diag(closed_s),
        'oracle_ref_mu_bma_diag': _diag(oracle_s),
        'paired_diff_win5': boot_win5,
        'paired_diff_after5': boot_after5,
        'paired_diff_all': boot_all,
        'recovery_gate_min_pp': gate_min,
        'recovery_gate_passed': recovery_gate_passed,
        'sample_traces_closed': closed_det_rows,
        'sample_traces_oracle': oracle_det_rows,
    }
    if write:
        CM.dump_json(run / 'dev.json', dev_out)
    return dev_out
