"""Read-only audit of HW-05R unknown_friction stress metrics before HW-06 dev study."""
from hw06 import common as CM


def audit_hw05r_unknown_friction(metrics_rel=CM.SOURCE_HW05R_METRICS):
    m = CM.read_json(CM.check_path(metrics_rel))
    uf = m['stress']['by_mechanism']['unknown_friction']
    out = {}
    for meth in ('two_step', 'bma'):
        d = uf[meth]
        pg = d['primary_groups']
        p_fail = float(pg['physics_recover']['primary_failure'])
        c_fail = float(pg['camera_recover']['primary_failure'])
        # Each recover group in hw05r stress has 16 sequences * 4 windows * 5 steps = 320 steps.
        p_n = int(d['by_group']['physics_recover']['n_sequences']) * 20
        c_n = int(d['by_group']['camera_recover']['n_sequences']) * 20
        p_cnt = round(p_fail * p_n)
        c_cnt = round(c_fail * c_n)
        tot_n = p_n + c_n
        tot_cnt = p_cnt + c_cnt
        out[meth] = {
            'physics_recover_fail_count': p_cnt,
            'physics_recover_total': p_n,
            'physics_recover_fail_rate': p_fail,
            'camera_recover_fail_count': c_cnt,
            'camera_recover_total': c_n,
            'camera_recover_fail_rate': c_fail,
            'combined_fail_count': tot_cnt,
            'combined_total': tot_n,
            'combined_fail_rate': float(d['primary_failure']),
            'combined_recalc_match': abs(tot_cnt / tot_n - float(d['primary_failure'])) < 1e-12,
            'stable_state_n': int(d['stable_state_n']),
            'stable_alarms': int(d['stable_alarms']),
            'stable_alarm_per100': float(d['stable_alarm_per100']),
            'stable_false_writes': int(d['stable_false_writes']),
            'writes_total': int(d['writes_total']),
        }
    return {
        'source_file': metrics_rel,
        'source_sha256': CM.sha(CM.check_path(metrics_rel)),
        'formal_primary': {
            'two_step_failure': float(m['primary']['candidate_primary_failure']),
            'bma_failure': float(m['primary']['control_primary_failure']),
        },
        'unknown_friction_audit': out,
        'interpretation_note': (
            'In hw05r unknown_friction stress, mu_ref is fixed in [0.30, 0.40] from step 0. '
            'The alarm flag reflects generic deviation suspicion against mu0=0.25, NOT '
            'recognition of an out-of-assumption cause, and failure rate is NOT high-confidence error rate.'
        ),
    }
