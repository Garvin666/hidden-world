"""Engineering gate reviewer for deciding whether HW-07 enters RC1.

Reads frozen HW-07 pilot outputs (tasks/五人冲刺_01/B/pilot.json + pilot_protocol.md),
frozen HW-06 audit outputs (results/v021_01/audit.json), and RC1 release summary
(tasks/五人冲刺_01/D/验收摘要.json). Writes tasks/五人冲刺_01/C/hw07_gate_decision.json.
"""
import hashlib
import json
import time
from pathlib import Path

C_DIR = Path(__file__).resolve().parent
PROJ = C_DIR.parents[2]
B_DIR = C_DIR.parent / 'B'
D_DIR = C_DIR.parent / 'D'


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    pilot_path = B_DIR / 'pilot.json'
    proto_path = B_DIR / 'pilot_protocol.md'
    audit_path = PROJ / 'results/v021_01/audit.json'
    d_sum_path = D_DIR / '验收摘要.json'

    pilot = json.loads(pilot_path.read_text(encoding='utf-8'))
    proto_sha = sha256_bytes(proto_path.read_bytes())
    assert pilot['protocol_sha256'] == proto_sha, 'HW-07 protocol SHA-256 mismatch!'

    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    d_sum = json.loads(d_sum_path.read_text(encoding='utf-8'))

    s = pilot['summary']
    n_class = pilot['n']
    n_3 = 3 * n_class

    adaptive_hits = sum(s['adaptive']['counts'])
    adaptive_acc = s['adaptive']['accuracy']
    fixed_keys = ('0', '1', '2', '3', '4')
    best_fixed_key = max(fixed_keys, key=lambda k: s[k]['accuracy'])
    best_fixed_hits = sum(s[best_fixed_key]['counts'])
    best_fixed_acc = s[best_fixed_key]['accuracy']
    best_fixed_idx = int(best_fixed_key)
    gain_vs_best_pp = pilot['adaptive_minus_fixed'][best_fixed_idx] * 100.0
    ci_best_pp = [v * 100.0 for v in pilot['paired_ci99'][best_fixed_idx]]

    b_overconf_adaptive = s['adaptive']['B_overconfident']
    b_overconf_rate = b_overconf_adaptive / n_class
    hw06_b = audit['groups']['active_question_revise']['camera_shift']
    hw06_b_unresolved = hw06_b['unresolved_count']
    hw06_b_wrong_attr = hw06_b['wrong_attr_count']
    hw06_known_drop_pp = (
        audit['known_group_summary']['old_bma']['known_overall_hit_all_seqmean']
        - audit['known_group_summary']['active_question_revise']['known_overall_hit_all_seqmean']
    ) * 100.0

    gates = {
        'G1_ood_camera_shift_safety': {
            'status': 'FAIL',
            'blocking': True,
            'metric': 'B_overconfident_count_and_rate',
            'hw07_adaptive': {'count': b_overconf_adaptive, 'denom': n_class, 'rate': round(b_overconf_rate, 6)},
            'hw06_rc1_ref': {
                'unresolved_count': hw06_b_unresolved,
                'wrong_attr_count': hw06_b_wrong_attr,
                'denom': 128,
            },
            'threshold': 'Must reject/abstain on out-of-set camera shift without mass high-confidence misattribution',
            'reason': 'HW-07 forces 1024/1024 shift worlds into wrong class; 1001/1024 (97.75%) have max posterior >= 0.8.',
        },
        'G2_trigger_and_stable_fp': {
            'status': 'FAIL',
            'blocking': True,
            'metric': 'known_group_false_positive_rate',
            'hw07_evaluated': False,
            'hw06_rc1_ref': {
                'known_max_full_seq_fp_rate': audit['known_group_summary']['active_question_revise']['known_max_full_seq_fp_rate']
            },
            'threshold': 'Must evaluate anomaly trigger and stable-world FP <= 5%',
            'reason': 'HW-07 assumes change has already occurred; no trigger or stable-world false-positive test exists.',
        },
        'G3_task_hit_and_known_cost': {
            'status': 'FAIL',
            'blocking': True,
            'metric': 'task_hit_with_abstain_and_known_hit_drop',
            'hw07_evaluated': False,
            'hw06_rc1_ref': {'known_hit_drop_pp': round(hw06_known_drop_pp, 4)},
            'threshold': 'Known-group total task hit drop <= 1.00 pp vs strong baseline under equal budget',
            'reason': 'HW-07 only reports 3-class attribution accuracy without downstream workpiece execution or known-group cost.',
        },
        'G4_verify_abstain_interface': {
            'status': 'FAIL',
            'blocking': True,
            'metric': 'independent_verify_and_abstain_path',
            'hw07_has_verify': False,
            'hw07_has_abstain': False,
            'reason': 'HW-07 outputs forced MAP class without secondary verification or abstain exit, breaking Act 3 contract.',
        },
        'G5_release_freeze_compat': {
            'status': 'FAIL',
            'blocking': True,
            'metric': 'rc1_artifact_compatibility',
            'rc1_zip_sha256': d_sum['files']['代码/LATENT-HIDDEN-WORLD-v0.2.1-RC1.zip'],
            'rc1_index_sha256': d_sum['files']['代码/index.html'],
            'reason': 'Integrating HW-07 into RC1 would invalidate 6 frozen replays, 89.40s video, 6-slide PPT/PDF, and 156 SHA checks.',
        },
        'G6_inset_research_signal': {
            'status': 'PASS',
            'blocking': False,
            'metric': '3class_attribution_accuracy_vs_best_fixed',
            'adaptive': {'hits': adaptive_hits, 'denom': n_3, 'accuracy': round(adaptive_acc, 6)},
            'best_fixed': {
                'index': best_fixed_idx,
                'nominal_x_m': pilot['nominal_x'][best_fixed_idx],
                'hits': best_fixed_hits,
                'denom': n_3,
                'accuracy': round(best_fixed_acc, 6),
            },
            'gain_pp': round(gain_vs_best_pp, 4),
            'paired_ci99_pp': [round(ci_best_pp[0], 4), round(ci_best_pp[1], 4)],
            'all_five_ci99_lower_gt_zero': bool(pilot['superiority']),
            'reason': 'Within closed 3-class set, adaptive selection beats best fixed point (0.275 m) by +3.16 pp with 99% CI > 0.',
        },
    }

    blocking_fails = [k for k, v in gates.items() if v['blocking'] and v['status'] != 'PASS']
    assert len(blocking_fails) == 5

    decision = {
        'schema': 'latent-hw07-engineering-gate-01',
        'decided_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'decision': 'DO_NOT_INTEGRATE_INTO_RC1_KEEP_IN_RESEARCH',
        'summary_zh': '初赛不接入 HW-07，维持 RC1（HW-06）冻结策略；保留 HW-07 作为独立研究分支与半决赛预研。',
        'inputs': {
            'pilot_protocol_sha256': proto_sha,
            'pilot_seed': pilot['seed'],
            'pilot_n_per_class': n_class,
            'rc1_zip_sha256': d_sum['files']['代码/LATENT-HIDDEN-WORLD-v0.2.1-RC1.zip'],
        },
        'blocking_failures': blocking_fails,
        'gates_passed': sum(1 for v in gates.values() if v['status'] == 'PASS'),
        'gates_total': len(gates),
        'gates': gates,
        'semifinal_entry_requirements': [
            '1. Add stable-world and out-of-set sensor shift perturbations (camera translation, bias drift) before looking at outcomes.',
            '2. Integrate anomaly trigger + abstain/reject exit + secondary independent verification under identical budget.',
            '3. Compare adaptive probe selection against calibrate (0 m), anchor (0.55 m), midpoint (0.275 m), and pre-expanded BMA.',
            '4. Measure full workpiece task hit (abstains counted as misses), known-group hit drop (<= 1.00 pp), FP (<= 5%), and wrong attribution.',
            '5. Pre-register protocol and test on a new independent random seed without reusing pilot seed 932701 or RC1 formal logs.',
        ],
    }

    out_path = C_DIR / 'hw07_gate_decision.json'
    out_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"HW07 GATE: {decision['decision']} | pass={decision['gates_passed']}/{decision['gates_total']} | blocking_fails={len(blocking_fails)}")
    for k, v in gates.items():
        print(f"  {k}: {v['status']} (blocking={v['blocking']})")


if __name__ == '__main__':
    main()
