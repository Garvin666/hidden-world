"""Q6 freeze: import dev-only frozen params (seeds WITHHELD/WITHHELD), write protocol/frozen.json
before any formal data generation. ZERO post-seal patch discipline: everything below must be
final before generate.py runs."""
import json
from common_r import R_DIR, sha256_file, utc_now, write_json


def freeze_protocol():
    fz = R_DIR / 'protocol' / 'frozen.json'
    if fz.exists():
        raise SystemExit('protocol/frozen.json exists; refusing overwrite')
    prereg = R_DIR / 'protocol' / 'prereg.json'
    if not prereg.exists():
        raise SystemExit('protocol/prereg.json missing; preregister first')
    cal = json.loads((R_DIR / 'results' / 'calibrate' / 'params.json').read_text(encoding='utf-8'))
    if cal.get('calibrate_seed') != WITHHELD:
        raise SystemExit(f'calibrate seed mismatch: {cal.get("calibrate_seed")} != WITHHELD')
    taus = {proto: spec['tau'] for proto, spec in cal['protocols'].items()}
    for proto in ('crc_alpha_0.05', 'cov_0.50', 'crc_alpha_0.02'):
        if proto not in taus:
            raise SystemExit(f'missing frozen protocol {proto}')
        if 'mean_hit' not in taus[proto] or 'mean_hit_no_ood_gate' not in taus[proto]:
            raise SystemExit(f'protocol {proto} lacks fair taus for the engine contrast pair')
    obs = json.loads((R_DIR / 'reports' / 'observation_summary.json').read_text(encoding='utf-8'))
    cal_sum = json.loads((R_DIR / 'reports' / 'calibration_summary.json').read_text(encoding='utf-8'))
    if 'q_numpy' not in cal_sum:
        raise SystemExit('calibration summary missing q_numpy (strict 95% finite-sample q)')
    if cal_sum.get('confidence_nominal') != 0.95:
        raise SystemExit('calibration nominal confidence must be strict 0.95 (P1-D)')
    code_files = ['common_r.py', 'paired/physics.py', 'paired/worlds.py', 'paired/examples.py',
                  'decision/inference.py', 'decision/freeze.py', 's1/calibration.py',
                  's1/knowledge.py', 's1/observation.py', 's1/gates.py',
                  'isolation/payload.py', 'isolation/probe_inside.py',
                  'isolation/run_isolated_predict.py', 'bridge/harness.py',
                  'generate.py', 'score.py', 'audit.py', 'run.py']
    code_hash = {f: sha256_file(R_DIR / f) for f in code_files if (R_DIR / f).exists()}
    proto = {
        'schema': 'q6-frozen-v1', 'protocol_id': 'LATENT-Q6-DEV1-20261231-1448',
        'task_id': 'LATENT-D1-20261231-1448-Q6', 'frozen_at_utc': utc_now(),
        'prereg_sha256': sha256_file(prereg),
        'knowledge_revision_rule_approval': {'approved_before_new_data': True,
                                             'approved_at': '2026-12-31T13:36:00+08:00'},
        'docker_isolation_approval': {'D2_approved': True, 'approved_at': '2026-12-31T13:36:00+08:00'},
        'main_engine': 'mean_hit+OOD_gate',
        'formal_eval_allowed': True,
        'formal_eval_status': 'APPROVED (D1/D2 2026-12-31T13:36+08:00; one-shot on WITHHELD-WITHHELD+WITHHELD-WITHHELD)',
        'engine_note': 'Q5 formal blind test: mean_hit beat worst_minimax on all three splits; '
                       'worst_minimax retained as control, source_effect attribution_only=true',
        'axis': 'linspace(0.6, 5.5, 121)',
        'axis_step_ns': 4.9 / 120.0,
        'params_protocols': {
            'tau_crc_alpha_0.05': taus['crc_alpha_0.05'],
            'tau_cov_0.50': taus['cov_0.50'],
            'tau_crc_alpha_0.02': taus['crc_alpha_0.02'],
            'union_threshold_cal_clean': obs['union_threshold'],
            'union_threshold_source': 'LTT/CP on clean calibrate seed WITHHELD n=250',
            'calibration_q95_strict': cal_sum['q_numpy'],
            'calibration_confidence': 0.95,
            'knowledge_z_threshold': 4.0,
            'forecast_query_speed_mps': 3.2,
            'action_grid': 'linspace(0.6, 5.5, 121)',
        },
        'seeds': {'eval': {'seeds': [WITHHELD, WITHHELD, WITHHELD, WITHHELD, WITHHELD], 'per_seed': 300},
                  'stress': {'seeds': [WITHHELD, WITHHELD], 'per_seed': 300},
                  'real_shift': {'seeds': [WITHHELD, WITHHELD], 'per_seed': 300},
                  'clean_n_formal': {'seed': WITHHELD, 'n': 300},
                  'knowledge_formal': {'seed': WITHHELD, 'n': 300},
                  'withdrawal_formal': {'seed': WITHHELD, 'n': 200},
                  'dev_pool': {'dev': WITHHELD, 'calibrate': WITHHELD, 'select': WITHHELD,
                               'withdrawal': WITHHELD, 'knowledge': WITHHELD,
                               'calibrate_clean': WITHHELD},
                  'one_shot': True},
        'formal_splits': ['eval', 'stress', 'real_shift'],
        'protocols': ['crc_alpha_0.05', 'cov_0.50', 'crc_alpha_0.02'],
        'primary_protocol': 'crc_alpha_0.05',
        'source_effect': {'attribution_only': True},
        'stage2': {'draft': 'protocol/stage2_prereg_draft.md', 'executed_in_q6': False},
        'zero_post_seal_patch': True,
        'docker_isolation': 'zero bind-mount; 8/8 refusal probes before each phase',
        'code_sha256': code_hash,
        'frozen_params_note': 'all thresholds fitted ONLY on consumed dev seeds WITHHELD/WITHHELD',
    }
    write_json(fz, proto)
    print('Q6 frozen protocol written with', len(code_hash), 'code hashes;',
          'main engine = mean_hit+OOD_gate; protocols =', proto['protocols'])


if __name__ == '__main__':
    freeze_protocol()
