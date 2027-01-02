"""Q6/03: dev2 820f26a read-only snapshot integration — dual-model contract checks.

Per the Q6 execution spec (01-03):
  * wrap BOTH dev2 backends in ThreeMethodOnlyModel and exercise them live:
    - AnalyticModel (analytic stand-in, always available);
    - LearnedModel("mlp", ...) fitted on dev2's OWN dev split (seed=31013,
      validation=61) — dev2's own training worlds only, never R6 blind sets;
  * pass dev2_model/check.py replay + reversed_candidate_check + the 2 regular /
    2 probe window adapter (encode overflow must be rejected);
  * TabICLv2 stays 'awaiting_dev2_ckpt_dropoff' unless P/dev2-weights appears.

Cross-scoring of the formal blind decisions is owned by bridge.cross_scoring_q6
(writes handoff/dev2/cross_scoring_receipt.json).  This module NEVER touches that
file (Q6 zero-clobber rule); it writes handoff/dev2/dev2_integration_receipt.json.

Run: python -B -X utf8 -m bridge.dev2_integration
"""
import json
import sys
import time
from dataclasses import replace

import numpy as np

from common_r import R_DIR, sha256_file, utc_now, write_json

VENDOR = R_DIR / 'vendor' / 'dev2'
sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research'))
sys.path.insert(0, str(VENDOR))
from dev2_model.physics import AnalyticModel  # noqa: E402  dev2 820f26a frozen snapshot
sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3'))
try:
    from contracts.interface_v1 import HistoryStep, ProbeAction, TaskSpec  # noqa: F401
except Exception:  # contracts not landed yet (vendor lane)
    HistoryStep = ProbeAction = TaskSpec = None

DEV2_SPLIT_SEED = 31013
DEV2_VALIDATION = 61
DEV2_COMMIT = '820f26ada0361f1d5c3b37e7e44dac84ecaa44c7'


def _weights_dir():
    return R_DIR.parents[1] / 'dev2-weights'


def contract_checks():
    """Fast analytic three-method contract (kept API-compatible with Q5 tests)."""
    model = AnalyticModel()
    methods = [m for m in ('predict_observation', 'predict_task_outcome', 'feasible_action_probs') if callable(getattr(model, m, None))]
    weights_dir = _weights_dir()
    res = {'analytic_methods_present': methods, 'three_method_contract': len(methods) == 3,
           'tabicl_weights_present': weights_dir.exists(),
           'tabicl_status': 'awaiting_dev2_ckpt_dropoff' if not weights_dir.exists() else 'weights_present'}
    if TaskSpec is not None:
        task = TaskSpec(task_id='q5', mass_kg=1.0, mu_base=0.25, goal_cam_m=0.5, tol_m=0.02, deadline_s=1.4, wall_m=None)
        cands = [0.2, 0.5, 0.9, 1.4]
        p1 = model.feasible_action_probs([], task, cands)
        p2 = model.feasible_action_probs([], task, list(reversed(cands)))
        aligned = all(abs(a - b) <= 1e-12 for a, b in zip(p2, reversed(p1)))
        res['reversed_candidate_aligned'] = bool(aligned)
        res['prob_vector_valid'] = bool(len(p1) == len(cands) and all(0 <= float(x) <= 1 for x in p1))
        probe_probe = ProbeAction(probe_id='p', impulse_ns=1.0, target_x_m=0.4)
        pred = model.predict_observation([], probe_probe)
        res['predict_observation_ok'] = bool(np.isfinite(pred.mean_m) and pred.std_m > 0)
        pred2, _ = model.predict_task_outcome([], task, 1.0)
        res['predict_task_outcome_ok'] = bool(np.isfinite(pred2.mean_m))
        # 2 regular + 2 probe window adapter (max allowed by dev2 encode)
        hist = []
        try:
            from dev2_model.model import encode
            rows = [HistoryStep(step_idx=i, phase=('regular' if i < 2 else 'probe'), impulse_ns=0.5 + 0.1 * i,
                                wall_m=None, y_obs_m=0.2 + 0.05 * i, sigma_obs_m=0.02) for i in range(4)]
            enc = encode(rows)
            res['window_2reg_2probe_adapter'] = {'ok': True, 'encoded_dim': len(enc)}
            try:
                encode(rows + [HistoryStep(step_idx=4, phase='regular', impulse_ns=0.9, wall_m=None, y_obs_m=0.3, sigma_obs_m=0.02)])
                res['window_2reg_2probe_adapter']['overflow_rejected'] = False
            except ValueError:
                res['window_2reg_2probe_adapter']['overflow_rejected'] = True
        except Exception as e:
            res['window_2reg_2probe_adapter'] = {'ok': False, 'error': f'{type(e).__name__}: {e}'}
    return res


def mlp_contract_checks():
    """Live LearnedModel('mlp') contract: dev2 split 31013 fit + check.py replay +
    reversed candidates + 2reg/2probe window, all through ThreeMethodOnlyModel."""
    from dev2_model.simulation import split_worlds
    from dev2_model.context import make_model
    from dev2_model.check import check as dev2_check
    from bridge.harness import ThreeMethodOnlyModel, reversed_candidate_check

    res = {'mode': 'mlp', 'split_seed': DEV2_SPLIT_SEED, 'validation_worlds': DEV2_VALIDATION,
           'data_source': "dev2_model.simulation.split_worlds(seed=31013, validation=61) — dev2's own dev worlds",
           'touches_r6_blind_sets': False}
    t0 = time.perf_counter()
    splits = split_worlds(seed=DEV2_SPLIT_SEED, validation=DEV2_VALIDATION)
    t1 = time.perf_counter()
    res['n_worlds'] = {k: int(len(v)) for k, v in splits.items() if hasattr(v, '__len__')}
    inner = make_model(splits, 'mlp')
    t2 = time.perf_counter()
    res['model_id'] = str(getattr(inner, 'model_id', 'mlp-v1'))
    res['split_seconds'] = round(t1 - t0, 2)
    res['fit_seconds'] = round(t2 - t1, 2)

    model = ThreeMethodOnlyModel(inner)
    replay = dev2_check(model)  # raises on any misalignment (wall+free, reversed, permuted, split)
    res['dev2_check_ok'] = True
    res['dev2_check_model_id'] = replay['model_id']

    sample = json.loads((VENDOR / 'integration' / 'examples.json').read_text(encoding='utf-8'))['world_model']
    hist = [HistoryStep(**r) for r in sample['history']]
    task_wall = TaskSpec(**sample['task'])
    cands = sample['candidate_impulses_ns']
    ok_wall, _, _ = reversed_candidate_check(model, hist, task_wall, cands)
    task_free = replace(task_wall, wall_m=None, goal_cam_m=0.60, tol_m=0.06)
    ok_free, _, _ = reversed_candidate_check(model, hist, task_free, cands)
    res['reversed_candidate_aligned'] = bool(ok_wall and ok_free)

    # 2 regular + 2 probe window through the live model (encode overflow must be rejected)
    hist4 = [HistoryStep(step_idx=0, phase='regular', impulse_ns=3.3, wall_m=0.55,
                         y_obs_m=0.112, sigma_obs_m=0.018),
             HistoryStep(step_idx=1, phase='regular', impulse_ns=2.1, wall_m=None,
                         y_obs_m=0.141, sigma_obs_m=0.020),
             HistoryStep(step_idx=2, phase='probe', impulse_ns=-1.566, wall_m=None,
                         y_obs_m=-0.512, sigma_obs_m=0.019),
             HistoryStep(step_idx=3, phase='probe', impulse_ns=0.826, wall_m=None,
                         y_obs_m=0.281, sigma_obs_m=0.021)]
    probs4 = model.feasible_action_probs(hist4, task_wall, cands)
    overflow_rejected = False
    try:
        model.feasible_action_probs(
            hist4 + [HistoryStep(step_idx=4, phase='regular', impulse_ns=1.0, wall_m=None,
                                 y_obs_m=0.2, sigma_obs_m=0.02)],
            task_wall, cands)
    except ValueError:
        overflow_rejected = True
    res['window_2reg_2probe_model'] = {
        'ok': bool(len(probs4) == len(cands) and all(0.0 <= float(p) <= 1.0 for p in probs4)),
        'overflow_rejected': overflow_rejected}
    return res


def vendor_manifest_stats():
    stats = {}
    for name in ('dev2', 'dev3'):
        p = R_DIR / 'vendor' / name / 'vendor_manifest.json'
        if p.exists():
            man = json.loads(p.read_text(encoding='utf-8'))
            stats[name] = int(len(man.get('files', {})))
        else:
            stats[name] = None
    return stats


def main(argv=None):
    cc = contract_checks()
    t0 = time.perf_counter()
    mc = mlp_contract_checks()
    elapsed = round(time.perf_counter() - t0, 2)
    window_ok = bool(mc.get('window_2reg_2probe_model', {}).get('ok')) and \
        bool(mc.get('window_2reg_2probe_model', {}).get('overflow_rejected'))
    rec = {'schema': 'q6-dev2-integration-receipt-v1', 'generated_at_utc': utc_now(),
           'dev2_commit': DEV2_COMMIT, 'vendor_manifest_files': vendor_manifest_stats(),
           'analytic': cc, 'mlp': mc, 'elapsed_seconds': elapsed,
           'dual_model_contract_pass': bool(cc.get('three_method_contract') and cc.get('reversed_candidate_aligned')
                                            and mc.get('dev2_check_ok') and mc.get('reversed_candidate_aligned')
                                            and window_ok),
           'cross_scoring_note': 'formal blind cross-scoring is owned by bridge.cross_scoring_q6 '
                                 '-> handoff/dev2/cross_scoring_receipt.json (this module never writes it)'}
    out = R_DIR / 'handoff' / 'dev2' / 'dev2_integration_receipt.json'
    write_json(out, rec, overwrite=True)
    print('analytic contract:', cc.get('three_method_contract'), '| reversed:', cc.get('reversed_candidate_aligned'))
    print('mlp: model_id', mc.get('model_id'), '| dev2_check_ok', mc.get('dev2_check_ok'),
          '| reversed', mc.get('reversed_candidate_aligned'), '| window', mc.get('window_2reg_2probe_model'),
          '| fit_s', mc.get('fit_seconds'))
    print('dual_model_contract_pass =', rec['dual_model_contract_pass'], f'({elapsed}s)')
    return 0 if rec['dual_model_contract_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
