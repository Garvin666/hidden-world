"""Q5 03: dev2 820f26a read-only snapshot integration, contract checks and independent cross-scoring."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from common_r import R_DIR, sha256_file, write_json
from paired import physics as PH

VENDOR = R_DIR / 'vendor' / 'dev2'
sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research'))
sys.path.insert(0, str(VENDOR))
from dev2_model.physics import AnalyticModel  # dev2 820f26a frozen snapshot
sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3'))
try:
    from contracts.interface_v1 import HistoryStep, ProbeAction, TaskSpec
except Exception:
    HistoryStep = ProbeAction = TaskSpec = None


def contract_checks():
    model = AnalyticModel()
    methods = [m for m in ('predict_observation', 'predict_task_outcome', 'feasible_action_probs') if callable(getattr(model, m, None))]
    res = {'analytic_methods_present': methods, 'three_method_contract': len(methods) == 3,
           'tabicl_weights_present': (R_DIR.parents[1] / 'dev2-weights').exists(),
           'tabicl_status': 'awaiting_dev2_ckpt_dropoff' if not (R_DIR.parents[1] / 'dev2-weights').exists() else 'weights_present'}
    if TaskSpec is not None:
        task = TaskSpec(task_id='q5', mass_kg=1.0, mu_base=0.25, goal_cam_m=0.5, tol_m=0.02, deadline_s=1.4, wall_m=None)
        cands = [0.2, 0.5, 0.9, 1.4]
        p1 = model.feasible_action_probs([], task, cands)
        p2 = model.feasible_action_probs([], task, list(reversed(cands)))
        aligned = all(abs(a - b) <= 1e-12 for a, b in zip(p2, reversed(p1)))
        res['reversed_candidate_aligned'] = bool(aligned)
        res['prob_vector_valid'] = bool(len(p1) == len(cands) and all(0 <= float(x) <= 1 for x in p1))
        probe = ProbeAction(probe_id='p', impulse_ns=1.0, target_x_m=0.4)
        pred = model.predict_observation([], probe)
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


def true_x_end(t, impulse):
    p = t['params']; v0 = float(impulse) / float(t['mass_kg'])
    if p['law'] == 'linear':
        return float(PH.x_nowall_linear(np.array([v0]), p['mu'], p['k'], t['deadline_s'])[0])
    if p['law'] == 'quad':
        return float(PH.x_nowall_quad(np.array([v0]), p['mu'], p['q'], t['deadline_s'])[0])
    return float(PH.x_nowall_piecewise(np.array([v0]), p['mu'], p['mu2'], p['v_sw'], t['deadline_s'])[0])


def cross_score():
    truth = [json.loads(l) for l in (R_DIR / 'private' / 'truth' / 'decision.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    truth = [t for t in truth if t['split'] == 'eval']
    main = [json.loads(l) for l in (R_DIR / 'sealed' / 'predictions' / 'main_predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    dp = {r['rec_id']: r for r in main if r.get('kind') == 'decision'}
    cand, ref = 'worst_minimax', 'mean_hit_no_ood_gate'
    logs, tr = [], []
    for i, t in enumerate(truth):
        rid = t['rec_id']
        tr.append({'episode_id': rid, 'world_id': t['family_id'], 'case_id': 'fixed', 'group': ('ood' if t['ood'] else 'in_model'),
                   'goal_m': float(t['goal_m']), 'tol_m': float(t['tol_m']), 'wall_m': None})
        for pol in (cand, ref):
            pr = dp[rid]['methods'][pol]
            if pr['action'] == 'execute':
                step = {'remaining': 1, 'locked': False, 'overlap': False, 'decision_type': 'execute',
                        'max_feas_prob': float(pr.get('score') or 0.0), 'final_impulse_ns': float(pr['impulse'])}
            else:
                step = {'remaining': 1, 'locked': False, 'overlap': False, 'decision_type': 'abstain', 'impulse_ns': None, 'max_feas_prob': 0.0}
            logs.append({'episode_id': rid, 'policy_id': pol, 'model_id': 'dev1-frozen-q5', 'budget': 1, 'steps': [step]})
    # truth fields depend on actual executed impulse per episode+policy; dev2 truth schema is one truth per case?
    # build truth per episode with candidate impulse; then run candidate scoring only, and separately reference.
    out = {}
    for pol in (cand, ref):
        logs_p = [r for r in logs if r['policy_id'] == pol]
        trup = []
        for t in truth:
            rid = t['rec_id']; pr = dp[rid]['methods'][pol]
            if pr['action'] == 'execute':
                xend = true_x_end(t, pr['impulse']); fin = float(pr['impulse'])
                row = {'episode_id': rid, 'world_id': t['family_id'], 'case_id': 'fixed',
                       'group': ('ood' if t['ood'] else 'in_model'), 'goal_m': float(t['goal_m']),
                       'tol_m': float(t['tol_m']), 'wall_m': None, 'x_end_m': xend, 'contact': False,
                       'final_impulse_ns': fin}
            else:
                row = {'episode_id': rid, 'world_id': t['family_id'], 'case_id': 'fixed',
                       'group': ('ood' if t['ood'] else 'in_model'), 'goal_m': float(t['goal_m']),
                       'tol_m': float(t['tol_m']), 'wall_m': None, 'x_end_m': None, 'contact': False,
                       'final_impulse_ns': None}
            trup.append(row)
        lp = R_DIR / 'handoff' / 'dev2' / f'logs_{pol}.json'; tp = R_DIR / 'handoff' / 'dev2' / f'truth_{pol}.json'
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(logs_p), encoding='utf-8'); tp.write_text(json.dumps(trup), encoding='utf-8')
        cmd = [sys.executable, '-B', '-m', 'dev2_model.scoring', '--logs', str(lp), '--truth', str(tp), '--candidate', pol]
        env = dict(__import__('os').environ); env['PYTHONPATH'] = str(VENDOR) + ';' + str(R_DIR / 'vendor' / 'dev3')
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(VENDOR))
        out[pol] = {'returncode': proc.returncode, 'stdout_tail': proc.stdout.strip().splitlines()[-8:], 'stderr_tail': proc.stderr.strip().splitlines()[-3:]}
    return {'n_eval_records': len(truth), 'scoring_runs': out}


def main():
    cc = contract_checks()
    cs = cross_score()
    rec = {'schema': 'q5-dev2-cross-scoring-receipt-v1', 'dev2_commit': '820f26ada0361f1d5c3b37e7e44dac84ecaa44c7',
           'vendor_manifest': {str(p.relative_to(VENDOR)): sha256_file(p) for p in sorted(VENDOR.rglob('*')) if p.is_file()},
           'contract_checks': cc, 'cross_scoring': cs,
           'status': 'analytic_contract_pass' if cc.get('three_method_contract') else 'contract_fail'}
    p0 = R_DIR / 'handoff' / 'dev2' / 'cross_scoring_receipt.json'
    if p0.exists(): p0.unlink()
    write_json(p0, rec)
    p1 = R_DIR / 'handoff' / 'dev2' / 'dev1_frozen_logs.json'
    if p1.exists(): p1.unlink()
    write_json(p1, {'note': 'see logs_*.json in handoff/dev2; generated from sealed predictions', 'n': cs['n_eval_records']})
    print('dev2 integration:', cc, 'scoring rc', {k: v['returncode'] for k, v in cs['scoring_runs'].items()})


if __name__ == '__main__':
    main()
