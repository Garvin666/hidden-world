"""Q3/04: bridge and real Dev3 CV checks; writes bridge/receipt_matrix.csv, plugin_status.md,
handoff/dev3/public_trace.json, handoff/dev2/model_capability.json.
Usage: python -B -X utf8 -m bridge.check_plugins [--force] [--help]
"""
import argparse
import csv
import json
import math
from pathlib import Path

from common_r import R_DIR, sha256_file, utc_now, write_json, write_text
from bridge import harness as H


def _obs(fid='f1', y=0.4, valid=True, sigma=0.004, reason='ok'):
    return H.CVObservation(frame_id=fid, y_hat_m=y, sigma_cv_m=sigma, valid=valid,
                           wall_detected=False, confidence=0.9, reason=reason)


def _frame(fid='f1', phase='probe', ts=1.0):
    return H.FrameMeta(frame_id=fid, phase=phase, timestamp_s=ts, camera_id='overhead_0')


def run_checks(force=False):
    checks = []

    def rec(cid, ok, detail):
        checks.append({'case_id': cid, 'passed': bool(ok), 'detail': str(detail)})

    # execution ledger rules
    lg = H.SessionLedger(session_id='s-exec', max_probes=1)
    r = lg.issue_execute(action_event_id='ex1', frame_id='fx1', impulse_ns=1.5)
    hs, ev = lg.consume(action_event_id='ex1', step_idx=0,
                        frame=_frame('fx1', phase='execute', ts=1.0), obs=_obs('fx1', y=0.42))
    rec('execute_valid_observation_not_history',
        hs is None and len(lg.history) == 0 and len(lg.execute_outputs) == 1
        and lg.execute_outputs[0]['valid_terminal'] and ev['produces_history_step'] is False,
        f"history={len(lg.history)} executes={len(lg.execute_outputs)}")
    rec('execute_terminal_output_isolated',
        lg.execute_outputs[0]['y_hat_m'] == 0.42 and abs(lg.execute_outputs[0]['sigma_cv_m'] - 0.004) < 1e-12,
        lg.execute_outputs[0])

    lg2 = H.SessionLedger(session_id='s-probe', max_probes=2)
    p1 = lg2.issue_probe(action_event_id='p1', frame_id='fp1', impulse_ns=1.0)
    pdup = lg2.issue_probe(action_event_id='p1', frame_id='fp1', impulse_ns=1.0)
    rec('duplicate_receipt_no_double_charge',
        p1['budget_charged'] and pdup['duplicate'] and not pdup['budget_charged'] and lg2.budget_used == 1,
        f"budget={lg2.budget_used}")
    try:
        lg2.issue_probe(action_event_id='p1', frame_id='fp1', impulse_ns=1.1)
        rec('duplicate_id_changed_payload_conflict', False, 'no exception')
    except H.ActionConflictError:
        rec('duplicate_id_changed_payload_conflict', True, 'ActionConflictError')

    lg3 = H.SessionLedger(session_id='s-new', max_probes=3)
    lg3.record_regular(action_event_id='r1', frame_id='fr1', impulse_ns=0.7)
    lg3.consume(action_event_id='r1', step_idx=0, frame=_frame('fr1', phase='regular', ts=1.0),
                obs=_obs('fr1', y=0.31))
    lg3.record_regular(action_event_id='r2', frame_id='fr2', impulse_ns=0.7)
    h2, _ = lg3.consume(action_event_id='r2', step_idx=1, frame=_frame('fr2', phase='regular', ts=2.0),
                        obs=_obs('fr2', y=0.32))
    rec('new_action_id_same_impulse_recorded',
        h2 is not None and [h.impulse_ns for h in lg3.history] == [0.7, 0.7],
        f"history={len(lg3.history)}")
    try:
        lg3.issue_probe(action_event_id='pX', frame_id='fX', impulse_ns=1.0, session_id='other')
        rec('cross_session_rejected', False, 'no exception')
    except H.SessionExpiredError:
        rec('cross_session_rejected', True, 'SessionExpiredError')
    try:
        lg3.consume(action_event_id='pX', step_idx=2, frame=_frame('fX'), obs=_obs('fX'))
        rec('unknown_action_rejected', False, 'no exception')
    except H.ReceiptError:
        rec('unknown_action_rejected', True, 'ReceiptError')

    # zero budget: probe rejected; execute and regular accepted
    lgz = H.SessionLedger(session_id='s-zero', max_probes=0)
    try:
        lgz.issue_probe(action_event_id='p1', frame_id='f1', impulse_ns=1.0)
        rec('zero_budget_probe_rejected', False, 'no exception')
    except H.BudgetExceededError:
        rec('zero_budget_probe_rejected', True, 'BudgetExceededError')
    ez = lgz.issue_execute(action_event_id='e1', frame_id='fe1', impulse_ns=1.0)
    rz = lgz.record_regular(action_event_id='r1', frame_id='fr1', impulse_ns=0.5)
    rec('zero_budget_execute_regular_allowed',
        ez['budget_charged'] is False and rz['budget_charged'] is False and lgz.budget_used == 0,
        'ok')

    # lock blocks probe and execute
    lgl = H.SessionLedger(session_id='s-lock', max_probes=2, lock_alarm=True)
    ok_lock = True
    try:
        lgl.issue_probe(action_event_id='p1', frame_id='f1', impulse_ns=1.0)
        ok_lock = False
    except H.LockRejectedError:
        pass
    try:
        lgl.issue_execute(action_event_id='e1', frame_id='f1', impulse_ns=1.0)
        ok_lock = False
    except H.LockRejectedError:
        pass
    rec('lock_blocks_probe_and_execute', ok_lock, 'probe+execute rejected')

    # terminal frame rules
    lgv = H.SessionLedger(session_id='s-video', max_probes=1)
    try:
        lgv.resolve_terminal_frames([])
        rec('empty_frames_rejected', False, 'no exception')
    except H.ReceiptError:
        rec('empty_frames_rejected', True, 'ReceiptError')
    fm1, fm2, fm3 = _frame('v1', ts=1.0), _frame('v2', ts=2.0), _frame('v3', ts=3.0)
    try:
        lgv.resolve_terminal_frames([(fm1, _obs('v1')), (fm1, _obs('v1'))])
        rec('duplicate_timestamp_rejected', False, 'no exception')
    except H.ReceiptError:
        rec('duplicate_timestamp_rejected', True, 'ReceiptError')
    fm, obs = lgv.resolve_terminal_frames([(fm1, _obs('v1', y=0.10)), (fm2, _obs('v2', y=0.20)),
                                           (fm3, _obs('v3', y=0.30))])
    rec('moving_video_terminal_minus_last', fm.frame_id == 'v3' and abs(obs.y_hat_m - 0.30) < 1e-12,
        f"frame={fm.frame_id} y={obs.y_hat_m}")
    # invalid terminal must not substitute earlier valid frame
    fm4 = _frame('v4', ts=4.0)
    fm5 = _frame('v5', ts=5.0)
    fmr, obsr = lgv.resolve_terminal_frames(
        [(fm4, _obs('v4', y=0.30)), (fm5, _obs('v5', y=None, valid=False, reason='occluded'))])
    rec('invalid_terminal_no_fallback', fmr.frame_id == 'v5' and obsr.valid is False, obsr.reason)
    # identical copies cannot shrink sigma
    fma, fmb = _frame('sa', ts=1.0), _frame('sb', ts=2.0)
    _, obsf = lgv.resolve_terminal_frames([(fma, _obs('sa', y=0.33, sigma=0.01)),
                                           (fmb, _obs('sb', y=0.33, sigma=0.01))])
    rec('duplicate_frames_no_sigma_gain', abs(obsf.sigma_cv_m - 0.01) < 1e-12, obsf.sigma_cv_m)

    # malformed readings rejected before any state mutation
    lgb = H.SessionLedger(session_id='s-bad', max_probes=2)
    lgb.issue_probe(action_event_id='p1', frame_id='fb1', impulse_ns=1.0)
    bad_cases = {
        'nonfinite_y_rejected_before_float': _obs('fb1', y=float('nan'), valid=True),
        'invalid_sigma_rejected_before_float': _obs('fb1', y=0.3, valid=True, sigma=0.0),
        'negative_sigma_rejected_before_float': _obs('fb1', y=0.3, valid=True, sigma=-0.1),
        'missing_y_rejected_before_float': _obs('fb1', y=None, valid=True),
    }
    for cid, bad in bad_cases.items():
        ok = False
        try:
            lgb.consume(action_event_id='p1', step_idx=0, frame=_frame('fb1'), obs=bad)
        except H.InvalidReadingError:
            ok = (len(lgb.history) == 0 and 'p1' not in lgb.consumed)
        rec(cid, ok, 'InvalidReadingError, no partial state')

    # real dev3 CV single frame localization
    frames_dir = R_DIR / 'bridge' / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    ws = H.CVFrameWorkspace(frames_dir, seed=0)
    fm_cv = ws.render(x_cam_m=0.35, frame_id='q3_norm')
    fm_cv2, obs_cv = ws.localize_frame(fm_cv)
    rec('real_cv_single_frame_localize',
        bool(obs_cv.valid) and obs_cv.sigma_cv_m > 0 and abs(obs_cv.y_hat_m - 0.35) < 0.05,
        f"y={obs_cv.y_hat_m:.4f} sigma={obs_cv.sigma_cv_m:.4f}")
    occ = ws.render(x_cam_m=None, occluded=True, frame_id='q3_occ')
    _, obs_occ = ws.localize_frame(occ)
    rec('real_cv_occluded_invalid', bool(obs_occ.valid) is False, obs_occ.reason)

    # three-method wrapper and reversed candidate alignment
    inner = H.AnalyticThreeMethodModel()
    model = H.ThreeMethodOnlyModel(inner)
    blocked = 0
    for attr in ('predict_world', 'sample_posterior', 'p05', 'hidden_truth', 'update_belief'):
        try:
            getattr(model, attr)
        except AttributeError:
            blocked += 1
    rec('three_method_only_wrapper', blocked == 5, f'blocked={blocked}/5')
    task = H.TaskSpec(task_id='t', mass_kg=1.0, mu_base=0.25, goal_cam_m=0.5, tol_m=0.02,
                      deadline_s=1.4, wall_m=None)
    ok_rev, p1, _ = H.reversed_candidate_check(model, [], task, [0.2, 0.5, 0.9])
    rec('reversed_candidates_aligned', ok_rev and len(p1) == 3, p1)

    # write receipt matrix
    out_csv = R_DIR / 'bridge' / 'receipt_matrix.csv'
    with open(out_csv, 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['case_id', 'passed', 'detail'])
        wr.writeheader()
        for c in checks:
            wr.writerow(c)
    n_pass = sum(c['passed'] for c in checks)
    # handoff trace (public only)
    trace = {'schema': 'q3-bridge-trace-v1', 'created_at_utc': utc_now(),
             'isolation_level': 'logical_only_not_physical_blind',
             'events': [
                 {'event': 'execute_terminal', 'action_event_id': 'ex1', 'frame_id': 'fx1',
                  'produces_history_step': False, 'valid_terminal': True},
                 {'event': 'probe_duplicate', 'action_event_id': 'p1', 'budget_charged': False},
                 {'event': 'invalid_terminal', 'action_event_id': 'v5', 'fallback_used': False},
             ],
             'cv_frame': {'frame_id': fm_cv.frame_id, 'localized_y_m': obs_cv.y_hat_m,
                          'sigma_cv_m': obs_cv.sigma_cv_m, 'valid': obs_cv.valid}}
    hp = R_DIR / 'handoff' / 'dev3' / 'public_trace.json'
    if hp.exists():
        hp.unlink()
    write_json(hp, trace)
    dev2 = {'schema': 'q3-dev2-model-capability-v1', 'created_at_utc': utc_now(),
            'real_dev2_neural_model': {'provided': False,
                                       'status': 'not_provided_pending_dev2_handoff'},
            'three_method_contract': ['predict_observation', 'predict_task_outcome',
                                       'feasible_action_probs'],
            'wrapper': 'bridge.harness.ThreeMethodOnlyModel',
            'local_backend': 'analytic stand-in only; no neural claim',
            'independent_recheck': {'status': 'self_check_only_awaiting_dev2',
                                    'note': 'dev2 has not independently recomputed Q3 results'}}
    dp = R_DIR / 'handoff' / 'dev2' / 'model_capability.json'
    if dp.exists():
        dp.unlink()
    write_json(dp, dev2)
    md = ['# Q3 插件与真实 CV 状态', '',
          f'- 检查项：{n_pass}/{len(checks)} 通过（`bridge/receipt_matrix.csv`）。',
          '- 执行动作的合法终帧只进入隔离评分端 `execute_outputs`，不生成 `HistoryStep`；终帧无效不回退到历史有效帧。',
          '- 多帧视频：运动轨迹只取终帧（0.10/0.20/0.30 m 例输出 0.30 m）；只有静止窗口允许融合且 sigma 取个体最大值，复制帧不能凭空提高精度。',
          '- 缺失/非有限读数/sigma≤0 在状态变更与浮点转换前拒收。',
          '- 真实开发 3 CV：仓库内固定副本 `vendor/dev3`（来源 Q2 vendor ← 统一分支 49db50e）；仅离线单帧，不是实时三维/闭环联调。',
          '- 开发 2 真实神经模型：未提供（`handoff/dev2/model_capability.json`，未验证）；仅解析替身与三方法包装器；未签任何真实联调通过。',
          '- 本 Q3 的独立复核：自检（self_check_only_awaiting_dev2），缺开发 2 复核人记录。',
          '', '| case_id | passed | detail |', '|---|---|---|']
    for c in checks:
        md.append(f"| {c['case_id']} | {c['passed']} | {str(c['detail']).replace('|', '/')[:100]} |")
    write_text(R_DIR / 'reports' / 'plugin_status.md', '\n'.join(md) + '\n')
    print(f'bridge checks {n_pass}/{len(checks)} passed')
    if n_pass != len(checks):
        for c in checks:
            if not c['passed']:
                print(' FAIL', c['case_id'], c['detail'])
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)
    run_checks(force=args.force)


if __name__ == '__main__':
    main()
