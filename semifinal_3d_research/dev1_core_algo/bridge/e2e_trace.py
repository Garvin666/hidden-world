"""Q6/03: end-to-end sanitized integration trace for the Jan-2 joint session.

Chain: Dev3 OverheadCVFrontend (real renderer+localizer) -> SessionLedger (budget/receipt/
lock rules) -> ThreeMethodOnlyModel(AnalyticModel from dev2 820f26a) -> argmax decision on
feasible_action_probs -> isolated execute terminal -> decision log.

Produces R6/handoff/dev3/e2e_trace.json (no seeds, no truth, no private paths).
Run: python -B -X utf8 -m bridge.e2e_trace
"""
import json
import sys
from pathlib import Path

from common_r import R_DIR, utc_now, write_json

sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research'))
sys.path.insert(0, str(R_DIR / 'vendor' / 'dev2'))
sys.path.insert(0, str(R_DIR))

from bridge.harness import (  # noqa: E402
    SessionLedger, ThreeMethodOnlyModel, FrameMismatchError,
)
from contracts.interface_v1 import FrameMeta, ProbeAction, TaskSpec  # noqa: E402
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.overhead_renderer import DEFAULT_CAL  # noqa: E402
from dev2_model.physics import AnalyticModel  # noqa: E402


def main(argv=None):
    import tempfile
    base = Path(tempfile.mkdtemp(prefix='hwe2e-'))
    ws = OverheadCVFrontend(cal=DEFAULT_CAL, base_sigma_m=0.004, base_dir=base)
    led = SessionLedger(session_id='sess-e2e-q6', max_probes=3)  # occluded probe still charges at issue (no refund by contract)
    model = ThreeMethodOnlyModel(AnalyticModel())
    events = []
    goal, tol = 0.46, 0.05
    task = TaskSpec(task_id='B', mass_kg=1.0, mu_base=0.25, goal_cam_m=goal,
                    tol_m=tol, deadline_s=1.4, wall_m=None)
    axis = [round(0.6 + i * 4.9 / 120, 6) for i in range(121)]

    def render_consume(aid, fid, ts, phase, x_cam, occluded=False):
        from cv_pipeline.overhead_renderer import render_overhead_frame, save_bgr_image
        img = render_overhead_frame(x_cam_m=x_cam, occluded=occluded, seed=hash(fid) % 2**31,
                                    cal=DEFAULT_CAL)
        rel = Path(base) / f'{fid}.png'
        save_bgr_image(rel, img)
        fm = FrameMeta(frame_id=fid, phase=phase, timestamp_s=ts, camera_id='overhead_0',
                       image_path=str(rel), width_px=DEFAULT_CAL.width_px,
                       height_px=DEFAULT_CAL.height_px)
        obs = ws.localize(fm)
        if phase == 'probe':
            led.issue_probe(action_event_id=aid, frame_id=fid, impulse_ns=1.0)
        elif phase == 'execute':
            led.issue_execute(action_event_id=aid, frame_id=fid, impulse_ns=axis[-1])
        hs, ev = led.consume(action_event_id=aid, step_idx=len(led.history), frame=fm, obs=obs)
        events.append({'event': ev['event'], 'action_event_id': aid, 'frame_id': fid,
                       'produces_history_step': ev['produces_history_step'],
                       'valid': bool(obs.valid) if phase != 'execute' else None,
                       'y_localized': (float(obs.y_hat_m) if obs.valid and phase != 'execute' else None)})
        return hs

    # P1: valid probe observation (puck at 0.30)
    render_consume('p1', 'e2e_f1', 1.0, 'probe', 0.30)
    # P2: occluded frame -> no history step, no refund
    render_consume('p2', 'e2e_f2', 2.0, 'probe', None, occluded=True)
    # P3: recovered frame (puck drifted to 0.55) -> history resumes
    render_consume('p3', 'e2e_f3', 3.0, 'probe', 0.55)
    # D: decision via the wrapped dev2 analytic model on frozen history
    history = led.history
    probe = ProbeAction(probe_id='unused', impulse_ns=0.0, target_x_m=0.0)
    probs = model.feasible_action_probs(history, task, axis)
    best = int(max(range(len(axis)), key=lambda i: (probs[i], -i)))
    events.append({'event': 'decision', 'policy_id': 'dev2_analytic_argmax',
                   'impulse_ns': axis[best], 'max_feas_prob': float(probs[best])})
    # X: execute terminal -> isolated execute_outputs, never history
    led.issue_execute(action_event_id='x1', frame_id='e2e_fx', impulse_ns=axis[best])
    ts = 4.0
    from cv_pipeline.overhead_renderer import render_overhead_frame, save_bgr_image
    img = render_overhead_frame(x_cam_m=0.46, seed=99, cal=DEFAULT_CAL)
    rel = Path(base) / 'e2e_fx.png'
    save_bgr_image(rel, img)
    fm = FrameMeta(frame_id='e2e_fx', phase='execute', timestamp_s=ts, camera_id='overhead_0',
                   image_path=str(rel), width_px=DEFAULT_CAL.width_px,
                   height_px=DEFAULT_CAL.height_px)
    obs = ws.localize(fm)
    hs, ev = led.consume(action_event_id='x1', step_idx=len(led.history), frame=fm, obs=obs)
    events.append({'event': ev['event'], 'action_event_id': 'x1',
                   'produces_history_step': ev['produces_history_step'],
                   'valid_terminal': bool(obs.valid)})
    trace = {
        'schema': 'q6-e2e-trace-v1', 'generated_at_utc': utc_now(),
        'chain': 'OverheadCVFrontend -> SessionLedger -> ThreeMethodOnlyModel(dev2 AnalyticModel) -> decision',
        'axis': 'linspace(0.6, 5.5, 121) (team-wide)',
        'history_len': len(led.history),
        'budget_used': led.budget_used,
        'execute_outputs_len': len(led.execute_outputs),
        'blind_assertion': {'history': 2, 'budget': 3, 'execute_rows': 1},
        'events': events,
        'sanitized': True,
    }
    ok = (trace['history_len'] == 2 and trace['budget_used'] == 3
          and trace['execute_outputs_len'] == 1)
    trace['passed'] = bool(ok)
    write_json(R_DIR / 'handoff' / 'dev3' / 'e2e_trace.json', trace, overwrite=True)
    print('e2e trace passed =', trace['passed'],
          '| history', trace['history_len'], '| budget', trace['budget_used'],
          '| execute_outputs', trace['execute_outputs_len'])
    return 0 if trace['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
