"""Optional Q6 integration check. Requires Dev 1's bridge on PYTHONPATH.

Synthetic public inputs only. Never uses vendor snapshots, logs, training, scoring
or blind data. Does not modify the Q6 ledger outside this local test session.
"""
from dataclasses import replace
import math

from contracts.interface_v1 import CVObservation, FrameMeta, ProbeAction, TaskSpec
from .rollout_model import AXIS, J_PROBE
from .team import KIT, from_ledger, load_model, verified_bundle


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_q6():
    from bridge.harness import (SessionLedger, ThreeMethodOnlyModel,
                                load_dev2_model_artifact, reversed_candidate_check)

    require(load_dev2_model_artifact([KIT]) == verified_bundle(), "Q6 model discovery")
    # The synthetic regular-action fixture explicitly specifies a 0.55 m wall.
    fixture_wall = .55
    ledger = SessionLedger(session_id="t4-demo", max_probes=2, cv_includes_sensor_noise=False)
    for i, y in enumerate((.112, .141, -.512, .720)):
        fid = f"frame-{i}"
        aid = f"action-{i}"
        phase = "regular" if i < 2 else "probe"
        if phase == "regular":
            ledger.record_regular(action_event_id=aid, frame_id=fid, impulse_ns=3.3)
        else:
            k = (1, 4)[i-2]
            ledger.issue_probe(action_event_id=aid, frame_id=fid, impulse_ns=J_PROBE[k],
                               wall_m=None, probe_id=str(k))
        frame = FrameMeta(fid, phase, i+1.)
        obs = CVObservation(fid, y, .018, True)
        step, _ = ledger.consume(action_event_id=aid, step_idx=i, frame=frame, obs=obs)
        duplicate, _ = ledger.consume(action_event_id=aid, step_idx=i, frame=frame, obs=obs)
        require(step is not None and duplicate is None, "Expected one step per action")
    require((ledger.budget_used, len(ledger.history)) == (2, 4), "Budget or deduplication")
    original = tuple(ledger.history)
    history = from_ledger(ledger.history, regular_wall_m=fixture_wall)
    require(original == tuple(ledger.history), "Ledger mutation")
    require(math.isclose(history[0].sigma_obs_m, math.hypot(.018, ledger.sigma_phys_m)),
            "Combined measurement noise must be counted once")
    t = TaskSpec("q17", 1.05, .24, .46, .085, 1.4, .9)
    for method in ("neural", "likelihood"):
        model = ThreeMethodOnlyModel(load_model(method=method))
        # Ask for the next reading using the prefix before the first probe.
        pred = model.predict_observation(history[:2], ProbeAction("1", J_PROBE[1], -.50))
        require(math.isfinite(pred.mean_m), "Probe forecast")
        for task in (t, replace(t, wall_m=None, goal_cam_m=.60, tol_m=.06)):
            ok, scores, _ = reversed_candidate_check(model, history, task, AXIS)
            require(ok and len(scores) == 121, "Candidate ordering")
            end, path = model.predict_task_outcome(history, task, AXIS[scores.index(max(scores))])
            require(len(path.times_s) == 85 and path.times_s[-1] == task.deadline_s
                    and end.mean_m == path.x_mean_m[-1], "Terminal frame")
        print("OK", model.model_id, "Q6 wrapper, 2+2 history, 121 candidates, wall + free, 85 frames")

    missing = SessionLedger(session_id="t4-missing", max_probes=1)
    missing.issue_probe(action_event_id="lost", frame_id="occluded", impulse_ns=J_PROBE[1])
    step, _ = missing.consume(action_event_id="lost", step_idx=0, frame=FrameMeta("occluded", "probe", 1.),
                              obs=CVObservation("occluded", None, .018, False, reason="occluded"))
    require(step is None and not missing.history and missing.budget_used == 1, "Invalid frame accounting")
    print("OK Q6 receipts: duplicates ignored, missing frame charged once with no observation")


if __name__ == "__main__":
    check_q6()
