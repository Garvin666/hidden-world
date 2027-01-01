"""Offline verification for the evaluator. Never imported by the public API."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import warnings

import numpy as np

from dev2_model import scoring
from contracts.interface_v1 import CVObservation
from dev2_model.simulation import r1, r3
from dev2_transfer.cases import perturb
from .api import HiddenWorldEnv
from .physics import make_world


def _load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data["schema"] != "hidden-world-episode-v1"
            or not re.fullmatch("[0-9a-f]{32}", data["episode_id"])
            or data["kind"] not in ("wall", "free")
            or type(data["seed"]) is not int or not 0 <= data["seed"] < 2**128):
        raise ValueError("Invalid environment archive")
    return data


def _verify(data):
    env = HiddenWorldEnv(**data["config"])
    token = data["episode_id"]
    ep = env._start(data["kind"], token, data["seed"])
    menu = {a.probe_id: a for a in ep.probe_menu}
    for row in data["receipts"][2:]:
        env.execute_probe(token, row["event_id"], menu[row["probe_id"]])
    if data["locked"]:
        env.lock_episode(token)
    saved = data["result"]
    if saved["executed"]:
        result = env.execute_and_score(token, saved["final_impulse_ns"],
                                       max_feas_prob=saved["max_feas_prob"])
    else:
        result = env.end_episode(token, saved["stop_reason"])
    rebuilt = env._session(token).archive()
    # A temporary file or localization failure cannot be reproduced reliably.
    # Account for the shot, validate the *entire* missing-frame shape, never
    # retroactively give the policy pixels, and explicitly report the limitation.
    lost = []
    if data["config"]["observation"] == "cv":
        for row, replayed in zip(data["receipts"], rebuilt["receipts"]):
            reason = row["observation"]["reason"]
            if re.fullmatch(r"cv_failure:[A-Za-z_]\w*", reason):
                replayed["observation"] = asdict(CVObservation(
                    replayed["frame"]["frame_id"], None, r3.SIG_MODEL, False,
                    confidence=0., reason=reason))
                lost.append(replayed["step_idx"])
    # JSON value comparison also rejects bool/int substitutions.
    expected = json.dumps(data, sort_keys=True, allow_nan=False)
    actual = json.dumps(rebuilt, sort_keys=True, allow_nan=False)
    if expected != actual:
        raise ValueError("Replay mismatch in configuration, receipts or terminal result")
    if lost:
        warnings.warn(f"Original CV failure not independently verifiable at steps {lost}; "
                      "retained missing readings for physical replay", RuntimeWarning)

    # Recompute from physical evidence, independently of the online reward function.
    count = len(data["receipts"]) - 2
    error, hit, hc_err = None, False, False
    if result.executed:
        goal = env._session(token).goal
        error = abs(result.x_end_m - goal)
        hit = (ep.task.wall_m is None or result.wall_contact) and error <= ep.task.tol_m
        if result.goal_true_m != goal:
            raise ValueError("Physical target mismatch")
        p = result.max_feas_prob
        hc_err = None if p is None else (p >= .8 and not hit)
    utility = int(hit) - int(result.executed and not hit) - .05 * count
    if (hit != result.hit or hc_err != result.hc_err or count != result.probes_used
            or error != result.error_m or ep.task.tol_m != result.tol_m
            or not math.isclose(utility, result.net_utility, abs_tol=1e-12)):
        raise ValueError("Independent scoring mismatch")
    return result


def verify(path):
    """Re-execute all physical events in order, including any recorded occlusions."""
    return _verify(_load(path))


def audit_policy(path, log):
    """Join a real Q6 decision log to the revealed physical evidence for scoring.audit."""
    data = _load(path)
    result = _verify(data)
    events = data["receipts"][2:]
    if data["config"]["budget"] not in (1, 2) or result.on_grid is False:
        raise ValueError("Q6 audit requires budget 1 or 2 and on-grid execution")
    steps = log["steps"]
    if (log["episode_id"] != data["episode_id"] or log["budget"] != data["config"]["budget"]
            or len(steps) != len(events) + 1 or steps[-1]["locked"] != data["locked"]
            or any(s["impulse_ns"] != r["impulse_ns"] for s, r in zip(steps, events))
            or (result.max_feas_prob is not None and
                steps[-1]["max_feas_prob"] != result.max_feas_prob)):
        raise ValueError("Decision trace does not match episode")
    task = data["task"]
    truth = dict(episode_id=data["episode_id"], group=data["group"],
                 world_id=data["world_id"], case_id=data["kind"], wall_m=task["wall_m"],
                 goal_m=result.goal_true_m, tol_m=task["tol_m"], contact=result.wall_contact,
                 x_end_m=result.x_end_m, final_impulse_ns=result.final_impulse_ns)
    report = scoring.audit([log], [truth], log["policy_id"])
    row = report["rows"][data["episode_id"]]
    if (report["protocol_violations"] or row["hit"] != result.hit
            or (result.hc_err is not None and row["hc_err"] != result.hc_err)
            or row["u_net"] != result.net_utility):
        raise ValueError("Decision protocol or independent score mismatch")
    return report


def trajectory(path):
    """Reconstruct the *committed* shot at 60 Hz only after checking the archive."""
    data = _load(path)
    result = _verify(data)
    if not result.executed:
        raise ValueError("No trajectory for an abstention")
    w, task, _ = make_world(data["seed"], data["kind"])
    times = np.arange(85) / 60.
    j = result.final_impulse_ns
    if data["config"]["engine"] == "r3":
        # Same jitter draw for every prefix, exactly four R3 steps per sample.
        positions = [0.]
        for t in times[1:]:
            x, _, _ = r1.simulate_slide_240hz(
                w.params, task.mass_kg, task.mu_base, j, task.wall_m,
                math.nextafter(float(t), 0.), np.random.default_rng([w.seed, 1]))
            positions.append(float(x))
    else:
        from dev2_transfer.engine import Track
        track = Track(w.params, task.mass_kg, task.mu_base, task.wall_m)
        actual = perturb(j, w.params, np.random.default_rng([w.seed, 1]))
        states, _ = track.trajectories([actual], task.deadline_s)
        values = np.r_[0., states[0, :, 1]]
        positions = np.interp(times, np.arange(len(values))/track.hz, values).tolist()
    if not math.isclose(positions[-1], result.x_end_m, abs_tol=1e-10):
        raise ValueError("Terminal frame does not match committed shot")
    return dict(times_s=times.tolist(), x_m=positions)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--trajectory", type=Path, help="Write post-reveal positions to a new JSON")
    parser.add_argument("--policy-log", type=Path, help="One Q6 scoring decision log object")
    args = parser.parse_args()
    print("Replay verified", verify(args.archive))
    if args.policy_log:
        report = audit_policy(args.archive, json.loads(args.policy_log.read_text(encoding="utf-8")))
        print("Policy audit", report["metrics"])
    if args.trajectory:
        trace = trajectory(args.archive)
        with args.trajectory.open("x", encoding="utf-8") as file:
            json.dump(trace, file, allow_nan=False)
