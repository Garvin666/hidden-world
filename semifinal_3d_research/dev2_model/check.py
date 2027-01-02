"""Replay public integration inputs and check alignment on a fitted backend."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from contracts.interface_v1 import (HistoryStep, ProbeAction, TaskSpec,
                                    validate_feasible_probs, validate_prediction)
from .simulation import AXIS


def check(model):
    path = Path(__file__).resolve().parents[1] / "integration/examples.json"
    sample = json.loads(path.read_text(encoding="utf-8"))["world_model"]
    h = [HistoryStep(**r) for r in sample["history"]]
    p = ProbeAction(**sample["probe"])
    task = TaskSpec(**sample["task"])
    js = sample["candidate_impulses_ns"]
    obs = model.predict_observation(h, p)
    outcome, trajectory = model.predict_task_outcome(h, task, 3.2)
    validate_prediction(obs)
    validate_prediction(outcome)
    if trajectory is not None:
        raise ValueError("Unexpected trajectory")
    changed = model.predict_observation([replace(h[0], y_obs_m=-.26)], p)
    if changed == obs:
        raise ValueError("Prediction ignores changed history")
    results = {}
    for t in (task, replace(task, wall_m=None, goal_cam_m=.60, tol_m=.06)):
        def score(axis):
            probs = model.feasible_action_probs(h, t, axis)
            validate_feasible_probs(probs, len(axis))
            return np.asarray(probs)
        small = score(js)
        np.testing.assert_allclose(small, score(js[::-1])[::-1], atol=1e-6)
        full = score(AXIS)
        idx = list(np.random.default_rng(4).permutation(121)) + [4, 4]
        np.testing.assert_allclose(full[idx], score([AXIS[i] for i in idx]), atol=1e-6)
        split = np.r_[score(AXIS[:60]), score(AXIS[60:])]
        np.testing.assert_allclose(full, split, atol=1e-5)
        dist, _ = model.predict_task_outcome(h, t, js[2])
        if (t.wall_m is None and dist.hit_wall_prob != 0) or (
                t.wall_m is not None and small[2] > dist.hit_wall_prob + 1e-5):
            raise ValueError("Inconsistent contact and success")
        results["wall" if t.wall_m else "free"] = small.tolist()
    return dict(model_id=model.model_id, observation=asdict(obs), changed=asdict(changed),
                outcome=asdict(outcome), probabilities=results)
