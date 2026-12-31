"""Synthetic integration check. Does not import the evaluator, Torch or MuJoCo."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from contracts.interface_v1 import (HistoryStep, ProbeAction, TaskSpec, validate_feasible_probs,
                                    validate_prediction)
from .adapter import OutsideSupport, PublicWorldModel
from .rollout_model import AXIS


def _timing(call, n=20):
    values = []
    for _ in range(n):
        t = perf_counter()
        call()
        values.append(1000*(perf_counter()-t))
    return dict(samples=n, p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)))


def check(bundle, method, benchmark=False):
    sample = Path(__file__).parents[1]/"integration"/"examples.json"
    inputs = json.loads(sample.read_text(encoding="utf-8"))["world_model"]
    history = tuple(HistoryStep(**h) for h in inputs["history"])
    task = TaskSpec(**inputs["task"])
    probe = ProbeAction(**inputs["probe"])
    model = PublicWorldModel(bundle, method=method)
    obs = model.predict_observation(history, probe)
    changed = model.predict_observation([replace(history[0], y_obs_m=-.26)], probe)
    validate_prediction(obs)
    validate_prediction(changed)
    if abs(obs.mean_m-changed.mean_m) < 1e-6:
        raise ValueError("No response to new history")

    examples = {}
    for t in (task, replace(task, wall_m=None, goal_cam_m=.60, tol_m=.06)):
        def predict(js):
            result = model.feasible_action_probs(history, t, js)
            validate_feasible_probs(result, len(js))
            return np.asarray(result)
        small = predict(inputs["candidate_impulses_ns"])
        np.testing.assert_allclose(small, predict(inputs["reversed"]["candidate_impulses_ns"])[::-1],
                                   atol=1e-12, rtol=0)
        full = predict(AXIS)
        idx = list(np.random.default_rng(22).permutation(len(AXIS)))+[8, 8, 40, 40]
        np.testing.assert_allclose(full[idx], predict([AXIS[i] for i in idx]), atol=1e-12, rtol=0)
        np.testing.assert_allclose(full, np.r_[predict(AXIS[:60]), predict(AXIS[60:])],
                                   atol=1e-12, rtol=0)
        j = 3.2 if t.wall_m is not None else 1.7
        end, trajectory = model.predict_task_outcome(history, t, j)
        validate_prediction(end)
        tt, xx, ss = trajectory.times_s, trajectory.x_mean_m, trajectory.x_std_m
        if (not len(tt) == len(xx) == len(ss) == 85 or not np.isfinite([tt, xx, ss]).all()
                or not np.all(np.diff(tt) > 0) or tt[0] != 0 or tt[-1] != t.deadline_s or min(ss) < 0
                or (xx[0], ss[0]) != (0., 0.) or (xx[-1], ss[-1]) != (end.mean_m, end.std_m)
                or trajectory.hit_wall_prob != end.hit_wall_prob):
            raise ValueError("Bad rollout")
        q = float(predict([j])[0])
        if ((t.wall_m is None and end.hit_wall_prob != 0) or
                (t.wall_m is not None and q > end.hit_wall_prob+1e-10)):
            raise ValueError("Inconsistent contact")
        renamed = replace(t, task_id="no_hint")
        np.testing.assert_array_equal(model.feasible_action_probs(history, renamed, AXIS), full)
        example = dict(status=asdict(model.inspect(history, t)), end=asdict(end),
                       trajectory=asdict(trajectory), impulse_ns=j, hit_probability=q,
                       sample_scores=small.tolist(), selected_ns=AXIS[int(full.argmax())],
                       selected_p=float(full.max()))
        if benchmark:
            example["axis"] = _timing(lambda: predict(AXIS))
            example["cached_path"] = _timing(lambda: model.predict_task_outcome(history, t, j))
            times = []
            for val in np.linspace(2.601 if t.wall_m else 1.201, 4.109 if t.wall_m else 2.099, 20):
                t0 = perf_counter()
                model.predict_task_outcome(history, t, float(val))
                times.append((perf_counter()-t0)*1000)
            example["uncached_path"] = dict(samples=len(times),
                p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
        examples["wall" if t.wall_m else "free"] = example
    distant = replace(task, goal_cam_m=.87)
    unsupported = model.inspect(history, distant)
    if unsupported.goal_supported:
        raise ValueError("Extrapolation was not flagged")
    for call in (lambda: model.feasible_action_probs(history, distant, AXIS),
                 lambda: model.predict_task_outcome(history, distant, 3.2)):
        try:
            call()
        except OutsideSupport:
            pass
        else:
            raise ValueError("Extrapolation was not blocked")
    hetero = [replace(history[0], sigma_obs_m=.02),
              replace(history[0], step_idx=1, sigma_obs_m=.07, y_obs_m=.50)]
    return dict(model_id=model.model_id, observation=asdict(obs), changed=asdict(changed),
                examples=examples, outside_support=asdict(unsupported),
                unequal_sigma=asdict(model.inspect(hetero, task)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    rows = [check(args.bundle, m, args.benchmark) for m in ("neural", "likelihood")]
    for result in rows:
        print("OK", result["model_id"], "85 frames, 121 actions, wall + free, unsupported goal blocked")
        for k, v in result["examples"].items():
            print(k, "mean (m)", round(v["end"]["mean_m"], 5), "axis", v.get("axis", "ok"))
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(rows, f, allow_nan=False, indent=2)
