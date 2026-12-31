"""Seal T4 public-only predictions before any held-out execution is generated."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
from contracts.interface_v1 import (HistoryStep, TaskSpec, RolloutResult,
    validate_feasible_probs, validate_prediction)
from dev2_model import physics
from . import rollout_model, train_rollout
from .rollout_model import AXIS, TIMES, METHODS, TrajectoryModel
from .cases import ENGINES, KINDS, PROBE_PLAN, digest, load_design, new_worlds, read_rows, save, save_rows

ALL_METHODS = (*METHODS, "analytic")
FIXED = {"wall": 3.2, "free": 1.7}


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(source, folder):
    d = load_design(source)
    plan = load(folder/"train-plan.json")
    fitted = load(folder/"model.json")
    if (plan["runtime"] != digest(Path(rollout_model.__file__)) or
            plan["train"] != digest(Path(train_rollout.__file__)) or
            plan["plan"] != digest(Path(__file__).with_name("T4.md")) or
            fitted["plan"] != digest(folder/"train-plan.json") or
            fitted["model"] != digest(folder/"model.npz")):
        raise ValueError("Changed physical model, training code or T4 plan")
    if d["seed"] != 621906 or d["size"] != 384:
        raise ValueError("Wrong T4 split")
    other = {w.key for seed in (621903, 621904, 621905) for w in new_worlds(seed, d["size"])}
    if len(other.union(d["worlds"])) != 4*d["size"]:
        raise ValueError("Overlapping T4 cases")
    for file in ("dev2_model/physics.py", "dev2_transfer/engine.py", "dev2_transfer/cases.py"):
        if d["files"][file] != digest(Path(__file__).parent.parent/file):
            raise ValueError("Changed T4 input code")
    return d


def analytic_path(model, history, task, j):
    """Apply the original analytic equations to every time, validating the endpoint."""
    dist, _ = model.predict_task_outcome(history, task, j)
    w = physics._posterior(history)
    pos = np.asarray([physics._forward([j], task.mass_kg, task.mu_base, task.wall_m, t)[0][0]
                      for t in TIMES])
    x = pos @ w
    sd = np.sqrt(((pos-x[:, None])**2) @ w)
    return dist, RolloutResult(TIMES, tuple(map(float, x)), tuple(map(float, sd)), dist.hit_wall_prob)


def validate_path(dist, path):
    validate_prediction(dist)
    x, s = np.asarray(path.x_mean_m), np.asarray(path.x_std_m)
    if (tuple(path.times_s) != TIMES or len(x) != 85 or len(s) != 85 or
            not np.isfinite([x, s]).all() or s.min() < 0 or x[0] != 0. or s[0] != 0. or
            abs(x[-1]-dist.mean_m) > 1e-9 or abs(s[-1]-dist.std_m) > 1e-9 or
            path.hit_wall_prob != dist.hit_wall_prob):
        raise ValueError("Trajectory does not match the endpoint distribution")


def public_prediction(model, method, history, task, fixed):
    scores = model.feasible_action_probs(history, task, AXIS)
    validate_feasible_probs(scores, len(AXIS))
    idx = int(np.argmax(scores))
    if method == "analytic":
        end, roll = analytic_path(model, history, task, fixed)
        fallback = False
    else:
        end, roll = model.predict_task_outcome(history, task, fixed)
        fallback = model.belief(history, task).fallback
    validate_path(end, roll)
    return dict(mode=method, idx=idx, p=scores[idx], probs=scores, anchor=fixed,
                end=asdict(end), trajectory=asdict(roll), fallback=fallback)


def run(source, folder):
    d = check(source, folder)
    models = {m: TrajectoryModel(folder/"model.npz", m) for m in METHODS}
    models["analytic"] = physics.AnalyticModel()
    def predictions():
        count = 0
        for row in read_rows(source/"public.jsonl"):
            if row["i"] != count:
                raise ValueError("Inconsistent world order")
            for engine in ENGINES:
                history = tuple(HistoryStep(**h) for h in row[engine])
                upcoming = {}
                for label, model in models.items():
                    # Each probe is predicted before its measurement is revealed.
                    upcoming[label] = [asdict(model.predict_observation(history[:2+k], probe))
                                       for k, probe in enumerate(PROBE_PLAN)]
                choices = {}
                for kind in KINDS:
                    task = TaskSpec(**row["tasks"][kind])
                    choices[kind] = [public_prediction(model, name, history, task, FIXED[kind])
                                     for name, model in models.items()]
                yield dict(i=count, engine=engine, upcoming=upcoming, actions=choices)
            count += 1
            if count % 32 == 0:
                print("T4 public decisions", count, "/", d["size"], flush=True)
        if count != d["size"]:
            raise ValueError("Missing worlds")
    save_rows(folder/"predictions.jsonl", predictions())
    save(folder/"prediction-seal.json", dict(source=digest(source/"inputs.json"),
        model=digest(folder/"model.json"), code=digest(Path(__file__)),
        records=digest(folder/"predictions.jsonl")))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    run(args.source, args.folder)
