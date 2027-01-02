"""T4 physical evaluation on new observations, after the prediction ledger is sealed."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np
from contracts.interface_v1 import PredictionDist, RolloutResult
from dev2_model.simulation import AXIS, r1
from .cases import ENGINES, KINDS, digest, new_worlds, perturb, read_rows, save, save_rows, tasks
from .engine import HZ, Track, calibration
from .execute import jitter_seeds, shot_list
from . import t4_predict
from .t4_predict import ALL_METHODS, FIXED, check, load, validate_path


def read_predictions(source, folder):
    d = check(source, folder)
    if load(folder/"prediction-seal.json") != dict(source=digest(source/"inputs.json"),
            model=digest(folder/"model.json"), code=digest(Path(t4_predict.__file__)),
            records=digest(folder/"predictions.jsonl")):
        raise ValueError("Inconsistent T4 decision record")
    pool = new_worlds(d["seed"], d["size"])
    if [w.key for w in pool] != d["worlds"]:
        raise ValueError("Incorrect T4 test split")
    rows = {}
    for row in read_rows(folder/"predictions.jsonl"):
        key = (row["i"], row["engine"])
        if key in rows or set(row["actions"]) != set(KINDS) or set(row["upcoming"]) != set(ALL_METHODS):
            raise ValueError("Duplicate or incomplete T4 input")
        for k in KINDS:
            items = row["actions"][k]
            if [r["mode"] for r in items] != list(ALL_METHODS):
                raise ValueError("Missing T4 method")
            for r in items:
                if (r["anchor"] != FIXED[k] or len(r["probs"]) != len(AXIS)
                        or not all(0 <= p <= 1 for p in r["probs"])
                        or r["idx"] != int(np.argmax(r["probs"])) or r["p"] != max(r["probs"])):
                    raise ValueError("Invalid T4 prediction")
                validate_path(PredictionDist(**r["end"]), RolloutResult(**r["trajectory"]))
        rows[key] = row
    if set(rows) != {(i, e) for i in range(d["size"]) for e in ENGINES}:
        raise ValueError("Incomplete T4 predictions")
    return pool, rows


def fixed_paths(w, task, engine, j):
    """28 exact sample times on a 20 Hz clock. Same impulse error for every prefix."""
    seeds = jitter_seeds(w)
    if engine == "mujoco":
        track = Track(w.params, task.mass_kg, task.mu_base, task.wall_m)
        js = [perturb(j, w.params, np.random.default_rng(seed)) for seed in seeds]
        states, flags = track.trajectories(js, task.deadline_s)
        return states[:, HZ//20-1::HZ//20, 1].copy(), flags.any(axis=1)
    if engine != "r3":
        raise ValueError("Unexpected T4 engine")
    traces, contacts = [], []
    for seed in seeds:
        # The scalar R3 simulator rounds deadline up to full 1/240 s steps.
        # nextafter avoids a spurious extra step from a float just above a boundary.
        positions = []
        for k in range(1, 29):
            t = math.nextafter(k/20, 0.) if k < 28 else task.deadline_s
            if math.ceil(t/(1/240)) != 12*k:
                raise ValueError("Non-integral R3 clock")
            x, _, touch = r1.simulate_slide_240hz(w.params, task.mass_kg, task.mu_base, j,
                                                  task.wall_m, t, np.random.default_rng(seed))
            positions.append(x)
        traces.append(positions)
        contacts.append(touch)
    return np.asarray(traces), np.asarray(contacts)


def trial(job):
    i, w, e, k, ids = job
    task, goal = tasks(w)[k]
    fixed = FIXED[k]
    trace, contact = fixed_paths(w, task, e, fixed)
    if trace.shape != (len(jitter_seeds(w)), 28) or not np.isfinite(trace).all():
        raise ValueError("Missing anchor times")
    trials = [dict(idx=-1, j=fixed, x=trace[:, -1].tolist(), contact=contact.tolist())]
    js = [AXIS[a] for a in ids]
    for a, j, (xs, cs) in zip(ids, js, shot_list(w, task, js, e), strict=True):
        trials.append(dict(idx=a, j=j, x=xs, contact=cs))
    return dict(i=i, group=w.group, engine=e, kind=k, goal=goal, tol=task.tol_m,
                trajectories=trace.tolist(), trials=trials)


def execute(source, folder, workers=3):
    pool, rows = read_predictions(source, folder)
    calibration()
    jobs = [(i, pool[i], e, k, sorted(set(v["idx"] for v in r["actions"][k])))
            for (i, e), r in rows.items() for k in KINDS]
    def output():
        with ThreadPoolExecutor(workers) as threads:
            for pos, t in enumerate(threads.map(trial, jobs), 1):
                if pos % 64 == 0:
                    print("T4 physical", pos, "/", len(jobs), flush=True)
                yield t
    save_rows(folder/"trials.jsonl", output())
    save(folder/"trials-seal.json", dict(predictions=digest(folder/"prediction-seal.json"),
                                         trials=digest(folder/"trials.jsonl"), code=digest(Path(__file__))))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    execute(args.source, args.folder, args.workers)
