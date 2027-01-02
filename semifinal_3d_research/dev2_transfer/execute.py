"""Rejoin sealed choices with fresh physical executions. No feedback to inference."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from contracts.interface_v1 import validate_feasible_probs
from dev2_model.simulation import AXIS, r1
from .cases import (ENGINES, KINDS, METHODS, digest, load_design, new_worlds, perturb,
                    read_rows, save, save_rows, tasks)
from .engine import HZ, Track, calibration


def decisions(folder, modes=METHODS):
    design = load_design(folder)
    for mode in modes:
        path = folder/mode
        seal = json.loads((path/"complete.json").read_text())
        expected = {f"{i:05d}.jsonl" for i in range(0, design["size"], 16)}
        if set(seal) != expected | {"run.json"}:
            raise ValueError(f"Incomplete shards in {mode}")
        run = json.loads((path/"run.json").read_text())
        if run["mode"] != mode or run["input_sha"] != digest(folder/"inputs.json"):
            raise ValueError("Mismatched inputs")
        if any(digest(path/name) != h for name, h in seal.items()):
            raise ValueError(f"Changed predictions in {mode}")
        todo = {(i, en, k, n) for i in range(design["size"]) for en in ENGINES
                for k in KINDS for n in range(1 if mode == "fixed" else 3)}
        for name in sorted(expected):
            for row in read_rows(path/name):
                key = tuple(row[f] for f in ("i", "engine", "kind", "n"))
                if key not in todo:
                    raise ValueError(f"Unexpected or repeated decision {key}")
                todo.remove(key)
                if mode == "fixed":
                    if row["idx"] != run["fixed"][row["kind"]]["idx"]:
                        raise ValueError("Changed constant action")
                else:
                    scores = row.pop("probs")
                    validate_feasible_probs(scores, len(AXIS))
                    if row["idx"] != int(np.argmax(scores)) or row["p"] != max(scores):
                        raise ValueError("Selected action disagrees with predictions")
                yield dict(mode=mode, **row)
        if todo:
            raise ValueError(f"Missing {len(todo)} decisions")


def jitter_seeds(w):
    count = 32 if w.params["jit"] else 1
    return [[w.seed, 1, i] for i in range(count)]


def shot_list(w, task, js, engine, hz=HZ):
    seeds = jitter_seeds(w)
    if engine == "r3":
        for j in js:
            values = [r1.simulate_slide_240hz(w.params, task.mass_kg, task.mu_base, j, task.wall_m,
                                             task.deadline_s, np.random.default_rng(seed))
                      for seed in seeds]
            yield [float(x) for x, _, _ in values], [bool(c) for _, _, c in values]
    elif engine == "mujoco":
        track = Track(w.params, task.mass_kg, task.mu_base, task.wall_m, hz)
        for j in js:
            actual = [perturb(j, w.params, np.random.default_rng(seed)) for seed in seeds]
            x, contact = track.shoot(actual, task.deadline_s)
            yield x.tolist(), contact.tolist()
    else:
        raise ValueError("Unknown physical engine")


def action(kind, idx):
    if idx == -1:
        return 3.2 if kind == "wall" else 1.7
    if not 0 <= idx < len(AXIS):
        raise ValueError("Bad index")
    return AXIS[idx]


def trial_row(job, hz=HZ):
    i, w, engine, kind, indices = job
    task, goal = tasks(w)[kind]
    js = [action(kind, a) for a in indices]
    shots = shot_list(w, task, js, engine, hz)
    trials = [dict(idx=idx, j=j, x=x, contact=c)
              for idx, j, (x, c) in zip(indices, js, shots, strict=True)]
    return dict(i=i, engine=engine, kind=kind, group=w.group, goal=goal, tol=task.tol_m,
                trials=trials)


def execute(folder, workers=4, sensitivity=False):
    design = load_design(folder)
    worlds = new_worlds(design["seed"], design["size"])
    if [w.key for w in worlds] != design["worlds"]:
        raise ValueError("World generator changed")
    root = Path(__file__).parent
    for source in ("engine.py", "cases.py", "PROTOCOL.md"):
        if design["files"]["dev2_transfer/"+source] != digest(root/source):
            raise ValueError(f"Source changed since observations: {source}")
    name = "double_hz" if sensitivity else "trials"
    hashes = {mode: digest(folder/mode/"complete.json") for mode in METHODS}
    chosen = defaultdict(set)
    for row in decisions(folder):
        if sensitivity and (row["engine"] != "mujoco" or
                            (row["mode"], row["n"]) not in
                            {("residual", 0), ("residual", 2), ("analytic", 2)}):
            continue
        chosen[row["i"], row["kind"]].add(row["idx"])
    # Paired crossover: both engines also score the other engine's choices.
    engines = ("mujoco",) if sensitivity else ENGINES
    jobs = [(i, w, e, k, sorted(chosen[i, k] | (set() if sensitivity else {-1})))
            for i, w in enumerate(worlds) for e in engines for k in KINDS]
    calibration()
    def records():
        with ThreadPoolExecutor(workers) as pool:
            fn = partial(trial_row, hz=HZ*2 if sensitivity else HZ)
            for num, result in enumerate(pool.map(fn, jobs), 1):
                if num % 64 == 0:
                    print(name, num, "/", len(jobs), flush=True)
                yield result
    save_rows(folder/(name+".jsonl"), records())
    save(folder/(name+"-seal.json"), dict(predictions=hashes, code=digest(Path(__file__)),
                                           trials=digest(folder/(name+".jsonl"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    execute(args.folder, args.workers, args.sensitivity)
