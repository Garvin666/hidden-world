"""Sensitivity only. Replay T5 actions at 4 kHz on the original time grid."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from .cases import digest, perturb, read_rows, save, save_rows, tasks
from .engine import HZ, Track, calibration
from .execute import action, jitter_seeds
from .t4_predict import load
from .t5_trials import forecasts


def trial(job):
    record, w = job
    k = record["kind"]
    task, goal = tasks(w)[k]
    if record["goal"] != goal or task.tol_m != record["tol"] or record["group"] != w.group:
        raise ValueError("Bad original trial")
    seeds = jitter_seeds(w)
    hz = 2*HZ
    sim = Track(w.params, task.mass_kg, task.mu_base, task.wall_m, hz)
    frame = None
    results = []
    for t in record["trials"]:
        if t["j"] != action(k, t["idx"]):
            raise ValueError("Bad T5 action")
        js = [perturb(t["j"], w.params, np.random.default_rng(seed)) for seed in seeds]
        states, touch = sim.trajectories(js, task.deadline_s)
        if t["idx"] == -1:
            frame = states[:, hz//20-1::hz//20, 1].tolist()
        results.append(dict(idx=t["idx"], j=t["j"], x=states[:, -1, 1].tolist(),
                            contact=touch.any(axis=1).tolist()))
    if frame is None or len(frame[0]) != 28:
        raise ValueError("Missing sensitivity trajectory")
    return {**record, "trials":results, "trajectories":frame}


def run(root, workers):
    folder = root/"T5"
    worlds, records, _ = forecasts(root)
    seal = load(folder/"trials-seal.json")
    if (seal["trials"] != digest(folder/"trials.jsonl") or
            seal["predictions"] != digest(folder/"forecast-seal.json")):
        raise ValueError("Modified T5 trials")
    old = list(read_rows(folder/"trials.jsonl"))
    expected = {key for key, r in records.items() if r["neural"]["supported"]}
    if len(old) != len(expected) or {(t["i"], t["kind"]) for t in old} != expected:
        raise ValueError("Partial original execution")
    calibration()
    def rerun():
        with ThreadPoolExecutor(workers) as pool:
            for i, new in enumerate(pool.map(trial, [(r, worlds[r["i"]]) for r in old]), 1):
                if i % 64 == 0:
                    print("T5 double", i, "/", len(old), flush=True)
                yield new
    save_rows(folder/"double_hz.jsonl", rerun())
    save(folder/"double_hz-seal.json", dict(base=digest(folder/"trials-seal.json"),
            hz=HZ*2, trials=digest(folder/"double_hz.jsonl"), code=digest(Path(__file__)),
            plan=digest(Path(__file__).with_name("T5_NUMERICS.md"))))


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("--workers", type=int, default=4)
    opt = args.parse_args()
    run(opt.root, opt.workers)
