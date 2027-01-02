"""Private potential observations for T2a. The planner is given only a callback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from dev2_model.simulation import PROBES, r1, r3
from .cases import ENGINES, digest, load_design, new_worlds, perturb, read_rows, save, save_rows
from .engine import Track, calibration


def counterfactuals(data):
    w, public = data
    p = w.params
    rng = np.random.default_rng([w.seed, 2])
    # Burn the same jitter, bad-reading and Gaussian variates as the two regular shots.
    for _ in range(2):
        rng.normal()
        r1.observe(0., p, rng)
    track = Track(p, r3.M0, p["mu"], None)
    row = dict(i=public["i"], r3=[], mujoco=[])
    for slot, original in enumerate((1, 4)):
        actual = [perturb(a.impulse_ns, p, deepcopy(rng)) for a in PROBES]
        positions, _ = track.shoot(actual, 2.5)
        xs = [r3.simulate_slide_signed_240hz(p, r3.M0, p["mu"], a.impulse_ns, None, 2.5,
                                           deepcopy(rng))[0] for a in PROBES]
        # Even zero purchases the slot. Use the same camera error for each alternative.
        rng.normal()
        for en, values in zip(ENGINES, (xs, positions)):
            observed = [float(r1.observe(float(x), p, deepcopy(rng))) for x in values]
            if abs(observed[original]-public[en][2+slot]["y_obs_m"]) > 1e-10:
                raise ValueError("Counterfactual noise disagrees with T1")
            row[en].append(observed)
        r1.observe(0., p, rng)
    return row


def generate(source, folder, workers=2):
    d = load_design(source)
    pool = new_worlds(d["seed"], d["size"])
    if [w.key for w in pool] != d["worlds"]:
        raise ValueError("Unexpected T1 world parameters")
    calibration()
    with ThreadPoolExecutor(workers) as executor:
        inputs = zip(pool, read_rows(source/"public.jsonl"), strict=True)
        save_rows(folder/"private.jsonl", executor.map(counterfactuals, inputs))
    save(folder/"probe-inputs.json", dict(source=digest(source/"inputs.json"),
                                          private=digest(folder/"private.jsonl"),
                                          code=digest(Path(__file__))))
    print(len(pool), "worlds with matched observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    generate(a.source, a.folder, a.workers)
