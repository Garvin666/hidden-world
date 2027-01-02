"""Create paired observations. Scoring-only parameters stay out of the public file."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import numpy as np
from contracts.interface_v1 import HistoryStep
from dev2_model.simulation import PROBES, manifest, r1, r3, split_worlds

SEED = 621903
N = 384
PROBE_PLAN = (PROBES[1], PROBES[4])
ENGINES = ("r3", "mujoco")
KINDS = ("wall", "free")
METHODS = ("analytic", "smooth", "fixed", "residual", "direct")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def save_rows(path, rows):
    tmp = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
    tmp.rename(path)


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def train_split():
    return split_worlds(seed=31013, validation=61)


def new_worlds(seed, size):
    if size <= 0 or size % 6:
        raise ValueError("Use a positive multiple of six worlds")
    pool = split_worlds(seed=seed, test=size)["test"]
    old = {w.key for split in (split_worlds(seed=31012), train_split())
           for worlds in split.values() for w in worlds}
    if any(w.key in old for w in pool):
        raise ValueError("Reused a V1 world")
    return pool


def perturb(j, params, rng):
    if j == 0:
        return 0.
    return math.copysign(max(.2, abs(j)*(1+params["jit"]*.01*rng.normal())), j)


def mj_readings(w, probes=PROBE_PLAN):
    from .engine import Track
    rng = np.random.default_rng([w.seed, 2])
    records = []
    for wall, commands in ((r3.L0, [r3.J0, r3.J0]), (None, [p.impulse_ns for p in probes])):
        if not commands:
            continue
        track = Track(w.params, r3.M0, w.params["mu"], wall)
        for j in commands:
            actual = perturb(j, w.params, rng)
            x, _ = track.shoot([actual], 2.5)
            y = r1.observe(x[0], w.params, rng)
            records.append(HistoryStep(len(records), "probe" if wall is None else "regular",
                                       j, wall, y, r3.SIG_MODEL))
    return tuple(records)


def tasks(w):
    shifts = np.random.default_rng([w.seed, 4]).uniform(-.08, .08, size=2)
    return {k: w.task(k == "wall", float(s)) for k, s in zip(KINDS, shifts)}


def public_row(iw):
    i, w = iw
    return dict(i=i, tasks={k: asdict(t) for k, (t, _) in tasks(w).items()},
                r3=[asdict(s) for s in w.readings(PROBE_PLAN)],
                mujoco=[asdict(s) for s in mj_readings(w)])


def create(folder, seed=SEED, size=N, workers=4):
    pool = new_worlds(seed, size)
    folder.mkdir(parents=True, exist_ok=False)
    base = Path(__file__).parent
    save(folder/"design.json", dict(
        protocol="T1", seed=seed, size=size, train=manifest(train_split()), python=sys.version.split()[0],
        versions={n: version(n) for n in ("mujoco", "numpy", "scipy", "torch", "tabicl")},
        files={str(p.relative_to(base.parent).as_posix()): digest(p)
               for p in sorted([base/"PROTOCOL.md", *base.glob("*.py"),
                                *base.parent.glob("dev2_model/*.py"), base.parent/"contracts/interface_v1.py"])},
        worlds=[w.key for w in pool]))
    with ProcessPoolExecutor(workers) as ex:
        save_rows(folder/"public.jsonl", ex.map(public_row, enumerate(pool), chunksize=4))
    save(folder/"inputs.json", {name: digest(folder/name) for name in ("public.jsonl", "design.json")})
    print(f"{size} paired worlds ready", flush=True)


def load_design(folder):
    hashes = json.loads((folder/"inputs.json").read_text())
    for name in ("public.jsonl", "design.json"):
        if digest(folder/name) != hashes[name]:
            raise ValueError(f"Changed {name}")
    return json.loads((folder/"design.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--size", type=int, default=N)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    create(args.folder, args.seed, args.size, args.workers)
