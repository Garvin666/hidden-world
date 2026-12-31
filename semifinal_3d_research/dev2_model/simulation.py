"""Development-only R3 simulator with the integration card's probe menu."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from contracts.interface_v1 import HistoryStep, ProbeAction, TaskSpec
from world3d_02.semifinal_bench_r3 import benchmark_r3 as r3

r1 = r3.R1
AXIS = tuple(map(float, r1.IMPULSES))
PROBES = tuple(ProbeAction(str(i), math.copysign(math.sqrt(2*r3.MU0*r3.G*abs(x)), x), x)
               for i, x in enumerate((0., -.50, .35, .55, .75)))
GROUPS = ("P1_friction", "P2_cam_shift", "P3_compound", "P4_cancel_tilt",
          "P5_wall_wear", "P6_extreme")
SPLITS = ("train", "validation", "calibration", "test")


@dataclass(frozen=True)
class World:
    key: str
    group: str
    seed: int
    params: dict

    def task(self, wall, shift=0.):
        goal = (r1.GOAL if wall else r3.P7_GOAL) + shift
        task = TaskSpec("public", r1.TASK_M, r1.TASK_MU,
                        self.params["bias"] + self.params["scale"] * goal,
                        r1.TOL if wall else r3.P7_TOL, r1.TERM_TIME,
                        r1.TERM_WALL if wall else None)
        return task, goal

    def execute(self, task, goal, j):
        # Common random numbers for all candidate actions in this world.
        x, _, contact = r1.simulate_slide_240hz(
            self.params, task.mass_kg, task.mu_base, j, task.wall_m,
            task.deadline_s, np.random.default_rng([self.seed, 1]))
        hit = abs(x-goal) <= task.tol_m and (task.wall_m is None or contact)
        return float(x), bool(contact), bool(hit)

    def readings(self, probes):
        rng = np.random.default_rng([self.seed, 2])
        steps = []
        actions = [(r3.J0, r3.L0)] * 2 + [(p.impulse_ns, None) for p in probes]
        for i, (j, wall) in enumerate(actions):
            x, _, _ = r3.simulate_slide_signed_240hz(
                self.params, r3.M0, self.params["mu"], j, wall, 2.5, rng)
            y = r1.observe(x, self.params, rng)
            steps.append(HistoryStep(i, "regular" if i < 2 else "probe", j, wall,
                                     float(y), r3.SIG_MODEL))
        return tuple(steps)


def split_worlds(seed=31012, train=512, validation=25, calibration=24, test=24):
    sizes = (train, validation, calibration, test)
    if min(sizes) < 1:
        raise ValueError("Each split requires at least one world")
    seen, splits = set(), {}
    for index, (name, n) in enumerate(zip(SPLITS, sizes)):
        worlds = []
        for i in range(n):
            group = GROUPS[i % len(GROUPS)]
            # Stable P0 is one fixed parameter tuple. Reserve it for validation.
            if name == "validation" and i == n-1:
                group = "P0_stable"
            s = int(np.random.SeedSequence([seed, index, i]).generate_state(1, np.uint64)[0])
            params = r3.sample_world_r3(group, np.random.default_rng(s))
            key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
            if key in seen:
                raise ValueError("Duplicate physical parameters across world manifest")
            seen.add(key)
            worlds.append(World(key, group, s, params))
        splits[name] = worlds
    return splits


def manifest(splits):
    return {
        "sources": {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                    for m in (r1, r3)},
        "worlds": {k: [w.key for w in ws] for k, ws in splits.items()},
    }
