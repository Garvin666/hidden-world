"""Only the environment and the offline verifier import this module."""
import hashlib
import json

import numpy as np

from dev2_model.simulation import GROUPS, World, r1, r3
from dev2_transfer.cases import perturb, tasks


def make_world(seed, kind):
    # Sample a fresh P1-P6 world. Keep group choice independent of the policy.
    group = str(np.random.default_rng([seed, 3]).choice(GROUPS))
    params = r3.sample_world_r3(group, np.random.default_rng(seed))
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    world = World(key, group, seed, params)
    task, goal = tasks(world)[kind]
    return world, task, float(goal)


def _slide(engine, world, mass, mu, j, wall, deadline, rng):
    if engine == "r3":
        x, _, touched = r3.simulate_slide_signed_240hz(
            world.params, mass, mu, j, wall, deadline, rng)
        return float(x), bool(touched)
    if engine == "mujoco":
        # Optional dependency. No fallback to R3 for a failed physical execution.
        from dev2_transfer.engine import Track
        track = Track(world.params, mass, mu, wall)
        x, touched = track.shoot([perturb(j, world.params, rng)], deadline)
        return float(x[0]), bool(touched[0])
    raise ValueError("Unknown engine")


def measure(engine, world, slot, j, wall):
    # Reconstruct the short T2a per-slot noise stream. Retrying never advances it.
    rng = np.random.default_rng([world.seed, 2])
    for _ in range(slot):
        rng.normal()
        r1.observe(0., world.params, rng)
    x, _ = _slide(engine, world, r3.M0, world.params["mu"], j, wall, 2.5, rng)
    if j == 0.:
        rng.normal()  # Static calibration consumes a slot, including its jitter draw.
    return r1.observe(x, world.params, rng)


def shoot(engine, world, task, j):
    rng = np.random.default_rng([world.seed, 1])
    if engine == "r3":
        x, _, contact = r1.simulate_slide_240hz(
            world.params, task.mass_kg, task.mu_base, j, task.wall_m, task.deadline_s, rng)
        return float(x), bool(contact)
    return _slide(engine, world, task.mass_kg, task.mu_base, j, task.wall_m,
                  task.deadline_s, rng)
