"""Physical checks independent of policy outcomes, plus the old boundary case."""
import argparse
import json
from pathlib import Path

import numpy as np
from dev2_model.simulation import AXIS, r1, r3
from .engine import HZ, Track, calibration, dry_bounce, wall_damping


def stats(values):
    x = np.abs(values)
    return dict(n=len(x), mean=float(x.mean()), p95=float(np.quantile(x, .95)), max=float(x.max()))


def evaluate():
    grid, b = calibration()
    velocities = np.repeat([1., 1.5, 2., 3., 3.5, 4.], 7)
    phases = np.tile((np.arange(7)+.25)/7, 6)
    deviations = []
    for e in [.35, .46, .475, .505, .525, .565, .595, .615, .645, .65]:
        actual = dry_bounce(wall_damping(e), velocities, phases, mass=1.05)
        deviations.extend(actual-e)
    flat = r1.sample_world("P0_stable", None)
    free, wall, convergence, drift, hops = [], [], [], [], []
    errors = 0
    for theta in [-4., 0., 5.]:
        for mu in [.24, .35]:
            for barrier in [None, .9]:
                shots = ([-1.2, -.8, 0., .8, 1.2, 1.6] if barrier is None
                         else [1.5, 2.1, 2.7, 3., 3.2, 3.4, 3.6])
                for e in ([.65] if barrier is None else [.46, .555, .65]):
                    params = dict(flat, tilt=theta, e=e)
                    s, touch = Track(params, 1.05, mu, barrier).trajectories(shots, 1.4)
                    x = s[:, -1, 1]
                    hops.extend(s[:, :, 3].max(axis=1))
                    fine, contact = Track(params, 1.05, mu, barrier, 2*HZ).shoot(shots, 1.4)
                    convergence.extend(x-fine)
                    errors += int((contact != touch.any(axis=1)).sum())
                    for j, observed, touched in zip(shots, x, touch.any(axis=1)):
                        expected, hit = r3.forward_tilted_1d(
                            1.05, mu, theta*np.sign(j), e, abs(j), barrier, 1.4)
                        expected *= np.sign(j)
                        if not -.55 < expected < 1.25:
                            raise ValueError("Reference excludes track ends")
                        errors += int(hit != touched)
                        if not j:
                            drift.append(observed)
                        (wall if hit else free).append(observed-expected)
    edge = []
    for k in (66, 67):
        j = AXIS[k]
        r3_x = r1.simulate_slide_240hz(flat, 1.05, .24, j, .9, 1.4, np.random.default_rng(0))[0]
        exact = r1.forward_1d(1.05, .24, .65, j, .9, 1.4)[0]
        mj = Track(flat, 1.05, .24, .9).shoot([j], 1.4)[0][0]
        edge.append(dict(action=j, r3_x=r3_x, continuous_x=exact, mujoco_x=mj, lower=.375))
    report = dict(hz=HZ, dry_calibration=list(zip(grid.tolist(), b.tolist())),
                  dry_abs_e_error=stats(deviations), free_abs_m=stats(free),
                  rebound_abs_m=stats(wall), double_hz_abs_m=stats(convergence),
                  stationary_abs_m=stats(drift), max_lift_m=max(hops),
                  contact_disagreements=errors, edge=edge)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    result = evaluate()
    print(json.dumps(result, indent=2), flush=True)
    with parser.parse_args().out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
