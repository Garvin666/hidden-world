"""An explicitly retrospective diagnostic on the V1 development example."""
import argparse
import json
from pathlib import Path

import numpy as np

from dev2_model.simulation import AXIS, manifest, r1
from .cases import save, train_split
from .engine import HZ, Track


def describe(x, contact, goal, tol):
    hit = (np.abs(x-goal) <= tol) & contact
    return dict(hits=int(hit.sum()), rate=float(hit.mean()), q05_50_95=np.quantile(
        x, [.05, .5, .95]).tolist(), contacts=int(contact.sum()))


def replay(legacy, count=10000):
    split = train_split()
    if json.loads((legacy/"manifest.json").read_text()) != manifest(split):
        raise ValueError("Unexpected historical simulator or world split")
    w = split["validation"][8]
    task, goal = w.task(True)
    track = Track(w.params, task.mass_kg, task.mu_base, task.wall_m)
    out = dict(seed=91825, trials=count, case=8, goal=goal, tol=task.tol_m, models={})
    for mode in ("analytic", "residual"):
        rows = json.loads((legacy/f"{mode}-rows.json").read_text())
        both = [r for r in rows if r["probes"] == 2]
        test, = [r for r in both if r["world_index"] == 8 and r["wall"]]
        if len(both) != 71:
            raise ValueError("Expected 71 V1 tasks")
        out["post_hoc"] = dict(n=len(both), wall_j=AXIS[67], free_j=AXIS[20],
                               hits=sum(r["labels"][67 if r["wall"] else 20] for r in both))
        j = test["action"]
        x, contact, hit = w.execute(task, goal, j)
        if (x, contact, hit) != (test["selected_x"], test["selected_contact"], test["hit"]):
            raise ValueError("V1 action did not replay")
        v1_noise = np.random.default_rng([w.seed, 1]).normal()
        actual = j*(1+.01*w.params["jit"]*v1_noise)
        trajectory, touch = track.trajectories([actual], task.deadline_s)
        # Keep a regular, lightweight trace, including launch and the impact peak.
        s = trajectory[0]
        times = np.unique(np.r_[np.arange(9, len(s), 10), s[:, 1].argmax(), len(s)-1])
        trace = [[0., 0.]] + s[times, :2].tolist()
        rng = np.random.default_rng(out["seed"])
        noise = rng.normal(size=count)
        js = np.maximum(.2, j*(1+.01*w.params["jit"]*noise))
        rng = np.random.default_rng(out["seed"])
        trials = [r1.simulate_slide_240hz(w.params, task.mass_kg, task.mu_base, j,
                                         task.wall_m, task.deadline_s, rng) for _ in range(count)]
        rx = np.array([r[0] for r in trials])
        rc = np.array([r[2] for r in trials])
        results = [track.shoot(js[i:i+32], task.deadline_s) for i in range(0, count, 32)]
        mx, mc = (np.concatenate(v) for v in zip(*results))
        stats = dict(command=j, p=test["p"], actual=actual, r3_x=x, mujoco_x=s[-1, 1],
                     contact=bool(touch.any()), trajectory=trace,
                     r3=describe(rx, rc, goal, task.tol_m),
                     mujoco=describe(mx, mc, goal, task.tol_m),
                     paired_mae_m=float(np.abs(rx-mx).mean()),
                     hist_edges=np.linspace(0, .9, 91).tolist())
        for name, values in (("r3", rx), ("mujoco", mx)):
            stats[name]["hist_counts"] = np.histogram(values, stats["hist_edges"])[0].tolist()
        out["models"][mode] = stats
        print(mode, x, s[-1, 1], stats["r3"]["rate"], stats["mujoco"]["rate"], flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("legacy", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    save(args.output, replay(args.legacy))
