"""Synthetic checks for the independent T4 reconstruction, including tamper cases."""
from copy import deepcopy
import unittest

import numpy as np

from . import verify_t4 as audit


def sample(kind="wall", engine="mujoco", i=2):
    goal, tol, j = audit.TASKS[kind]
    count = 32 if i % 6 in (2, 5) else 1
    path = [t/60*.4 for t in range(85)]
    # Positive and negative offsets, to test the entire trace rather than only endpoint.
    traces = [[path[t]+(.03 if (q+t) % 2 else -.01) for t in range(3, 85, 3)] for q in range(count)]
    trials = [dict(idx=-1, j=j, x=[p[-1] for p in traces], contact=[kind == "wall"]*count)]
    inputs = []
    for m, mode in enumerate(audit.METHODS):
        a = m+5
        probs = [0.]*121
        probs[a] = probs[a+60] = .8-.05*m
        dist = dict(p05_m=path[-1]-.02, p95_m=path[-1]+.02, std_m=.02, mean_m=path[-1],
                    hit_wall_prob=float(kind == "wall"))
        roll = dict(times_s=[t/60 for t in range(85)], x_mean_m=path.copy(),
                    x_std_m=[0.]+[.02]*84, hit_wall_prob=dist["hit_wall_prob"])
        inputs.append(dict(mode=mode, probs=probs, idx=a, p=probs[a], end=dist,
                           trajectory=roll, anchor=j, fallback=False))
        # Every attempt lands inside the target. Half the wall attempts never touched it.
        trials.append(dict(idx=a, j=.6+4.9*a/120, x=[goal]*count,
                           contact=[bool(kind == "wall" and q % 2) for q in range(count)]))
    return dict(i=i, kind=kind, engine=engine, trials=trials, goal=goal, tol=tol,
                group=audit.GROUPS[i % 6], trajectories=traces), inputs


def synthetic_contrasts(n):
    records = []
    for i in range(n):
        for e in audit.ENGINES:
            for k in audit.TASKS:
                for m, name in enumerate(audit.METHODS):
                    row = dict(i=i, engine=e, kind=k, mode=name)
                    for j, field in enumerate(audit.CONTRASTS):
                        row[field] = ((i*m+j) % 7)/16
                    records.append(row)
    # Independent, raw-index implementation matching the specified resampling order.
    rng = np.random.default_rng(70419)
    idx = np.column_stack([rng.choice(np.arange(j, n, 6), size=(5000, n//6)) for j in range(6)])
    pairs = []
    for e in audit.ENGINES:
        for m, name in enumerate(audit.METHODS[1:], 1):
            row = dict(engine=e, reference=name)
            for j, field in enumerate(audit.CONTRASTS):
                delta = (j-(np.arange(n)*m+j) % 7)/16
                row[field] = dict(delta=float(delta.mean()), worlds=n,
                                  ci95=np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist(),
                                  improved=int(sum(delta > 0)), worse=int(sum(delta < 0)))
            pairs.append(row)
    return records, pairs


class T4IndependentCheck(unittest.TestCase):
    def test_mean_error_and_wall_condition(self):
        r, items = sample()
        rows, shots, count = audit.score_task(r, items, .46)
        self.assertEqual((shots, count), (160, 32))
        result = rows[0]
        self.assertAlmostEqual(result["path_mae"], .02)
        self.assertAlmostEqual(result["path_cover"], .5)
        self.assertAlmostEqual(result["mae"], .02)
        self.assertAlmostEqual(result["interval_cover"], .5)
        self.assertEqual(result["hit"], .5)
        self.assertAlmostEqual(result["brier"], (.8**2+.2**2)/2)
        self.assertAlmostEqual(result["net"], -.1)
        self.assertEqual(result["hc_error"], .5)
        self.assertEqual(rows[1]["hc_error"], 0.)

    def test_free_and_single_deterministic_execution(self):
        r, items = sample(kind="free", i=0)
        scored, shots, count = audit.score_task(r, items, .60)
        self.assertEqual((shots, count), (5, 1))
        self.assertEqual(scored[0]["hit"], 1.)
        r["trials"][1]["contact"][0] = True
        with self.assertRaisesRegex(ValueError, "execution"):
            audit.score_task(r, items, .60)

    def test_only_comparable_clock_points_count(self):
        r, items = sample()
        initial = audit.score_task(r, items, .46)[0][0]["path_mae"]
        items[0]["trajectory"]["x_mean_m"][4] += .4
        self.assertAlmostEqual(audit.score_task(r, items, .46)[0][0]["path_mae"], initial)
        items[0]["trajectory"]["x_mean_m"][3] += .4
        self.assertGreater(audit.score_task(r, items, .46)[0][0]["path_mae"], initial)
        items[0]["trajectory"]["times_s"][4] = .067
        with self.assertRaisesRegex(ValueError, "prediction frames"):
            audit.score_task(r, items, .46)

    def test_bad_trial_or_prediction_rejected(self):
        row, pred = sample()
        for failure in ("trajectory endpoint", "actual endpoint", "physical path", "argmax",
                        "impulse", "execution", "physical task", "action coverage"):
            a, b = deepcopy(row), deepcopy(pred)
            with self.subTest(failure=failure):
                if failure == "trajectory endpoint":
                    b[0]["end"]["std_m"] += .03
                elif failure == "actual endpoint":
                    a["trials"][0]["x"][0] += .01
                elif failure == "physical path":
                    a["trajectories"][3][1] = float("nan")
                elif failure == "argmax":
                    b[0]["probs"][0] = b[0]["p"]
                elif failure == "impulse":
                    a["trials"][3]["j"] += .02
                elif failure == "execution":
                    a["trials"][3]["contact"].pop()
                elif failure == "physical task":
                    a["goal"] += .1
                else:
                    a["trials"].pop()
                with self.assertRaisesRegex(ValueError, failure):
                    audit.score_task(a, b, .46)

    def test_ledger_and_denominator(self):
        r, items = sample()
        scored = audit.score_task(r, items, .46)[0]
        ledger = deepcopy(scored)
        audit.compare_ledger(scored, ledger)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.compare_ledger(scored, ledger+ledger[:1])
        ledger[0]["hit"] = .6
        with self.assertRaisesRegex(ValueError, "hit"):
            audit.compare_ledger(scored, ledger)
        probes = [dict(engine="r3", mode="target", n=0, mae=.1, coverage=.75, width=.2)]
        summary = [dict(**probes[0], observations=1)]
        tags = ("engine", "mode", "n")
        self.assertEqual(audit.compare_table(probes, summary, tags, sensor=True), 4)
        summary[0]["observations"] = 2
        with self.assertRaisesRegex(ValueError, "observations"):
            audit.compare_table(probes, summary, tags, sensor=True)

    def test_stratified_paired_bands(self):
        scored, pairs = synthetic_contrasts(18)
        ledger = audit.index(scored, audit.KEY)
        self.assertEqual(audit.compare_intervals(scored, ledger, pairs, 18), 24)
        pairs[-1]["path_mae"]["ci95"][0] += .04
        with self.assertRaisesRegex(ValueError, "paired interval"):
            audit.compare_intervals(scored, ledger, pairs, 18)

    def test_physical_goal_independent_of_camera_and_complete_probes(self):
        goals = audit.goals_for(621906, 0)
        tasks = {k: dict(goal_cam_m=goals[k]+.25, wall_m=.9 if k == "wall" else None,
                         mass_kg=1.05, mu_base=.24, deadline_s=1.4, tol_m=audit.TASKS[k][1])
                 for k in audit.TASKS}
        history = [dict(phase="regular" if j < 2 else "probe", step_idx=j,
                        impulse_ns=v, wall_m=.55 if j < 2 else None, y_obs_m=.1*j,
                        sigma_obs_m=.045) for j, v in enumerate([3.3, 3.3, -1.5660459763365826,
                                                                1.9180067778816632])]
        public = [dict(i=0, tasks=tasks, r3=history, mujoco=history)]
        predictions, trials = [], []
        dist = dict(p05_m=.01, p95_m=.3, mean_m=.2, std_m=.1, hit_wall_prob=0.)
        for e in audit.ENGINES:
            actions = {}
            for k in audit.TASKS:
                row, actions[k] = sample(k, e, 0)
                row["goal"] = goals[k]
                trials.append(row)
            predictions.append(dict(i=0, engine=e, actions=actions,
                                     upcoming={m: [dist, dist] for m in audit.METHODS}))
        scores, probes, total, anchors = audit.rebuild(public, predictions, trials, 1, 621906)
        self.assertEqual((len(scores), len(probes), total, anchors), (16, 16, 20, 4))
        self.assertAlmostEqual(probes[0]["mae"], 0.)
        self.assertAlmostEqual(probes[1]["mae"], .1)
        with self.assertRaisesRegex(ValueError, "missing trials"):
            audit.rebuild(public, predictions, trials[:-1], 1, 621906)
        trials[0]["goal"] = tasks["wall"]["goal_cam_m"]
        with self.assertRaisesRegex(ValueError, "physical task"):
            audit.rebuild(public, predictions, trials, 1, 621906)
        predictions[0]["upcoming"]["neural"].pop()
        with self.assertRaisesRegex(ValueError, "probe count"):
            audit.rebuild(public, predictions, trials, 1, 621906)


if __name__ == "__main__":
    unittest.main()
