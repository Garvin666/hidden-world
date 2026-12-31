"""Synthetic six-world fixtures. No engine or inference required."""
import unittest

import numpy as np

from .audit import ENGINES, GROUPS, MODES, TASKS, compare, recompute


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.design = {"size": 6, "seed": 1, "worlds": list(range(6))}
        self.trials, self.decisions = [], []
        for i, group in enumerate(GROUPS):
            s = np.random.SeedSequence([1, 3, i]).generate_state(1, np.uint64)[0]
            shifts = np.random.default_rng([int(s), 4]).uniform(-.08, .08, 2)
            repeats = 32 if i in (2, 5) else 1
            for k, shift in zip(TASKS, shifts):
                base, tol, ref = TASKS[k]
                goal = float(base+shift)
                for e in ENGINES:
                    key = dict(i=i, engine=e, kind=k)
                    # All wall shots miss due to no contact. Half of noisy free shots miss.
                    xs = [goal + .2*(r % 2) for r in range(repeats)]
                    shots = [dict(idx=0, j=.6, x=xs, contact=[False]*repeats),
                             dict(idx=-1, j=ref, x=[.5]*repeats, contact=[False]*repeats)]
                    self.trials.append(dict(**key, goal=goal, group=group, tol=tol, trials=shots))
                    for mode, budgets in MODES.items():
                        p = None if mode == "fixed" else .8
                        ps = None if p is None else [.8, .8] + [0.]*119
                        pos = None if mode in ("smooth", "fixed") else {"mean_m": .4}
                        for n in budgets:
                            self.decisions.append((mode, dict(**key, n=n, idx=0, p=p, probs=ps, pos=pos)))

    def scores(self):
        return recompute(self.design, self.trials, self.decisions)

    def test_weighting_and_contact(self):
        scores = self.scores()
        r = scores["mujoco", "residual", 2]
        self.assertAlmostEqual(r["hit"], 5/12)
        self.assertAlmostEqual(r["net"], 2*5/12-1-.1)
        self.assertAlmostEqual(r["hc_error"], 7/12)
        self.assertEqual(r["hc_coverage"], 1.)
        self.assertAlmostEqual(r["brier"], .39)
        self.assertAlmostEqual(r["mae"], .1)
        self.assertIsNone(scores["r3", "fixed", 0]["hc_coverage"])
        self.trials[0]["trials"][0]["contact"][0] = True
        self.assertAlmostEqual(self.scores()["r3", "analytic", 1]["hit"], .5)

    def test_bad_truth(self):
        for field, bad in (("goal", .2), ("tol", .01), ("group", "P6_extreme")):
            old = self.trials[0][field]
            self.trials[0][field] = bad
            with self.assertRaisesRegex(ValueError, "physical task"):
                self.scores()
            self.trials[0][field] = old
        self.trials[-1]["trials"][0]["contact"].pop()
        with self.assertRaisesRegex(ValueError, "contact evidence"):
            self.scores()

    def test_decisions(self):
        self.decisions.append(self.decisions[0])
        with self.assertRaises(ValueError):
            self.scores()
        self.decisions.pop()
        self.decisions.pop()
        with self.assertRaisesRegex(ValueError, "decision coverage"):
            self.scores()

    def test_argmax_and_missing_trial(self):
        self.decisions[1][1]["probs"][1] = .9
        with self.assertRaisesRegex(ValueError, "argmax"):
            self.scores()
        self.trials.pop()
        with self.assertRaisesRegex(ValueError, "trial coverage"):
            self.scores()

    def test_published_summary(self):
        scores = self.scores()
        rows = [dict(engine=e, mode=m, n=n, **v) for (e, m, n), v in scores.items()]
        compare(scores, rows)
        for invalid in (rows[1:], rows+[rows[0]], rows[:-1]+[dict(rows[-1], hit=.6)]):
            with self.assertRaises(ValueError):
                compare(scores, invalid)
