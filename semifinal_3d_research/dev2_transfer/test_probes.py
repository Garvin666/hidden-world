"""T2a tests. Includes a decision conflict and a useless but informative probe."""
from types import SimpleNamespace
import unittest

import numpy as np
from contracts.interface_v1 import HistoryStep
from .matched import paired_mixture
from .bank import build
from .cases import new_worlds, public_row, tasks, train_split
from .probe_decisions import Reader, decisions
from .probe_inputs import counterfactuals
from .probes import (COST, POLICIES, Belief, Planner, goal_weights, information_gain,
                     likelihood, measurement, normalize, value_gain)


class PolicyTests(unittest.TestCase):
    def test_information_need_not_change_action(self):
        w = np.array([.5, .5])
        y = np.eye(2)
        self.assertAlmostEqual(information_gain(w, y), np.log(2))
        self.assertAlmostEqual(value_gain(w, np.ones((2, 1)), y), 0.)
        self.assertAlmostEqual(value_gain(w, np.eye(2), y), .5)
        self.assertEqual(value_gain(w, np.eye(2), np.full((2, 2), .5)), 0.)

    def test_same_budget_mixture(self):
        samples = np.array([[0, 1], [1, 1], [0, 0]])
        none, two = np.array([1., 0.]), np.array([1., 1.])
        # Testing only the second world succeeds on both; randomly testing half
        # succeeds in expectation on 75 percent of worlds.
        r = paired_mixture(two, np.array([0., 2.]), none, two, 2, samples)
        self.assertEqual(r["use_probability"], .5)
        self.assertEqual(r["delta"], .25)
        self.assertIsNone(paired_mixture(two, np.array([1., 2.]), none, two, 1, samples))

    def test_stop_when_all_agree_and_when_not_worth_cost(self):
        agent = Planner.__new__(Planner)
        agent.channels = [np.eye(2)]*5
        for weights, payoff in (([.5, .5], np.ones((2, 2))), ([.99, .01], np.eye(2))):
            b = Belief(np.array(weights), np.array(weights), payoff, False)
            d = agent.decide(b, "voi2", lambda *_: self.fail("Not worth a probe"))
            self.assertEqual((d["n"], d["idx"]), (0, 0))
            self.assertLessEqual(d["declined_gain"], 0)

    def test_one_valuable_probe_resolves_conflict(self):
        agent = Planner.__new__(Planner)
        agent.channels = [np.full((2, 2), .5), np.eye(2)]
        agent.ref = SimpleNamespace(camera=np.array([[[0.], [0.], [-1.]], [[0.], [0.], [1.]]]),
                                    sigma=np.array([.05, .05]), bad=np.zeros(2))
        w = np.full(2, .5)
        seen = []
        def buy(slot, j):
            seen.append((slot, j))
            return 1.
        d = agent.decide(Belief(w, w, np.eye(2), False), "voi2", buy)
        self.assertEqual(seen, [(0, 1)])
        self.assertEqual((d["n"], d["idx"]), (1, 1))
        self.assertAlmostEqual(d["steps"][0]["net_gain"], 1-COST)
        self.assertLess(d["declined_gain"], 0.)

    def test_reader_does_not_offer_future_or_repeated_probes(self):
        r = Reader({"r3": [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]]}, "r3")
        with self.assertRaises(ValueError):
            r(1, 1)
        self.assertEqual(r(0, 0), 10)
        with self.assertRaises(ValueError):
            r(1, 0)
        self.assertEqual(r(1, 4), 24)
        with self.assertRaises(ValueError):
            r(2, 2)

    def test_out_of_support_is_explicit(self):
        ref = SimpleNamespace(bias=np.array([-.23, .0]), scale=np.ones(2))
        t = SimpleNamespace(wall_m=None, goal_cam_m=.288)
        p, _, fallback = goal_weights(ref, t)
        self.assertTrue(fallback)
        self.assertAlmostEqual(p.sum(), 1.)
        t.goal_cam_m = .55
        self.assertFalse(goal_weights(ref, t)[2])
        with self.assertRaises(ValueError):
            normalize(np.zeros(2))

    def test_glitch_density_and_bins(self):
        ref = SimpleNamespace(camera=np.zeros((2, 1, 3)), sigma=np.array([.045, .065]),
                              bad=np.array([0., .1]))
        grid = np.linspace(-1., 1., 401)
        pdf = measurement(ref, 0, grid)
        cdf = measurement(ref, 0, grid, True)
        np.testing.assert_allclose(np.trapezoid(pdf, grid), np.ones(2), atol=1e-8)
        np.testing.assert_allclose(cdf[:, 200], [.5, .5])
        self.assertGreater(likelihood(ref, 0, .25)[1], likelihood(ref, 0, .25)[0])
        np.testing.assert_allclose(pdf[:, ::-1], pdf, atol=1e-8)

    def test_small_reference_and_real_counterfactuals(self):
        ref, calls = build(train_split()["train"][:6], quantiles=3)
        self.assertEqual(calls, (4+2*3)*(6+2*121))
        agent = Planner(ref)
        for matrix in agent.channels:
            np.testing.assert_allclose(matrix.sum(axis=1), 1.)
        w = new_worlds(62010, 6)[2]
        data = public_row((0, w))
        private = counterfactuals((w, data))
        d = list(decisions(data, private, agent, (3, 4)))
        self.assertEqual(len(d), len(POLICIES)*4)
        for row in d:
            self.assertLessEqual(row["n"], 2)
            self.assertGreaterEqual(row["p"], 0)
            self.assertLessEqual(row["p"], 1)
            if row["mode"] == "fixed2":
                self.assertEqual([s["probe"] for s in row["steps"]], [1, 4])
                np.testing.assert_allclose([s["y"] for s in row["steps"]],
                                           [h["y_obs_m"] for h in data[row["engine"]][2:]])
        # No accidental use of the two held-back fixed observations.
        for engine in ("r3", "mujoco"):
            data[engine][2]["y_obs_m"] = 12345.
        self.assertEqual(d, list(decisions(data, private, agent, (3, 4))))
