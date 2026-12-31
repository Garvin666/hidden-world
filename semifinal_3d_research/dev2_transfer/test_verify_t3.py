"""Tamper tests for independent T3 replay. All examples are synthetic."""
from copy import deepcopy
import unittest

import numpy as np

from .verify_t3 import (action, aggregates, CAL_FIELDS, compare_forecasts, compare_pair,
                        evaluate_tree, expected_policies, FIELDS, multiplicity, policy_metrics,
                        public_x)


def tiny_tree():
    return dict(roots=np.array([0]), dimension=np.array(1),
                feature=np.array([0, -2, -2]), threshold=np.array([.5, -2, -2]),
                children_left=np.array([1, -1, -1]), children_right=np.array([2, -1, -1]),
                value=np.array([[.5, .75], [0., .5], [1., 1.]]))


def prefix():
    return [dict(idx=15, p=.8, full=[.1, .65, .9], scalar=[.4, .5, .6]),
            dict(idx=27, p=.3, full=[.3, .2], scalar=[.5, .5]),
            dict(idx=16, p=.5, full=[.8], scalar=[.4])]


class IndependentReplay(unittest.TestCase):
    def test_trees_route_only_known_dimensions_and_check_all_labels(self):
        x = [[.1], [.5], [.6], [.9], [.8], [.3]]
        labels = np.array([[0., 0.], [0., 1.], [1., 1.], [1., 1.]])
        prediction, leaves = evaluate_tree(tiny_tree(), x, labels, min_leaf=2)
        self.assertEqual(leaves, 2)
        np.testing.assert_array_equal(prediction, [[1., 1.], [0., .5]])
        bad = tiny_tree()
        bad["value"][1, 1] = .6
        with self.assertRaisesRegex(ValueError, "leaf label"):
            evaluate_tree(bad, x, labels, min_leaf=2)
        with self.assertRaisesRegex(ValueError, "occupancy"):
            evaluate_tree(tiny_tree(), x, labels, min_leaf=3)
        with self.assertRaisesRegex(ValueError, "features"):
            evaluate_tree(tiny_tree(), np.tile(x, (1, 2)), labels, min_leaf=2)
        bad = tiny_tree()
        bad["children_right"][0] = 0
        with self.assertRaisesRegex(ValueError, "invalid branch"):
            evaluate_tree(bad, x, labels, min_leaf=2)

    def test_decisions_do_not_wait_for_unpurchased_information(self):
        p = prefix()
        a = expected_policies(p, False, "wall", {})
        self.assertEqual(a["early2"]["n"], 0)
        self.assertTrue(a["raw_half"]["execute"])
        self.assertTrue(a["full_high"]["execute"])
        self.assertFalse(a["full_consistent"]["execute"])
        self.assertEqual(a["task2"]["n"], 0)
        self.assertEqual(a["timed2"]["n"], 1)
        self.assertTrue(a["timed2"]["execute"])
        self.assertFalse(a["selective2"]["execute"])
        self.assertIsNone(a["selective2"]["idx"])
        self.assertEqual(a["selective2"]["n"], 1)
        p[2].update(p=.99, idx=111, full=[.01])
        b = expected_policies(p, False, "wall", {})
        for name in ("timed2", "selective2", "early2", "task2"):
            self.assertEqual(a[name], b[name])
        self.assertNotEqual(a["fixed2"], b["fixed2"])
        with self.assertRaisesRegex(ValueError, "prefix length"):
            public_x("wall", .4, [None]*4, [None])

    def test_tampered_forecasts_and_hidden_execution(self):
        p = prefix()
        rules = expected_policies(p, True, "free", {})
        entry = dict(prefix=deepcopy(p), policies=list(deepcopy(rules).values()))
        compare_forecasts(entry, rules, p)
        entry["prefix"][0]["full"][2] = .8
        with self.assertRaisesRegex(ValueError, "prefix forecast"):
            compare_forecasts(entry, rules, p)
        entry["prefix"] = p
        rejected = next(r for r in entry["policies"] if r["mode"] == "selective2")
        rejected["idx"] = 27
        with self.assertRaisesRegex(ValueError, "decision types"):
            compare_forecasts(entry, rules, p)

    def test_abstention_cost_and_denominators(self):
        no = dict(execute=False, n=2, p=.9, raw_p=.9)
        yes = dict(execute=True, n=1, p=.7, raw_p=.8)
        rows = np.array([policy_metrics(no, 1.), policy_metrics(yes, .25)])
        self.assertEqual(rows[0, 2], -.1)
        fields = aggregates(rows, FIELDS)
        self.assertEqual(fields["hit"], .125)
        self.assertEqual(fields["conditional"], .25)
        self.assertEqual(fields["coverage"], .5)
        self.assertEqual(fields["raw_hc_error"], .375)
        self.assertEqual(fields["hc_error"], 0.)
        self.assertEqual(fields["p90"], 2)
        self.assertAlmostEqual(fields["net"], -.325)
        self.assertIsNone(aggregates(rows[:1], FIELDS)["conditional"])
        evidence = np.array([[.25, 0., .5, 0., 0.]])
        self.assertIsNone(aggregates(evidence, CAL_FIELDS)["high_hit"])

    def test_first_maximum_and_rejection_of_nonfinite_scores(self):
        r = dict(idx=0, probs=[.9, .9]+[.1]*119, p=.9)
        action(r)
        r["idx"] = 1
        with self.assertRaisesRegex(ValueError, "argmax"):
            action(r)
        r["idx"] = 0
        r["probs"][2] = float("nan")
        with self.assertRaisesRegex(ValueError, "argmax"):
            action(r)

    def test_bootstrap_keeps_each_pair_and_stratum(self):
        counts = multiplicity(12)
        self.assertEqual(counts.shape, (5000, 12))
        np.testing.assert_array_equal(counts[:, :6]+counts[:, 6:], np.full((5000, 6), 2.))
        a = np.array([[1., 0.], [0., 1.]]*6)
        b = np.zeros_like(a)
        compare_pair(dict(delta=.5, ci95=[.5, .5]), a, b, counts)
        with self.assertRaisesRegex(ValueError, "paired contrasts"):
            compare_pair(dict(delta=.5, ci95=[.4, .6]), a, b, counts)


if __name__ == "__main__":
    unittest.main()
