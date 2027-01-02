"""Check allocation, exact ties and paired bootstrap against direct enumeration."""
import unittest

import numpy as np
from .priority import allocations, estimates


class PriorityTests(unittest.TestCase):
    def test_odd_budget_ties_with_repeated_and_omitted_tasks(self):
        p = np.array([.9, .1, .1, .05])
        copies = np.array([[1, 1, 2, 0]])
        plans = allocations(p, copies, np.array([1]), np.array([1]), "lowest")
        np.testing.assert_allclose(plans["fixed2"]["fixed2"], [[0, .5, 1, 0]])
        np.testing.assert_allclose(plans["reverse"]["reverse"], [[0, 1, 2, 0]])
        for v in plans["histogram"].values():
            np.testing.assert_allclose(v, [[0, 1/3, 2/3, 0]])

    def test_distinct_priorities_and_equal_budgets(self):
        p = np.array([.9, .1, .5, .6])
        copies = np.array([[1, 1, 1, 1]]*3)
        n1, n2 = np.array([0, 2, 0]), np.array([0, 1, 1])
        for rank, idx in (("lowest", 1), ("near_half", 2)):
            plans = allocations(p, copies, n1, n2, rank)
            self.assertEqual(plans["fixed2"]["fixed2"][2, idx], 1)
            for mode, plan in plans.items():
                cost = sum((1 if m == "reverse" else 2)*v.sum(axis=1) for m, v in plan.items())
                np.testing.assert_allclose(cost, n1+2*n2, err_msg=mode)
                self.assertTrue(np.all(sum(plan.values()) <= copies))
                self.assertTrue(all((v >= 0).all() for v in plan.values()))

    def test_bootstrap_with_replacement_against_expanded_tasks(self):
        p = np.array([.2, .5, .7, .8, .4, .1])
        paid = np.array([2, 0, 1, 0, 0, 0])
        hits = {"regular": np.zeros(6), "reverse": np.array([0, 0, 0, 1, 0, 1]),
                "fixed2": np.array([1, 0, 0, 0, .5, 0]), "entropy2": np.ones(6),
                "voi2": np.array([.75, 0, .5, 0, 0, 0])}
        samples = np.array([[0, 0, 2], [1, 1, 1], [2, 1, 2], [2, 2, 2]])
        report = estimates(p, paid, hits, samples)
        for row in report["comparisons"]:
            differences = []
            for sample in [np.arange(3), *samples]:
                tasks = [2*w+j for w in sample for j in range(2)]
                tasks.sort(key=lambda i: p[i] if row["rank"] == "lowest" else abs(p[i]-.5))
                b = sum(paid[tasks])
                if row["plan"] == "histogram":
                    positions = sorted(paid[tasks], reverse=True)
                    total = sum(hits[("regular", "reverse", "fixed2")[q]][i]
                                for i, q in zip(tasks, positions))
                elif row["plan"] == "reverse":
                    total = sum(hits["reverse"][tasks[:b]])
                else:
                    h = hits[row["plan"]][tasks]
                    total = sum(h[:b//2]) + (h[b//2]/2 if b % 2 else 0)
                differences.append((sum(hits["voi2"][tasks])-total)/6)
            self.assertAlmostEqual(row["delta"], differences[0])
            np.testing.assert_allclose(row["ci95"], np.quantile(differences[1:], [.025, .975]))

    def test_reject_bad_predictions_and_unsupported_intervals(self):
        with self.assertRaises(ValueError):
            allocations(np.array([.9, np.nan]), np.ones((1, 2)), np.array([0]),
                        np.array([1]), "lowest")
        hits = {m: np.zeros(4) for m in ("regular", "reverse", "fixed2", "entropy2", "voi2")}
        report = estimates(np.full(4, .5), np.array([2, 2, 0, 0]), hits,
                           np.array([[0, 0], [1, 1]]))
        for row in report["comparisons"]:
            self.assertEqual(row["expected_hit"], 0.)
            self.assertEqual(row["ci95"] is None, row["plan"] == "reverse")
            self.assertEqual(row["valid_draws"], 1 if row["plan"] == "reverse" else 2)
