from dataclasses import replace
import math
import unittest
import numpy as np

from contracts.interface_v1 import HistoryStep, TaskSpec, PredictionDist
from dev2_model.simulation import AXIS, PROBES
from dev2_model import physics
from .calibrator import ActionEstimate, features, policy_step
from .calibrate import decide
from .risk import gates, rates
from .shift import SHIFT, probabilities, prior_condition, log_posterior
from .t3_score import calibration_row, decision_row

TASK = TaskSpec("public", 1.05, .24, .46, .085, 1.4, .9)
REG = (HistoryStep(0, "regular", 3.3, .55, .12, .045),
       HistoryStep(1, "regular", 3.3, .55, .16, .045))
REV = HistoryStep(2, "probe", PROBES[1].impulse_ns, None, -.42, .045)
FWD = HistoryStep(3, "probe", PROBES[4].impulse_ns, None, .61, .045)
EST = ActionEstimate(tuple(np.linspace(.06, .92, 121)), PredictionDist(.45, .08, .3, .6, 1.))


class CalibratorTest(unittest.TestCase):
    def test_no_unbilled_prefix(self):
        a = features(TASK, REG, [EST])
        np.testing.assert_array_equal(a, features(replace(TASK, task_id="different"), REG, [EST]))
        self.assertGreater(len(features(TASK, REG+(REV,), [EST]*2)), len(a))
        with self.assertRaises(ValueError):
            features(TASK, REG+(FWD,), [EST]*2)
        with self.assertRaises(ValueError):
            features(TASK, REG, [EST]*3)
        with self.assertRaises(ValueError):
            features(TASK, REG+(REV, replace(FWD, y_obs_m=math.nan)), [EST]*3)
        with self.assertRaises(ValueError):
            features(replace(TASK, mass_kg=2.), REG, [EST])

    def test_budget_and_abstention(self):
        self.assertEqual(policy_step([.58, .6, .98], 1, 0), "execute")
        self.assertEqual(policy_step([.58, .6, .98], 2, 0), "probe")
        self.assertEqual(policy_step([.2, .5], 2, 1), "abstain")
        self.assertEqual(policy_step([.2, .5], 2, 1, False), "probe")
        self.assertEqual(policy_step([.5], 2, 2), "execute")
        with self.assertRaises(ValueError):
            policy_step([.2], 1, 2)
        with self.assertRaises(ValueError):
            policy_step([.3, math.nan], 2, 1)

    def test_early_decisions_invariant_to_future(self):
        def sample(last):
            values = [dict(idx=58, p=.85, full=[.9, .9, .9], scalar=[.8, .8, .8]),
                      dict(idx=45, p=.5, full=[.5, .7], scalar=[.5, .7]),
                      dict(idx=60, p=last, full=[last], scalar=[last])]
            return {r["mode"]: r for r in decide(dict(prefix=values, kind="wall", consistent=True))}
        a, b = sample(.99), sample(.01)
        for k in ("early2", "timed2", "selective2", "timed1", "task2"):
            self.assertEqual(a[k], b[k])
            self.assertEqual(a[k]["n"], 0)
        self.assertNotEqual(a["full_half"], b["full_half"])

    def test_score_denominators(self):
        abstain = decision_row(dict(idx=None, execute=False, n=2, p=.2, raw_p=.9), {})
        self.assertEqual(abstain["net"], -.1)
        self.assertEqual(abstain["raw_hc_error"], 0.)
        row = decision_row(dict(idx=5, execute=True, n=1, p=.8, raw_p=.4), {5:.25})
        self.assertAlmostEqual(row["net"], -.55)
        self.assertEqual(row["hc_error"], .75)
        self.assertEqual(row["raw_hc_error"], 0.)
        self.assertAlmostEqual(calibration_row(.8, .25)["brier"], (.2**2+3*.8**2)/4)
        totals = rates([dict(execute=False, p=.1, hit=0., net=-.1),
                        dict(execute=True, p=.9, hit=.25, net=-.6)])
        self.assertAlmostEqual(totals["hit"], .125)
        self.assertAlmostEqual(totals["conditional"], .25)
        self.assertAlmostEqual(totals["hc_error"], .375)
        self.assertTrue(gates(.5, [vars(x) for x in REG])["half_and_consistent"])
        self.assertFalse(gates(.9, [vars(REG[0]), vars(replace(REG[1], y_obs_m=-.3))])
                         ["half_and_consistent"])

    def test_translation_prior_and_contact(self):
        w, _, _ = prior_condition(log_posterior(()), TASK)
        self.assertAlmostEqual(w[-len(SHIFT):].sum(), 1/6)
        np.testing.assert_allclose(w[:len(physics._LOG_PRIOR)]*6/5, physics._posterior(()))
        h = REG+(REV, FWD)
        raw, added, filtered = list(probabilities(h, TASK))
        np.testing.assert_array_equal(raw[1], physics.AnalyticModel().feasible_action_probs(h, TASK, AXIS))
        self.assertTrue(all(r[1][0] == 0 for r in (raw, added, filtered)))
        self.assertFalse(filtered[2])
        distant = list(probabilities(h, replace(TASK, goal_cam_m=2.)))[2]
        self.assertTrue(distant[2])

    def test_translation_does_not_move_puck(self):
        # A static observation near -20 cm should favour a negative camera shift.
        static = HistoryStep(2, "probe", 0., None, -.20, .01)
        lw = log_posterior([static])
        w, goals, _ = prior_condition(lw, replace(TASK, goal_cam_m=.26))
        self.assertAlmostEqual(float(np.dot(goals, w)), .46, places=4)
        score = list(probabilities([static], replace(TASK, goal_cam_m=.26), [3.2]))[1][1][0]
        self.assertGreater(score, .95)


if __name__ == "__main__":
    unittest.main()
