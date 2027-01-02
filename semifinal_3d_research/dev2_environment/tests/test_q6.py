"""Optional checks against the real Dev 1 ledger; no mock receipts."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("bridge") and find_spec("cv2"),
                     "Requires dev1_core_algo on PYTHONPATH and OpenCV")
class Q6Integration(unittest.TestCase):
    def session(self, *, kind="wall", **kwargs):
        from dev2_environment import HiddenWorldEnv
        from dev2_environment.q6 import Q6Session
        return Q6Session(HiddenWorldEnv(seed=4, strict_axis=True, **kwargs), kind=kind)

    def test_probe_retry_and_terminal_isolation(self):
        from dev2_environment.q6 import run_demo

        s = self.session(budget=1)
        p = s.episode.probe_menu[1]
        with self.assertRaises(ValueError):
            s.probe(s.episode.initial_observations[0].event_id, p)
        self.assertEqual(s.ledger.budget_used, 0)
        first = s.probe("p", p)
        self.assertTrue(s.probe("p", p).duplicate)
        self.assertEqual(s.ledger.budget_used, 1)
        before = s.history
        self.assertEqual(before, tuple(r.history_step for r in (*s.episode.initial_observations, first)))
        result = run_demo(s)
        self.assertTrue(result.executed)
        self.assertEqual(result.probes_used, 1)
        self.assertEqual(s.history, before)
        self.assertEqual(len(s.ledger.decisions_out), 1)
        self.assertTrue(s.ledger.closed)
        with self.assertRaises(ValueError):
            s.finish()

    def test_integration_rule_on_cv(self):
        from dev2_environment.q6 import run_demo

        s = self.session(observation="cv")
        result = run_demo(s)
        self.assertEqual(result.probes_used, s.ledger.budget_used)
        self.assertEqual(result.probes_used, 2)
        self.assertEqual(len(s.history), 4)
        self.assertTrue(result.executed)
        self.assertIn(result.final_impulse_ns, s.episode.candidate_impulses_ns)
        for receipt in s.episode.initial_observations:
            if receipt.history_step:
                self.assertIn(receipt.history_step, s.history)
        scores = s.model.feasible_action_probs(s.history, s.episode.task, s.episode.candidate_impulses_ns)
        self.assertEqual(result.final_impulse_ns, s.episode.candidate_impulses_ns[scores.index(max(scores))])

    def test_occluded_receipt_counts_once_and_no_regular_abstains(self):
        from dev2_environment.q6 import run_demo

        s = self.session(observation="cv", occluded_steps=(2,))
        self.assertEqual(run_demo(s).probes_used, 2)
        self.assertEqual([r.step_idx for r in s.history], [0, 1, 3])
        s = self.session(observation="cv", occluded_steps=(0, 1))
        result = run_demo(s)
        self.assertFalse(result.executed)
        self.assertEqual(result.stop_reason, "no_regular_observation")
        self.assertFalse(s.ledger.history)

    def test_zero_budget_and_lock(self):
        from dev2_environment.q6 import run_demo

        s = self.session(kind="free", budget=0)
        with self.assertRaises(ValueError):
            s.finish(3.2)
        result = run_demo(s)
        self.assertTrue(result.executed)
        self.assertEqual(result.probes_used, 0)
        s = self.session()
        s.ledger.lock_alarm = True
        with self.assertRaises(ValueError):
            s.probe("blocked", s.episode.probe_menu[1])
        with self.assertRaises(ValueError):
            s.finish(s.episode.candidate_impulses_ns[0])
        result = run_demo(s)
        self.assertFalse(result.executed)
        self.assertEqual(result.probes_used, 0)
