"""Public API invariants. Does not require MuJoCo, CV, a model or Q6."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

from dev2_environment import HiddenWorldEnv, physics, scoring
from dev2_model.simulation import AXIS


class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.env = HiddenWorldEnv(seed=111)
        self.ep = self.env.start_episode()
        self.token = self.ep.episode_token
        self.menu = self.ep.probe_menu

    def probe(self, name="a", index=1):
        return self.env.execute_probe(self.token, name, self.menu[index])

    def test_two_free_observations_and_signed_probe(self):
        self.assertEqual(self.ep.candidate_impulses_ns, AXIS)
        self.assertEqual(len(AXIS), 121)
        self.assertEqual(len(self.ep.initial_observations), 2)
        for i, receipt in enumerate(self.ep.initial_observations):
            step = receipt.history_step
            self.assertEqual((step.step_idx, step.phase, step.impulse_ns, step.wall_m),
                             (i, "regular", 3.3, .55))
            self.assertEqual((receipt.budget_used, receipt.budget_remaining), (0, 2))
        self.assertLess(self.probe().history_step.impulse_ns, 0)
        static = self.probe("b", 0)
        self.assertEqual((static.impulse_ns, static.budget_remaining), (0., 0))
        with self.assertRaises(ValueError):
            self.probe("c", 2)
        self.assertEqual(self.env.execute_and_score(self.token, 3.2).probes_used, 2)

    def test_privacy_and_distinct_frame_ids(self):
        row = self.probe()
        payload = json.dumps((asdict(self.ep), asdict(row)))
        for field in ("seed", "group", "engine", "params", "goal_true_m", "x_end_m",
                      "hit", "wall_contact", "bias", "jit", "scale", "tilt"):
            self.assertNotIn(f'"{field}"', payload)
        ids = set()
        for r in (*self.ep.initial_observations, row):
            self.assertIsNone(r.frame.image_path)
            self.assertEqual(r.frame.frame_id, r.observation.frame_id)
            self.assertNotIn(self.token, r.frame.frame_id)
            ids.add(r.frame.frame_id)
        self.assertEqual(len(ids), 3)

    def test_conflict_duplicate_snapshot_and_distinct_probe_rule(self):
        first = self.probe()
        for key, i in (("a", 3), ("other", 1), ("regular-0", 3)):
            with self.assertRaises(ValueError):
                self.probe(key, i)
        self.probe("b", 2)
        self.assertEqual(self.probe(), replace(first, duplicate=True))
        self.assertEqual(self.env.end_episode(self.token).net_utility, -.10)

    def test_invalid_inputs_have_no_effect(self):
        for kw in (dict(engine="unknown"), dict(observation="raw"), dict(strict_axis=1),
                   dict(seed=True), dict(budget=3), dict(budget=True), dict(occluded_steps=[1])):
            with self.assertRaises(ValueError):
                HiddenWorldEnv(**kw)
        for event in ("", "  ", None, 0, "regular-1"):
            with self.assertRaises(ValueError):
                self.probe(event)
        for action in (replace(self.menu[0], impulse_ns=False), replace(self.menu[1], wall_m=.55),
                       replace(self.menu[1], cost=0.), replace(self.menu[1], target_x_m=0.),
                       replace(self.menu[0], probe_id="1"), 0.0, None):
            with self.assertRaises(ValueError):
                self.env.execute_probe(self.token, "a", action)
        for value in (True, None, float("nan"), float("inf"), "1.2", .59, 5.51, 10**400):
            with self.assertRaises(ValueError):
                self.env.execute_and_score(self.token, value)
        for p in (-1, 1.01, True, float("nan")):
            with self.assertRaises(ValueError):
                self.env.execute_and_score(self.token, 3.2, max_feas_prob=p)
        self.assertEqual(self.env.end_episode(self.token).probes_used, 0)

    def test_multiple_episodes_and_reproducibility(self):
        second = self.env.start_episode("free")
        other = HiddenWorldEnv(seed=111)
        ep = other.start_episode()
        self.assertNotEqual(self.token, ep.episode_token)
        with self.assertRaises(ValueError):
            other.end_episode(self.token)
        self.probe()
        self.assertEqual(self.env.end_episode(second.episode_token).probes_used, 0)
        # Final-shot randomness is independent of budget and probe history.
        a = self.env.execute_and_score(self.token, 3.2)
        b = other.execute_and_score(ep.episode_token, 3.2)
        self.assertEqual((a.x_end_m, a.goal_true_m), (b.x_end_m, b.goal_true_m))

    def test_concurrent_retry_runs_only_once(self):
        with ThreadPoolExecutor(8) as pool:
            with patch.object(physics, "measure", wraps=physics.measure) as measure:
                replies = list(pool.map(lambda _: self.probe(), range(12)))
                self.assertEqual(measure.call_count, 1)
                self.assertEqual(sum(not r.duplicate for r in replies), 1)
            with patch.object(physics, "shoot", wraps=physics.shoot) as shoot:
                results = list(pool.map(lambda _: self.env.execute_and_score(self.token, 3.2), range(12)))
                self.assertEqual(shoot.call_count, 1)
                self.assertEqual(len(set(results)), 1)
        for action in (self.probe, lambda: self.env.execute_and_score(self.token, 3.21),
                       lambda: self.env.execute_and_score(self.token, 3.2, max_feas_prob=.9),
                       lambda: self.env.end_episode(self.token)):
            with self.assertRaises(ValueError):
                action()

    def test_lock_and_release(self):
        self.probe()
        self.env.lock_episode(self.token)
        for action in (lambda: self.probe("b", 2), lambda: self.env.execute_and_score(self.token, 3.2),
                       lambda: self.env.release_episode(self.token)):
            with self.assertRaises(ValueError):
                action()
        result = self.env.end_episode(self.token, "alarm")
        self.assertFalse(result.executed)
        self.assertEqual(result.net_utility, -.05)
        self.assertIsNone(result.goal_true_m)
        self.assertEqual(result, self.env.end_episode(self.token, "alarm"))
        self.env.release_episode(self.token)
        with self.assertRaises(ValueError):
            self.env.end_episode(self.token, "alarm")

    def test_zero_budget_and_strict_axis(self):
        env = HiddenWorldEnv(seed=9, budget=0, strict_axis=True)
        token = env.start_episode("free").episode_token
        with self.assertRaises(ValueError):
            env.execute_probe(token, "p", self.menu[1])
        with self.assertRaises(ValueError):
            env.execute_and_score(token, 3.2)
        with self.assertRaises(ValueError):
            env.execute_and_score(token, AXIS[0] + 1e-8)
        result = env.execute_and_score(token, AXIS[0], max_feas_prob=.8)
        self.assertTrue(result.on_grid)
        self.assertTrue(result.hc_err)
        self.assertFalse(result.wall_contact)
        self.assertEqual(result.net_utility, -1)

    def test_score_boundary_and_contact(self):
        wall = replace(self.ep.task, tol_m=.125)
        free = replace(wall, wall_m=None)
        for task, touch, x, hit in ((wall, False, .5, False), (wall, True, .625, True),
                                    (wall, True, .625001, False), (free, False, .375, True)):
            r = scoring.score(task, .5, 3.2, x, touch, 1, .8, False)
            self.assertEqual(r.hit, hit)
            self.assertEqual(r.hc_err, not hit)
            self.assertEqual(r.net_utility, .95 if hit else -1.05)
