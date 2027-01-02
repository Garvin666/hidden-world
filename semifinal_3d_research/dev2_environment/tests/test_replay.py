from dataclasses import replace
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dev2_environment import HiddenWorldEnv
from dev2_environment.replay import audit_policy, trajectory, verify
from dev2_model.simulation import AXIS


class ReplayTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "closed.json"

    def run_episode(self, kind="wall", **kwargs):
        env = HiddenWorldEnv(seed=123, strict_axis=True, **kwargs)
        ep = env.start_episode(kind)
        token = ep.episode_token
        with self.assertRaises(ValueError):
            env.export_episode(token, self.path)
        self.assertFalse(self.path.exists())
        env.execute_probe(token, "p1", ep.probe_menu[1])
        env.execute_probe(token, "p1", ep.probe_menu[1])
        result = env.execute_and_score(token, AXIS[64], max_feas_prob=.81)
        env.export_episode(token, self.path)
        with self.assertRaises(FileExistsError):
            env.export_episode(token, self.path)
        self.assertEqual(verify(self.path), result)
        positions = trajectory(self.path)
        self.assertEqual(len(positions["x_m"]), 85)
        self.assertEqual(positions["times_s"][-1], 1.4)
        self.assertAlmostEqual(positions["x_m"][-1], result.x_end_m)
        return ep, result

    def test_existing_independent_audit(self):
        ep, result = self.run_episode()
        log = dict(episode_id=ep.episode_token, budget=2, policy_id="fixture", model_id="fixture",
                   steps=[dict(decision_type="probe", remaining=2, locked=False, overlap=False,
                               impulse_ns=ep.probe_menu[1].impulse_ns),
                          dict(decision_type="execute", remaining=1, locked=False, overlap=False,
                               final_impulse_ns=AXIS[64], max_feas_prob=.81)])
        report = audit_policy(self.path, log)
        self.assertEqual(report["rows"][ep.episode_token]["u_net"], result.net_utility)
        log["steps"][0]["impulse_ns"] = 0.
        with self.assertRaises(ValueError):
            audit_policy(self.path, log)

    def test_tamper(self):
        self.run_episode("free")
        data = json.loads(self.path.read_text())
        data["receipts"][2]["observation"]["y_hat_m"] = 300.
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            verify(self.path)

    def test_replay_independently_rejects_shared_scoring_bug(self):
        from dev2_environment.scoring import score

        def bad_score(*args):
            result = score(*args)
            return replace(result, hc_err=not result.hc_err)

        env = HiddenWorldEnv(seed=8)
        token = env.start_episode().episode_token
        with patch("dev2_environment.scoring.score", side_effect=bad_score):
            env.execute_and_score(token, AXIS[0], max_feas_prob=.2)
            env.export_episode(token, self.path)
            with self.assertRaisesRegex(ValueError, "Independent scoring"):
                verify(self.path)

    def test_locked_abstention(self):
        env = HiddenWorldEnv(seed=5)
        ep = env.start_episode()
        env.lock_episode(ep.episode_token)
        result = env.end_episode(ep.episode_token, "safety")
        env.export_episode(ep.episode_token, self.path)
        self.assertEqual(verify(self.path), result)
        with self.assertRaises(ValueError):
            trajectory(self.path)

    @unittest.skipUnless(find_spec("mujoco"), "Requires MuJoCo")
    def test_mujoco(self):
        self.run_episode("free", engine="mujoco")

    @unittest.skipUnless(find_spec("cv2"), "Requires OpenCV")
    def test_occlusion(self):
        self.run_episode(observation="cv", occluded_steps=(2,))
        obs = json.loads(self.path.read_text())["receipts"][-1]["observation"]
        self.assertFalse(obs["valid"])
        self.assertIsNone(obs["y_hat_m"])

    @unittest.skipUnless(find_spec("cv2"), "Requires OpenCV")
    def test_lost_image_is_charged_once(self):
        env = HiddenWorldEnv(observation="cv", seed=41)
        ep = env.start_episode()
        with patch("dev2_environment.observation.read", side_effect=OSError):
            row = env.execute_probe(ep.episode_token, "lost", ep.probe_menu[0])
        self.assertIsNone(row.history_step)
        self.assertTrue(row.observation.reason.startswith("cv_failure:"))
        self.assertTrue(env.execute_probe(ep.episode_token, "lost", ep.probe_menu[0]).duplicate)
        result = env.execute_and_score(ep.episode_token, AXIS[64])
        self.assertEqual(result.probes_used, 1)
        env.export_episode(ep.episode_token, self.path)
        with self.assertWarnsRegex(RuntimeWarning, "steps .2."):
            self.assertEqual(verify(self.path), result)
        with self.assertWarns(RuntimeWarning):
            self.assertAlmostEqual(trajectory(self.path)["x_m"][-1], result.x_end_m)
        data = json.loads(self.path.read_text())
        data["receipts"][2]["observation"]["y_hat_m"] = 0.
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            verify(self.path)
