"""Only public inputs and the bundled T4 model are needed for these interface tests."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from contracts.interface_v1 import CVObservation, FrameMeta, HistoryStep, ProbeAction, TaskSpec
from . import team
from .adapter import OutsideSupport
from .rollout_model import AXIS, J_PROBE


class Handoff(unittest.TestCase):
    def setUp(self):
        self.frame = FrameMeta("camera-1", "regular", 2.5)
        self.obs = CVObservation("camera-1", .112, .018, True)
        self.step = dict(step_idx=0, phase="regular", impulse_ns=3.3, wall_m=.55, sigma_obs_m=.045)
        self.history = [HistoryStep(0, "regular", 3.3, .55, .112, .018)]
        self.task = TaskSpec("q17", 1.05, .24, .46, .085, 1.40, .90)

    def test_public_example(self):
        data = json.loads((team.KIT / "sample.json").read_text(encoding="utf-8"))
        self.assertEqual(data["model_sha256"], team.MODEL_SHA256)
        actual = team.check_kit()
        self.assertEqual(data["schema"], actual["schema"])
        self.assertEqual(data["cv_cases"], actual["cv_cases"])
        self.assertEqual([len(r["history_delta"]) for r in actual["cv_cases"]], [1, 0, 1])
        for old, new in zip(data["models"], actual["models"], strict=True):
            self.assertEqual(old["model_id"], new["model_id"])
            for kind in ("wall", "free"):
                a, b = (r["examples"][kind] for r in (old, new))
                for key in ("sample_scores", "selected_ns", "selected_p", "hit_probability"):
                    np.testing.assert_allclose(a[key], b[key], atol=2e-6, rtol=1e-5)
                for key in ("times_s", "x_mean_m", "x_std_m"):
                    np.testing.assert_allclose(a["trajectory"][key], b["trajectory"][key],
                                               atol=2e-6, rtol=1e-5)

    def test_missing_frame_and_zero_are_distinct(self):
        step = team.frame_to_step(self.frame, replace(self.obs, y_hat_m=0.), **self.step)
        self.assertEqual((step.y_obs_m, step.sigma_obs_m), (0., .045))
        missing = replace(self.obs, valid=False, reason="occluded", y_hat_m=None)
        self.assertIsNone(team.frame_to_step(self.frame, missing, **dict(self.step, sigma_obs_m=None)))
        with self.assertRaises(ValueError):
            team.frame_to_step(self.frame, replace(missing, y_hat_m=0.), **self.step)
        probe = dict(step_idx=2, phase="probe", impulse_ns=J_PROBE[1], wall_m=None, sigma_obs_m=.03)
        r = team.frame_to_step(replace(self.frame, phase="probe"), replace(self.obs, y_hat_m=-.4), **probe)
        self.assertEqual((r.step_idx, r.phase, r.y_obs_m), (2, "probe", -.4))

    def test_malformed_inputs(self):
        with self.assertRaises(ValueError):
            team.frame_to_step(self.frame, replace(self.obs, frame_id="other"), **self.step)
        for bad in (dict(step_idx=-1), dict(phase="probe"), dict(impulse_ns=float("nan")),
                    dict(sigma_obs_m=0.), dict(sigma_obs_m=None), dict(sigma_obs_m=float("inf"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                team.frame_to_step(self.frame, self.obs, **dict(self.step, **bad))

    def test_q6_ledger_requires_confirmation_and_never_changes_receipts(self):
        ledger = [replace(self.history[0], wall_m=None),
                  HistoryStep(1, "regular", 3.3, None, .14, .020),
                  HistoryStep(2, "probe", J_PROBE[1], None, -.51, .019),
                  HistoryStep(3, "probe", J_PROBE[4], None, .73, .021)]
        h = team.from_ledger(ledger, regular_wall_m=.55)
        self.assertEqual([s.wall_m for s in ledger], [None]*4)
        self.assertEqual([s.wall_m for s in h], [.55, .55, None, None])
        self.assertEqual([s.sigma_obs_m for s in h], [s.sigma_obs_m for s in ledger])
        for bad in (None, .9):
            with self.assertRaises(ValueError):
                team.from_ledger(ledger, regular_wall_m=bad)
        for bad in ([], [replace(ledger[0], wall_m=.9)], [replace(ledger[0], impulse_ns=2.1)],
                    ledger + [replace(ledger[2], step_idx=4)],
                    ledger[:2] + [replace(ledger[2], wall_m=.55)]):
            with self.assertRaises(ValueError):
                team.from_ledger(bad, regular_wall_m=.55)
        for method in ("neural", "likelihood"):
            m = team.load_model(method=method)
            js = m.feasible_action_probs(h, self.task, AXIS)
            rev = m.feasible_action_probs(h, self.task, AXIS[::-1])
            np.testing.assert_allclose(js, rev[::-1], rtol=0, atol=1e-12)

    def test_q5_analytic_fixture_is_outside_t4_domain(self):
        model = team.load_model(method="neural")
        for h, t, js in (([], self.task, AXIS),
                         (self.history, replace(self.task, mass_kg=1., mu_base=.25), AXIS),
                         (self.history, self.task, [.2, .5, .9, 1.4])):
            with self.assertRaises(ValueError):
                model.feasible_action_probs(h, t, js)
        with self.assertRaises(ValueError):
            model.predict_observation(self.history, ProbeAction("p", 1., .4))
        with self.assertRaises(OutsideSupport):
            model.predict_task_outcome(self.history, replace(self.task, goal_cam_m=.87), 3.2)

    def test_wrong_artifact_rejected_before_loading(self):
        with patch.object(team, "MODEL_SHA256", "0"*64), self.assertRaisesRegex(ValueError, "Unexpected T4"):
            team.load_model(method="likelihood")


if __name__ == "__main__":
    unittest.main()
