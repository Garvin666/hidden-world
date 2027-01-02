"""Parity, units and public interface checks for the predictive grid."""
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import NormalDist
import unittest

import numpy as np

from contracts.interface_v1 import (HistoryStep, ProbeAction, TaskSpec,
                                   validate_feasible_probs, validate_prediction)
from dev2_model import physics as p


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "integration" / "examples.json"
        sample = json.loads(path.read_text(encoding="utf-8"))["world_model"]
        self.model = p.AnalyticModel()
        self.history = [HistoryStep(**row) for row in sample["history"]]
        self.task = TaskSpec(**sample["task"])
        self.probe = ProbeAction(**sample["probe"])

    def test_r3_forward_parity(self):
        for wall in (None, 0.90):
            impulses = [0.6, 1.75, 2.3, 3.2, 5.5]
            x, contact = p._forward(impulses, 1.05, 0.24, wall, 1.4)
            for i, j in enumerate(impulses):
                for k, (angle, e) in enumerate(zip(p._THETA, p._E)):
                    y, hit = p.r3.forward_tilted_1d(1.05, 0.24, math.degrees(angle),
                                                   e, j, wall, 1.4)
                    self.assertAlmostEqual(x[i, k], min(max(y, -0.55), 1.25))
                    self.assertEqual(contact[i, k], hit)

    def test_axes_and_observation_update(self):
        axis = p.r3.R1.IMPULSES
        dists, probs = self.model.task_batch(self.history, self.task, axis)
        validate_feasible_probs(probs, 121)
        self.assertEqual(probs[::-1], self.model.feasible_action_probs(
            self.history, self.task, axis[::-1]))
        for i in (12, 36, 72, 120):
            pred, rollout = self.model.predict_task_outcome(self.history, self.task, axis[i])
            self.assertEqual(pred, dists[i])
            self.assertIsNone(rollout)
            self.assertLessEqual(probs[i], pred.hit_wall_prob)
        other = [replace(self.history[0], y_obs_m=-0.26)]
        self.assertNotEqual(probs, self.model.feasible_action_probs(other, self.task, axis))
        self.assertNotEqual(self.model.predict_observation(other, self.probe),
                            self.model.predict_observation(self.history, self.probe))

    def test_camera_and_physical_frame_separation(self):
        # A very precise static calibration isolates the last S-grid point.
        bias, scale = p.r3.R1.S_A[-1], p.r3.R1.S_SCALE[-1]
        h = [HistoryStep(0, "probe", 0., None, bias, 1e-5)]
        for nominal in (0., -0.5, 0.35, 0.55, 0.75):
            j = math.copysign(math.sqrt(2 * p.r3.MU0 * p.r3.G * abs(nominal)), nominal)
            pred = self.model.predict_observation(h, ProbeAction("", j, nominal))
            validate_prediction(pred)
            self.assertEqual(pred.hit_wall_prob, 0.)
            reading = NormalDist(bias + scale * nominal, p.r3.SIG_MODEL)
            self.assertAlmostEqual(pred.mean_m, reading.mean)
            self.assertAlmostEqual(pred.std_m, reading.stdev)
            self.assertAlmostEqual(pred.p05_m, reading.inv_cdf(.05))
            self.assertAlmostEqual(pred.p95_m, reading.inv_cdf(.95))
        goal = 0.30
        task = replace(self.task, wall_m=None, goal_cam_m=bias + scale * goal, tol_m=0.001)
        impulse = task.mass_kg * math.sqrt(2 * task.mu_base * p.r3.G * goal)
        preds, probs = self.model.task_batch(h, task, [impulse])
        self.assertAlmostEqual(preds[0].mean_m, goal)
        self.assertEqual(preds[0].hit_wall_prob, 0.)
        self.assertAlmostEqual(probs[0], 1.)
        self.assertEqual(self.model.feasible_action_probs(
            h, replace(task, wall_m=0.9), [impulse]), [0.])

    def test_invalid_history(self):
        for step in (replace(self.history[0], sigma_obs_m=0),
                     replace(self.history[0], y_obs_m=np.nan)):
            with self.assertRaises(ValueError):
                self.model.predict_observation([step], self.probe)
