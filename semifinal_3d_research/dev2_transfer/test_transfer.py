"""Fast checks, including failure cases for paired simulation and measurement."""
from dataclasses import asdict
import unittest

import numpy as np

from dev2_model.simulation import AXIS, PROBES, r1
from .cases import new_worlds, perturb, public_row, tasks, train_split
from .engine import Track, dry_bounce, wall_damping
from .execute import shot_list, trial_row
from .metrics import aggregate, bootstrap_indices, contrast, score
from .predict import smooth


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.flat = r1.sample_world("P0_stable", None)

    def test_free_motion_and_symmetry(self):
        js = np.array([-1.45, -.75, 0., .75, 1.45])
        t = Track(self.flat, 1., .25, None)
        x, c = t.shoot(js, 1.4)
        np.testing.assert_allclose(x, js*np.abs(js)/(2*.25*9.81), atol=.001)
        self.assertFalse(np.any(c))
        np.testing.assert_allclose(x, -x[::-1], atol=1e-8)

    def test_incline_with_wind(self):
        for wind in [0., -.4]:
            t = Track(dict(self.flat, tilt=5., wind=wind), 1.05, .24, None)
            x = t.shoot([1.25, -1.25], 1.4)[0]
            angle = np.radians(5.)
            decel = 9.81*.24*np.cos(angle)-np.array([1., -1.])*(9.81*np.sin(angle)+wind/1.05)
            np.testing.assert_allclose(abs(x), (1.25/1.05)**2/(2*decel), atol=.002)

    def test_contact_and_repeat(self):
        t = Track(self.flat, 1.05, .24, .90)
        x, c = t.shoot([1.7, 3.295, 3.295], 1.4)
        self.assertEqual(c.tolist(), [False, True, True])
        self.assertEqual(x[1], x[2])
        self.assertEqual(x[1], t.shoot([3.295], 1.4)[0][0])
        ref, _ = r1.forward_1d(1.05, .24, .65, 3.295, .9, 1.4)
        self.assertLess(abs(x[1]-ref), .012)
        with self.assertRaises(ValueError):
            t.shoot([1.], 1.4001)
        with self.assertRaises(ValueError):
            Track(dict(self.flat, patch=.02), 1., .25, None)

    def test_calibration_unseen_velocities(self):
        for e in (.35, .475, .555, .65):
            obs = dry_bounce(wall_damping(e), [1., 2., 3., 4.], [.1, .3, .5, .7], mass=1.05)
            np.testing.assert_allclose(obs, e, atol=.006)

    def test_timestep_sensitive_edge(self):
        p = dict(self.flat, tilt=3., wind=-.4, yaw=-5., e=.46, mu=.4)
        coarse, fine = [Track(p, 1.05, .24, .9, hz).shoot([AXIS[76]], 1.4)[0][0]
                        for hz in (2000, 4000)]
        self.assertLess(abs(coarse-fine), .01)
        self.assertGreater(coarse, .545)
        self.assertLess(fine, .545)


class EvidenceTests(unittest.TestCase):
    def test_holdout_and_public_schema(self):
        with self.assertRaises(ValueError):
            new_worlds(31013, 6)
        with self.assertRaises(ValueError):
            new_worlds(62010, 5)
        pool = new_worlds(62010, 6)
        w = pool[2]
        row = public_row((0, w))
        self.assertEqual(row.keys(), {"i", "tasks", "r3", "mujoco"})
        for engine in ("r3", "mujoco"):
            self.assertEqual(len(row[engine]), 4)
            for h in row[engine]:
                self.assertEqual(h.keys(), {"step_idx", "phase", "impulse_ns", "wall_m",
                                            "y_obs_m", "sigma_obs_m"})
        self.assertEqual(row["r3"], [asdict(x) for x in w.readings((PROBES[1], PROBES[4]))])
        for kind, (task, goal) in tasks(w).items():
            self.assertEqual(row["tasks"][kind], asdict(task))
            self.assertNotEqual(goal, task.goal_cam_m)

    def test_distinct_jitter_and_paired_first_shot(self):
        w = train_split()["validation"][8]
        task, goal = w.task(True)
        x, c = next(shot_list(w, task, [AXIS[66]], "r3"))
        self.assertEqual(len(x), 32)
        self.assertEqual((x[0], c[0]), w.execute(task, goal, AXIS[66])[:2])
        self.assertEqual(len(set(x)), 32)
        rng = np.random.default_rng([w.seed, 1])
        actual = perturb(AXIS[66], w.params, rng)
        mj_x = next(shot_list(w, task, [AXIS[66]], "mujoco"))[0]
        self.assertEqual(mj_x[0], Track(w.params, 1.05, .24, .9).shoot([actual], 1.4)[0][0])
        self.assertEqual(perturb(0., w.params, rng), 0.)
        self.assertLess(perturb(-.05, w.params, rng), 0.)
        self.assertAlmostEqual(x[0], .4728184912781669)

    def test_constant_material_uses_one_repeat(self):
        w = new_worlds(62010, 6)[0]
        line = trial_row((0, w, "r3", "wall", [-1, 61]))
        self.assertEqual(len(line["trials"][0]["x"]), 1)
        self.assertEqual(line["trials"][0]["j"], 3.2)

    def test_equal_world_weight_and_brier(self):
        rows = []
        for i, hit in enumerate(([True], [True, False]*16)):
            example = dict(i=i, n=2, idx=68, kind="free", engine="mujoco",
                           mode="test", p=.80, pos=None)
            trial = dict(rate=np.mean(hit), hit=np.asarray(hit), group="test", goal=.6, tol=.06,
                         x=np.zeros(len(hit)))
            rows.append(score(example, {(i, e, "free", 68): trial for e in ("mujoco", "r3")}))
        g = aggregate(rows)
        self.assertAlmostEqual(g["hit"], .75)
        self.assertAlmostEqual(g["net"], .4)
        self.assertAlmostEqual(g["hc_error"], .25)
        self.assertAlmostEqual(g["brier"], .19)
        self.assertAlmostEqual(g["frequency_mse"], .065)

    def test_bootstrap_respects_cluster(self):
        indices = bootstrap_indices(np.array(["a", "a", "b", "b"]), draws=60)
        self.assertTrue(np.all(indices[:, :2] < 2))
        self.assertTrue(np.all(indices[:, 2:] >= 2))
        a = [dict(i=i, kind=k, hit=float(k == "wall")) for i in range(4) for k in ("wall", "free")]
        b = [dict(r, hit=0.) for r in a]
        self.assertEqual(contrast(a, b[::-1], indices)["ci95"], [.5, .5])
        with self.assertRaises(ValueError):
            contrast(a, b[:-1], indices)
        with self.assertRaises(ValueError):
            contrast(a+[a[0]], b, indices)

    def test_smooth_moves_inside_plateau(self):
        p = np.zeros(121)
        p[65:69] = 1.
        self.assertIn(np.argmax(smooth(p)), [66, 67])
        np.testing.assert_allclose(smooth(np.ones(121)), 1., atol=1e-10)
