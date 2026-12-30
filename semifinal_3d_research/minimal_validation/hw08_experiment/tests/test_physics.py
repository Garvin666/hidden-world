"""HW-08 unit tests: physics, fixtures, sampler and protocol consistency."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
ROOT = R.parents[1]
for p in (str(R), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import world as W  # noqa: E402
import policy as P  # noqa: E402
import baselines as B  # noqa: E402


class TestPhysics(unittest.TestCase):
    def test_free_and_impact(self):
        self.assertAlmostEqual(W.free_stop(W.M0, W.MU0, W.J0), 3.3 ** 2 / (2 * 0.25 * 9.81), places=12)
        # below the wall: free stop
        self.assertAlmostEqual(W.impact_stop(W.M0, W.MU0, W.E0, 1.0), W.free_stop(W.M0, W.MU0, 1.0), places=12)
        # above the wall: L - e^2 (D - L)
        d = W.free_stop(W.M0, W.MU0, W.J0)
        self.assertAlmostEqual(W.impact_stop(W.M0, W.MU0, W.E0, W.J0),
                               W.L0 - W.E0 ** 2 * (d - W.L0), places=12)

    def test_terminal_matches_hw04_motion(self):
        from hw04 import world as HW04
        rng = np.random.default_rng(7)
        args = [rng.uniform(0.9, 1.2), rng.uniform(0.21, 0.30), rng.uniform(0.05, 0.16)]
        e = 0.65 - args[2]
        js = np.linspace(0.5, 5.5, 151)
        x_mine, hit_mine = W.terminal_motion(args[0], args[1], e, js)
        x_ref, hit_ref, _, _ = HW04.motion(args[0], args[1], (0.0, 1.0, 'constant', e, e), js,
                                          W.TERM_WALL, W.TERM_TIME)
        self.assertLess(float(np.abs(x_mine - x_ref).max()), 1e-12)
        self.assertTrue(np.array_equal(hit_mine, hit_ref))

    def test_terminal_point_matches_motion(self):
        rng = np.random.default_rng(11)
        E = 50
        m = rng.uniform(0.9, 1.2, E)
        mu = rng.uniform(0.21, 0.30, E)
        e = rng.uniform(0.49, 0.65, E)
        J = rng.uniform(0.5, 5.5, E)
        x1, h1, _ = W.terminal_point(m, mu, e, J, np.zeros(E))
        for i in range(E):
            xi, hi = W.terminal_motion(m[i], mu[i], e[i], np.array([J[i]]))
            self.assertAlmostEqual(float(x1[i]), float(np.ravel(xi)[0]), places=12)
            self.assertEqual(bool(h1[i]), bool(np.ravel(hi)[0]))

    def test_terminal_true_ok(self):
        x_arr, hit_arr = W.terminal_motion(1.0, 0.25, 0.65, np.array([4.0]))
        x = float(x_arr[0])
        self.assertTrue(bool(hit_arr[0]))
        _, _, ok = W.terminal_true_ok(0.65, 4.0, x, 1.0, 0.25)
        self.assertTrue(ok)
        _, _, ok2 = W.terminal_true_ok(0.65, 4.0, x + 0.2, 1.0, 0.25)
        self.assertFalse(ok2)

    def test_fixture_FB_pair(self):
        fb = W.fixture_fb_pair()
        self.assertLess(abs(fb['free_reading_F'] - fb['free_reading_B']), 1e-12)
        self.assertAlmostEqual(fb['free_reading_F'], 0.3928571428571429, places=9)
        self.assertAlmostEqual(fb['regular_reading_F'], 0.11235534076015741, places=9)
        self.assertAlmostEqual(fb['regular_reading_B'], -0.3127953800786368, places=9)
        # cross-check with hw06 physics (read-only import)
        from hw06 import physics as PH06
        yf = PH06.free_slide_reading(1.0, 0.35, 0.0, 1.0, PH06.J_ANCHOR)
        self.assertAlmostEqual(yf, fb['free_reading_F'], places=12)

    def test_fixture_four_causes(self):
        fc = W.fixture_four_causes(0.08)
        self.assertTrue(fc['params_in_range'])
        regs = []
        for name in ('W', 'S', 'B', 'F'):
            c = fc[name]
            regs.append(float(W.regular_mean(c['e'], c['mu'], c['a'], c['s'])))
        for r in regs:
            self.assertAlmostEqual(r, fc['r_star'], places=12)
        # probe predictions separate some pairs; none of the four collapses pairwise at all x
        preds = {}
        for name in ('W', 'S', 'B', 'F'):
            c = fc[name]
            preds[name] = np.array([float(W.probe_mean(c['e'], c['mu'], c['a'], c['s'], x)) for x in W.X_PROBES])
        self.assertGreater(float(np.ptp([preds['B'][2], preds['W'][2]])), 0.1)
        self.assertGreater(float(abs(preds['S'][0] - preds['W'][0])), 0.1)
        self.assertGreater(float(abs(preds['F'][1] - preds['W'][1])), 0.02)
        # F and W differ at x>0; S differs from W at x<L; B differs from W at all x>0
        self.assertGreater(preds['F'][4], 0.35)
        self.assertLess(preds['F'][4], preds['W'][4])


class TestSampler(unittest.TestCase):
    def test_determinism_and_streams(self):
        a = W.sample_split(W.SEEDS['dev'], 4, W.LIB_GROUPS)
        b = W.sample_split(W.SEEDS['dev'], 4, W.LIB_GROUPS)
        self.assertEqual(W.split_digest(a), W.split_digest(b))
        c = W.sample_split(W.SEEDS['dev'] + 1, 4, W.LIB_GROUPS)
        self.assertNotEqual(W.split_digest(a), W.split_digest(c))
        self.assertEqual(a['n'], 16)
        self.assertEqual(list(a['group'][:4]), ['N'] * 4)

    def test_readings_match_means_and_noise(self):
        sp = W.sample_split(W.SEEDS['dev'], 2, W.GROUPS)
        np.testing.assert_allclose(sp['y1'], sp['reg_mean'] + sp['reg_noise'][:, 0] + sp['glitch_off'][:, 0], atol=1e-12)
        np.testing.assert_allclose(sp['y2'], sp['reg_mean'] + sp['reg_noise'][:, 1] + sp['glitch_off'][:, 1], atol=1e-12)
        np.testing.assert_allclose(sp['y3'], sp['reg_mean'] + sp['reg_noise'][:, 2], atol=1e-12)
        np.testing.assert_allclose(sp['probe_z'], sp['probe_means'] + sp['probe_noise'], atol=1e-12)
        # probe noises across x are independent draws (not one shared value)
        self.assertGreater(float(np.std(sp['probe_noise'][:, 0] - sp['probe_noise'][:, 1])), 0.01)

    def test_groups_semantics(self):
        sp = W.sample_split(12345, 6, W.GROUPS)
        for g in W.GROUPS:
            mk = sp['group'] == g
            self.assertEqual(int(mk.sum()), 6)
            if g == 'G':
                # exactly one of the first two readings carries a negative offset; third is clean
                self.assertTrue(np.all(sp['glitch_off'][mk].max(axis=1) > 0.05))
                self.assertTrue(np.all(sp['glitch_off'][mk].min(axis=1) == 0.0))
                np.testing.assert_allclose(sp['y3'][mk], sp['reg_mean'][mk] + sp['reg_noise'][mk, 2], atol=1e-12)
            else:
                np.testing.assert_allclose(sp['glitch_off'][mk], 0.0, atol=0)
            if g == 'B':
                self.assertTrue(np.all(np.abs(sp['a_true'][mk]) >= W.SHIFT_LO - 1e-12))
                self.assertTrue(np.all(sp['s_true'][mk] == 1.0))
                self.assertTrue(np.all(sp['e_true'][mk] == W.E0))
            if g == 'S':
                self.assertTrue(np.all((sp["s_true"][mk] > 0.5) & (sp["s_true"][mk] < 1.0)))
                self.assertTrue(np.all(sp['e_true'][mk] == W.E0))
            if g == 'U':
                self.assertTrue(np.all(sp['e_true'][mk] < W.E0))
                self.assertTrue(np.all(sp['mu_ref'][mk] > W.MU0))
            if g == 'F':
                self.assertTrue(np.all(sp['e_true'][mk] == W.E0))
                self.assertTrue(np.all(sp['mu_ref'][mk] >= W.MU_LO - 1e-12))
            if g == 'W':
                self.assertTrue(np.all(sp['e_true'][mk] < W.E0))
                self.assertTrue(np.all(sp['mu_ref'][mk] == W.MU0))
            if g == 'N':
                self.assertTrue(np.all(sp['e_true'][mk] == W.E0))
                self.assertTrue(np.all(sp['a_true'][mk] == 0.0))

    def test_goal_cam_transform(self):
        sp = W.sample_split(W.SEEDS['dev'], 3, W.GROUPS)
        np.testing.assert_allclose(sp['goal_cam'], sp['a_true'] + sp['s_true'] * sp['goal_phys'], atol=1e-12)


class TestProtocolConsistency(unittest.TestCase):
    def test_protocol_json_matches_code(self):
        proto = json.loads((R / 'protocol.json').read_text('utf8'))
        self.assertEqual(proto['probe_library']['x_probes_m'], W.X_PROBES.tolist())
        self.assertEqual(proto['probe_library']['probe_cost'], W.PROBE_COST)
        self.assertEqual(proto['physics']['sigma'], W.SIGMA)
        self.assertEqual(proto['physics']['term_wall'], W.TERM_WALL)
        self.assertEqual(proto['physics']['term_time'], W.TERM_TIME)
        self.assertEqual(proto['physics']['tol'], W.TOL)
        self.assertEqual(proto['splits']['dev']['seed'], W.SEEDS['dev'])
        self.assertEqual(proto['splits']['calibrate']['seed'], W.SEEDS['calibrate'])
        self.assertEqual(proto['splits']['select']['seed'], W.SEEDS['select'])
        self.assertEqual(proto['splits']['evaluate']['seeds'], list(W.SEEDS['eval']))
        self.assertEqual(proto['splits']['evaluate']['n_total'], 2688)
        self.assertEqual(tuple(proto['methods'].keys()), W.METHODS)
        self.assertEqual(proto['hypothesis_grid']['total_points'], W.build_model('library')['n_h'])
        self.assertEqual(W.build_model('extended')['n_h'], 100)
        self.assertAlmostEqual(float(sum(W.build_model("library")["prior"])), 1.0, places=12)
        self.assertAlmostEqual(float(sum(W.build_model("extended")["prior"])), 1.0, places=12)


if __name__ == '__main__':
    unittest.main()
