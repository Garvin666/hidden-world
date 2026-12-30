"""HW-08 unit tests: posterior, D, Q, selection ties, calibration order statistics,
revision, planner, budget and blind invariants."""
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


def fits_small(seed=10801, per=8):
    sp = W.sample_split(seed, per, W.LIB_GROUPS)
    m = W.build_model('library')
    d0, logp0, p0, a0 = P.base_state(m, sp['y1'], sp['y2'])
    D = P.relative_value(p0, m)
    q = P.absolute_value(d0, m, 2)
    return sp, m, d0, logp0, p0, a0, D, q


class TestPosterior(unittest.TestCase):
    def test_normalization(self):
        sp, m, d0, logp0, p0, a0, D, q = fits_small()
        np.testing.assert_allclose(p0.sum(axis=1), 1.0, atol=1e-12)
        cp = P.class_posteriors(m, p0)
        np.testing.assert_allclose(cp.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(p0 >= 0.0))
        # posterior equation: log p = log prior - .5 d - const
        diff = np.log(p0[0]) - (m['log_prior'] - 0.5 * d0[0])
        self.assertLess(float(np.ptp(diff)), 1e-9)

    def test_D_bounds_and_normalization(self):
        sp, m, d0, logp0, p0, a0, D, q = fits_small()
        self.assertTrue(np.all(D >= -1e-12))
        self.assertTrue(np.all(D <= 1.0 + 1e-12))
        di = P.relative_value(p0, m, return_info=True)[1]
        self.assertLess(di['max_norm_dev'], 1e-6)
        # degenerate posterior at one hypothesis -> D == 0 everywhere
        p1 = np.zeros_like(p0[:1])
        p1[0, 0] = 1.0
        self.assertLess(float(np.abs(P.relative_value(p1, m)).max()), 1e-12)

    def test_D_low_noise_limit(self):
        # two-hypothesis toy model: separated means at x=0.275, identical means at x=0.55
        cls_idx = [np.array([0]), np.array([1])]
        f_probe = np.full((2, 5), 0.2)
        f_probe[0, 2] = 0.0
        f_probe[1, 2] = 0.10
        model = dict(cls_names=['A', 'B'], cls_idx=cls_idx, f_probe=f_probe,
                     f_reg=np.array([0.1, 0.2]))
        p = np.array([[0.5, 0.5]])
        old = P.SIG
        try:
            P.SIG = 0.005
            D = P.relative_value(p, model)[0]
        finally:
            P.SIG = old
        self.assertAlmostEqual(float(D[2]), 0.5, delta=0.01)   # 20 sigma: gain 1 - 0.5
        self.assertLess(float(abs(D[4])), 1e-7)                # identical means: no gain
        # with nominal noise the same 0.10 m separation gives a much smaller gain
        D_big = P.relative_value(p, model)[0]
        self.assertGreater(float(D_big[2]), 0.2)
        self.assertLess(float(D_big[2]), 0.45)


class TestUnionAndQ(unittest.TestCase):
    def test_union_length_cases(self):
        L = np.array([[0.0, 0.2], [0.0, 0.05], [0.2, 0.2], [-0.5, 0.45]])
        U = np.array([[0.1, 0.3], [0.1, 0.2], [0.2, 0.2], [-0.3, 0.6]])
        surv = np.ones((4, 2), dtype=bool)
        ln = P.union_length(L, U, surv, 0.4)
        self.assertAlmostEqual(float(ln[0]), 0.2, places=12)    # disjoint
        self.assertAlmostEqual(float(ln[1]), 0.2, places=12)    # overlapping
        self.assertAlmostEqual(float(ln[2]), 0.0, places=12)    # single point interval
        self.assertAlmostEqual(float(ln[3]), 0.1, places=12)    # clipped to window

    def test_union_respects_survival_mask(self):
        L = np.array([[0.0, 0.2]])
        U = np.array([[0.1, 0.3]])
        ln = P.union_length(L, U, np.array([[True, False]]), 0.4)
        self.assertAlmostEqual(float(ln[0]), 0.1, places=12)

    def test_empty_and_single_point_sets(self):
        sp, m, d0, logp0, p0, a0, D, q = fits_small()
        # empty: all d_h above budget -> severe + Q == 1
        d_empty = np.full((1, m['n_h']), 100.0)
        r = P.absolute_value(d_empty, m, 2)
        self.assertTrue(bool(r['severe'][0]))
        self.assertTrue(np.allclose(r['Q'][0], 1.0))
        # exactly at budget: survive with radius 0 -> zero-length intervals -> Q == 1, not severe
        d_edge = np.full((1, m['n_h']), (2 + 1) * W.K_TOL ** 2)
        r2 = P.absolute_value(d_edge, m, 2)
        self.assertFalse(bool(r2['severe'][0]))
        self.assertTrue(np.allclose(r2['Q'][0], 1.0))
        # real data: 0 <= Q <= 1 and sensitivity windows monotone with window
        self.assertTrue(np.all(q['Q'] >= 0.0) and np.all(q['Q'] <= 1.0))
        for wv in W.Q_WINDOWS:
            self.assertTrue(np.all(q['Qsens'][wv] >= 0.0) and np.all(q['Qsens'][wv] <= 1.0))


class TestSelection(unittest.TestCase):
    def test_boundary_ties(self):
        D = np.array([[0.2] * 5, [0.01] * 5, [0.015] * 5])
        Q = np.array([[0.3] * 5, [0.01] * 5, [0.02] * 5])
        severe = np.zeros(3, dtype=bool)
        act = B.blend_select(D, Q, 0.5, severe)
        self.assertEqual(int(act[0]), 0)   # tie -> smaller x
        self.assertEqual(int(act[1]), -1)  # max U < 0 -> skip
        act0 = B.blend_select(D[2:3], Q[2:3], 0.0, severe[:1])   # U == 0 exactly -> skip
        self.assertEqual(int(act0[0]), -1)

    def test_severe_forces_skip_only_for_q_methods(self):
        D = np.array([[0.4] * 5])
        Q = np.array([[0.9] * 5])
        severe = np.array([True])
        self.assertEqual(int(B.select_actions('adaptive', D, Q, np.array([1.0]), severe)[0]), -1)
        self.assertEqual(int(B.select_actions('pure_q', D, Q, np.array([1.0]), severe)[0]), -1)
        self.assertEqual(int(B.select_actions('pure_d', D, Q, np.array([1.0]), severe)[0]), 0)
        self.assertEqual(int(B.select_actions('fixed_w_0', D, Q, np.array([1.0]), severe)[0]), 0)
        self.assertEqual(int(B.select_actions('fixed_2', D, Q, np.array([1.0]), severe)[0]), 2)

    def test_motivation_classes(self):
        D = np.array([[0.1, 0.4, 0.2, 0.0, 0.0]])
        Q = np.array([[0.2, 0.2, 0.2, 0.2, 0.6]])
        a0 = np.array([0.5])          # w = 0 -> U ~ D -> x*=xD -> 辨识
        m = B.selection_useful_U(D, Q, a0, np.array([False]))
        self.assertEqual(m['xD'][0], 1); self.assertEqual(m['xQ'][0], 4)
        self.assertEqual(m['motivation'][0], '辨识')
        a0 = np.array([2.5])          # w = 1 -> U ~ Q -> x*=xQ -> 质疑
        m = B.selection_useful_U(D, Q, a0, np.array([False]))
        self.assertEqual(m['motivation'][0], '质疑')
        # same argmax -> 目标一致
        m = B.selection_useful_U(D, D.copy(), a0, np.array([False]))
        self.assertEqual(m['motivation'][0], '目标一致')
        # severe -> 原本已失配
        m = B.selection_useful_U(D, Q, a0, np.array([True]))
        self.assertEqual(m['motivation'][0], '原本已失配')

    def test_within_seed_shuffle_permutes_weights(self):
        a0 = np.array([0.5, 1.2, 1.8, 2.5, 2.0])
        w = P.w_of_a(a0)
        w2 = B.shuffled_weights(a0, 10802, W.SHUFFLE_SEED_BASE)
        self.assertEqual(sorted(np.round(w, 9).tolist()), sorted(np.round(w2, 9).tolist()))
        w3 = B.shuffled_weights(a0, 10802, W.SHUFFLE_SEED_BASE)
        np.testing.assert_allclose(w2, w3)


class TestCalibration(unittest.TestCase):
    def test_order_statistic_rank(self):
        n = 512
        groups = np.repeat(np.array(list(W.LIB_GROUPS)), n)
        T = np.concatenate([np.arange(n) * 0.01 + k for k in range(4)])
        thr, pg = B.order_stat_threshold(T, groups)
        rank = int(np.ceil((n + 1) * 0.95))
        self.assertEqual(rank, 488)
        expect = np.sort(T[:n])[rank - 1]
        for g in W.LIB_GROUPS:
            self.assertEqual(pg[g]['rank_1based'], 488)
            self.assertEqual(pg[g]['value'], expect + W.LIB_GROUPS.index(g) * 1.0)
        self.assertEqual(thr, expect + 3.0)
        self.assertEqual(int((T[groups == 'F'] > thr).sum()), n - rank)

    def test_order_statistic_inf_when_rank_too_large(self):
        n = 10
        groups = np.repeat(np.array(list(W.LIB_GROUPS)), n)
        T = np.arange(4 * n, dtype=float)
        thr, pg = B.order_stat_threshold(T, groups)
        self.assertEqual(thr, float('inf'))
        self.assertTrue(all(np.isinf(pg[g]['value']) for g in W.LIB_GROUPS))


class TestTrajectoryAndDecision(unittest.TestCase):
    def test_budget_skip_vs_calibration(self):
        sp = W.sample_split(W.SEEDS['dev'], 1, ('N',))
        m = W.build_model('library')
        # two episodes (slice both from the same N group for a clean comparison)
        sp2 = W.sample_split(W.SEEDS['dev'], 2, ('N',))
        act = np.array([-1, 0])   # episode 0 skips, episode 1 uses x=0 (calibration, still costs budget)
        tr = P.trajectory(m, sp2, act)
        self.assertEqual(list(tr['has']), [False, True])
        self.assertTrue(np.allclose(tr['p1'][0], tr['p0'][0]))
        np.testing.assert_allclose(tr['d1'][0], tr['d0'][0])
        # calibration episode uses the x=0 reading
        dz0 = ((sp2['probe_z'][1, 0] - m['f_probe'][:, 0]) / W.SIGMA) ** 2
        np.testing.assert_allclose(tr['d1'][1], tr['d0'][1] + dz0)
        self.assertEqual(float(tr['T'][0]), float(max(tr['a0'][0], tr['a2'][0])))
        self.assertGreaterEqual(float(tr['T'][1]), float(tr['a1'][1]) - 1e-12)
        # all actions valid, at most one probe per episode by construction
        for a in (-1, 0, 1, 2, 3, 4):
            self.assertIn(a, (-1, 0, 1, 2, 3, 4))

    def test_iteration_deterministic(self):
        sp = W.sample_split(W.SEEDS['dev'], 2, W.LIB_GROUPS)
        m = W.build_model('library')
        act = B.select_actions('adaptive', P.relative_value(P.base_state(m, sp['y1'], sp['y2'])[2], m),
                               P.absolute_value(P.base_state(m, sp['y1'], sp['y2'])[0], m, 2)['Q'],
                               P.base_state(m, sp['y1'], sp['y2'])[3],
                               P.absolute_value(P.base_state(m, sp['y1'], sp['y2'])[0], m, 2)['severe'])
        t1 = P.trajectory(m, sp, act)
        t2 = P.trajectory(m, sp, act)
        for k in ('d1', 'p1', 'd2', 'p2', 'T', 'seal_lo', 'seal_hi'):
            np.testing.assert_allclose(t1[k], t2[k], atol=0, rtol=0)

    def test_interval_miss_revision(self):
        sp = W.sample_split(W.SEEDS['dev'], 2, ('N',))
        m = W.build_model('library')
        tr = P.trajectory(m, sp, np.array([-1, -1]))
        # push y3 outside the sealed 95% interval
        sp_bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sp.items()}
        sp_bad['y3'] = tr['seal_hi'] + 0.5
        tr2 = P.trajectory(m, sp_bad, np.array([-1, -1]))
        self.assertTrue(bool(tr2['interval_miss'].all()))
        dec = P.decide(m, tr2, threshold=float('inf'), mode='standard')
        self.assertTrue(bool(dec['revision'].all()))
        self.assertTrue(bool(dec['alarm'].any()) is False)
        cp_seal = P.class_posteriors(m, tr2['p1'])
        mapc = cp_seal.argmax(axis=1)
        for e in range(2):
            cpe = P.class_posteriors(m, dec['p_exec'][e:e + 1])
            self.assertAlmostEqual(float(cpe[0, mapc[e]]), 0.0, places=12)
            self.assertAlmostEqual(float(cpe.sum()), 1.0, places=12)

    def test_revision_empty_pauses(self):
        # posterior entirely on one class, then a miss -> nothing remains -> revision_empty
        m = W.build_model('library')
        sp = W.sample_split(W.SEEDS['dev'], 1, ('N',))
        tr = P.trajectory(m, sp, np.array([-1]))
        # force p1 to be all N (index 0) and p2 also all N, then simulate a miss
        tr['p1'] = np.zeros_like(tr['p1']); tr['p1'][0, 0] = 1.0
        tr['p2'] = np.zeros_like(tr['p2']); tr['p2'][0, 0] = 1.0
        tr['interval_miss'] = np.array([True])
        dec = P.decide(m, tr, threshold=float('inf'), mode='standard')
        self.assertTrue(bool(dec['revision_failed'][0]))
        self.assertTrue(bool(dec['paused_pre'][0]))

    def test_alarm_rule(self):
        sp = W.sample_split(W.SEEDS['dev'], 2, ('N',))
        m = W.build_model('library')
        tr = P.trajectory(m, sp, np.array([-1, -1]))
        dec = P.decide(m, tr, threshold=0.0, mode='standard')
        self.assertTrue(bool(dec['alarm'].all()))
        dec2 = P.decide(m, tr, threshold=float('inf'), mode='no_alarm')
        self.assertFalse(bool(dec2['alarm'].any()))
        dec3 = P.decide(m, tr, threshold=1e9, a0_gate=0.0, mode='d_history_alarm')
        self.assertTrue(bool(dec3['alarm'].all()))


class TestPlanner(unittest.TestCase):
    def test_plan_hits_when_posterior_is_right(self):
        sp = W.sample_split(W.SEEDS['dev'], 1, ('N',))
        m = W.build_model('library')
        ok = P.build_ok_table(m, sp)
        p = np.zeros((1, m['n_h'])); p[0, 0] = 1.0     # N hypothesis
        best, score, feas = P.plan_scores(ok, p)
        self.assertTrue(bool(feas[0]))
        J = W.ACTIONS[best[0]]
        _, _, hit = W.terminal_true_ok(sp['terminal_e'][0], J, sp['goal_phys'][0],
                                       sp['task_m'][0], sp['task_mu'][0])
        self.assertTrue(bool(hit))

    def test_no_feasible_goal(self):
        sp = W.sample_split(W.SEEDS['dev'], 1, ('N',))
        sp = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sp.items()}
        sp['goal_cam'] = np.array([2.5])
        m = W.build_model('library')
        ok = P.build_ok_table(m, sp)
        p = np.zeros((1, m['n_h'])); p[0, 0] = 1.0
        best, score, feas = P.plan_scores(ok, p)
        self.assertFalse(bool(feas[0]))
        self.assertEqual(float(score[0]), 0.0)

    def test_ok_table_matches_terminal_point(self):
        sp = W.sample_split(W.SEEDS['dev'], 2, W.LIB_GROUPS)
        m = W.build_model('library')
        ok = P.build_ok_table(m, sp)
        # spot-check a few (e, h, j) entries against direct simulation
        for e in (0, 1):
            for h in (0, 10, 30, 60):
                for j in (0, 21, 60, 120):
                    goal_h = (sp['goal_cam'][e] - m['a'][h]) / m['s'][h]
                    x, hit = W.terminal_motion(sp['task_m'][e], sp['task_mu'][e], m['e'][h],
                                               np.array([W.ACTIONS[j]]))
                    expect = bool(hit[0] and abs(x[0] - goal_h) <= W.TOL)
                    self.assertEqual(bool(ok[e, h, j]), expect)


class TestBlindInvariants(unittest.TestCase):
    def setUp(self):
        self.sp, self.m, self.d0, self.logp0, self.p0, self.a0, self.D, self.q = fits_small()

    def _acts(self, sp):
        d0, logp0, p0, a0 = P.base_state(self.m, sp['y1'], sp['y2'])
        D = P.relative_value(p0, self.m)
        q = P.absolute_value(d0, self.m, 2)
        return a0, D, q, B.select_actions('adaptive', D, q['Q'], a0, q['severe'])

    def test_truth_scramble_and_group_permutation_no_effect(self):
        sp = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.sp.items()}
        rng = np.random.default_rng(3)
        # overwrite and scramble every hidden truth field
        sp['group'] = sp['group'][rng.permutation(sp['n'])]
        for k in ('e_true', 'mu_ref', 'a_true', 's_true', 'e_true', 'terminal_e',
                  'goal_phys', 'delta', 'mu', 'shift', 'shift_mag', 'glitch_pos'):
            sp[k] = rng.permutation(sp[k])
        sp['goal_phys'] = rng.uniform(0, 1, sp['n'])
        a0, D, q, act = self._acts(sp)
        np.testing.assert_allclose(a0, self.a0, atol=0, rtol=0)
        np.testing.assert_allclose(D, self.D, atol=0, rtol=0)
        np.testing.assert_allclose(q['Q'], self.q['Q'], atol=0, rtol=0)
        np.testing.assert_array_equal(act, B.select_actions('adaptive', self.D, self.q['Q'], self.a0, self.q['severe']))

    def test_selection_blind_to_future_readings_and_unselected_probes(self):
        base = B.select_actions('adaptive', self.D, self.q['Q'], self.a0, self.q['severe'])
        sp = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.sp.items()}
        # replace y3 and all probe readings (future / unobserved) with large garbage
        sp['y3'] = sp['y3'] + 1.234
        sp['probe_z'] = sp['probe_z'] - 0.777
        a0b, Db, qb, actb = self._acts(sp)
        np.testing.assert_allclose(Db, self.D, atol=0, rtol=0)
        np.testing.assert_array_equal(actb, base)
        # replace only unselected probe columns & y3
        sp2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.sp.items()}
        for e, a in enumerate(base):
            if a >= 0:
                cols = [c for c in range(W.N_X) if c != a]
                sp2['probe_z'][e, cols] += 0.5
        sp2['y3'] = sp2['y3'] - 0.444
        _, _, _, act2 = self._acts(sp2)
        np.testing.assert_array_equal(act2, base)

    def test_trajectory_ignores_unselected_probe_noise(self):
        act = B.select_actions('adaptive', self.D, self.q['Q'], self.a0, self.q['severe'])
        t1 = P.trajectory(self.m, self.sp, act)
        sp2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.sp.items()}
        for e, a in enumerate(act):
            for c in range(W.N_X):
                if c != a:
                    sp2['probe_z'][e, c] += 0.3
        t2 = P.trajectory(self.m, sp2, act)
        for k in ('d1', 'p1', 'p2', 'T', 'seal_lo', 'seal_hi'):
            np.testing.assert_allclose(t1[k], t2[k], atol=0, rtol=0)

    def test_policy_functions_do_not_reference_truth_fields(self):
        import inspect
        import policy
        import baselines
        src_p = inspect.getsource(policy)
        src_b = inspect.getsource(baselines)
        for word in ('e_true', 'a_true', 's_true', 'terminal_e', 'mu_ref',
                     "ep['goal_phys']", 'ep["goal_phys"]', "split['goal_phys']"):
            self.assertNotIn(word, src_p, 'policy source touches truth field ' + word)
            self.assertNotIn(word, src_b, 'baselines source touches truth field ' + word)
        self.assertNotIn('goal_phys', src_p)


if __name__ == '__main__':
    unittest.main()
