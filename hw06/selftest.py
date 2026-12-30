"""HW-06 offline self-tests covering all required physical/causal/boundary invariants.

Covers:
  1. Anchor exact identity across N, W, S under nominal mu0=0.25.
  2. Low-signal friction mu=0.30 (~2.04 sigma deviation, not guaranteed 1-shot catch).
  3. Simultaneous camera scale S compressing the free_anchor deviation.
  4. Camera shift counterexamples (b=+0.20 rejected immediately; b=-0.20 caught by verification).
  5. Zero budget (budget=0): never emits a probe or spends cost.
  6. Abstain counts as miss in primary denominator; coverage tracked separately.
  7. Truth isolation (terminal_true ignores mu_ref; policy invariant to hidden labels/goals_true).
  8. Strict exclusive path guard rejects traversal, absolute path, and existing dirs.
"""
import math
import unittest
import numpy as np
from hw06 import common as CM
from hw06 import physics as PH
from hw06 import policy as P
from hw06 import tasks as T


class TestHW06(unittest.TestCase):

    def test_01_anchor_identity_across_old_hypotheses(self):
        m_n = PH.ref_probe_mean('free_anchor', PH.MU0, PH.E0, 0.0, 1.0)
        m_w = PH.ref_probe_mean('free_anchor', PH.MU0, 0.50, 0.0, 1.0)
        a_s, s_s = PH.camera_for_scale(0.50)
        m_s = PH.ref_probe_mean('free_anchor', PH.MU0, PH.E0, a_s, s_s)
        self.assertLess(abs(m_n - PH.L0), 1e-12)
        self.assertLess(abs(m_w - PH.L0), 1e-12)
        self.assertLess(abs(m_s - PH.L0), 1e-12)
        # Also verify nominal regular anchor impulse value
        self.assertAlmostEqual(PH.J_ANCHOR, 1.6424828766230715, places=10)

    def test_02_low_signal_mu_030(self):
        m_030 = PH.ref_probe_mean('free_anchor', 0.30, PH.E0, 0.0, 1.0)
        dev = abs(m_030 - PH.L0)
        self.assertAlmostEqual(m_030, PH.L0 * PH.MU0 / 0.30, places=12)
        z = dev / PH.SIGMA
        self.assertGreater(z, 2.0)
        self.assertLess(z, 2.1)  # ~2.037 sigma, confirms low-signal boundary

    def test_03_simultaneous_camera_scale_compresses_deviation(self):
        m_pure = PH.ref_probe_mean('free_anchor', 0.35, PH.E0, 0.0, 1.0)
        a_s, s_s = PH.camera_for_scale(0.52)
        m_scaled = PH.ref_probe_mean('free_anchor', 0.35, PH.E0, a_s, s_s)
        dev_pure = abs(m_pure - PH.L0)
        dev_scaled = abs(m_scaled - PH.L0)
        self.assertLess(s_s, 1.0)
        self.assertAlmostEqual(dev_scaled, s_s * dev_pure, places=12)
        self.assertLess(dev_scaled, dev_pure)

    def test_04_camera_shift_counterexamples_rejected(self):
        # Construct deterministic noiseless +0.20 and -0.20 pure camera shifts at step 20
        proto = T.load_protocol()
        for bias in (0.20, -0.20):
            seq = T.make_sequence(77701, 0, 'camera_shift', proto=proto)
            seq['tau'] = 20
            seq['shift_bias'] = bias
            seq['a_vec'] = np.where(np.arange(T.STEPS) >= 20, bias, 0.0)
            seq['s_vec'] = np.ones(T.STEPS)
            seq['e_vec'] = np.full(T.STEPS, PH.E0)
            seq['mu_ref_vec'] = np.full(T.STEPS, PH.MU0)
            seq['reg_noise'] = np.zeros(T.STEPS)
            seq['probe_noise'] = np.zeros((T.STEPS, len(T.PROBE_NAMES)))
            seq['offsets'] = np.zeros(T.STEPS)
            for t in range(T.STEPS):
                ym, _ = PH.ref_impact_reading(PH.MU0, PH.E0, seq['a_vec'][t], 1.0, PH.L0, PH.J0)
                seq['reg_means'][t] = ym
                seq['readings'][t] = ym
                seq['probe_means'][t] = {
                    pr: PH.ref_probe_mean(pr, PH.MU0, PH.E0, seq['a_vec'][t], 1.0)
                    for pr in T.PROBE_NAMES
                }
            seq['goal_cam'] = seq['a_vec'] + seq['goals']
            res = P.run_policy(seq, 'active_question_revise',
                               {'trig_z': 2.5, 'trig_consec': 2, 'c_ood': 2.0, 'c_ver': 3.0, 'budget': 1})
            sm = res['summary']
            self.assertTrue(sm['ood_flagged'], f'bias={bias} should flag OOD')
            self.assertTrue(sm['ood_unresolved'], f'bias={bias} should remain unresolved')
            self.assertFalse(sm['friction_attributed'], f'bias={bias} must NOT be attributed to friction')

    def test_05_zero_budget_spends_nothing(self):
        proto = T.load_protocol()
        seq = T.make_sequence(77702, 0, 'ref_friction', proto=proto)
        for m in ('old_bma', 'alarm_abstain', 'fixed_probe', 'pre_expanded_bma', 'active_question_revise'):
            res = P.run_policy(seq, m, {'budget': 0})
            self.assertEqual(res['summary']['probes_used'], 0)
            self.assertEqual(res['summary']['total_cost'], 0.0)
            self.assertTrue(all(r['probe'] == 'skip' for r in res['rows']))

    def test_06_abstain_counts_as_miss_in_denominator(self):
        proto = T.load_protocol()
        seq = T.make_sequence(77703, 0, 'ref_friction', proto=proto)
        # Force strong friction and zero noise so alarm_abstain triggers right after tau
        tau = seq['tau']
        seq['mu_ref_vec'] = np.where(np.arange(T.STEPS) >= tau, 0.38, PH.MU0)
        seq['reg_noise'] = np.zeros(T.STEPS)
        seq['probe_noise'] = np.zeros((T.STEPS, len(T.PROBE_NAMES)))
        for t in range(T.STEPS):
            ym, _ = PH.ref_impact_reading(seq['mu_ref_vec'][t], PH.E0, 0.0, 1.0, PH.L0, PH.J0)
            seq['reg_means'][t] = ym
            seq['readings'][t] = ym
            seq['probe_means'][t] = {
                pr: PH.ref_probe_mean(pr, seq['mu_ref_vec'][t], PH.E0, 0.0, 1.0)
                for pr in T.PROBE_NAMES
            }
        res = P.run_policy(seq, 'alarm_abstain', {'trig_z': 2.5, 'trig_consec': 2, 'c_ood': 2.0, 'budget': 1})
        sm = res['summary']
        self.assertTrue(sm['ood_flagged'])
        self.assertLess(sm['coverage_win5'], 1.0)
        win5_rows = [r for r in res['rows'] if tau <= r['step'] < tau + 5]
        # Every abstained step must have hit=False and contribute to fail_win5 denominator (len=5)
        self.assertEqual(len(win5_rows), 5)
        self.assertTrue(all(not r['hit'] for r in win5_rows if r['abstained']))
        self.assertAlmostEqual(sm['fail_win5'], 1.0 - sum(r['hit'] for r in win5_rows) / 5.0, places=12)

    def test_07_truth_isolation_invariants(self):
        proto = T.load_protocol()
        iso = P.isolation_tests(proto=proto)
        self.assertTrue(iso['terminal_invariant_to_mu_ref'])
        self.assertTrue(iso['policy_invariant_to_hidden_labels'])
        self.assertTrue(iso['passed'])

    def test_08_strict_path_guards(self):
        with self.assertRaises(ValueError):
            CM.check_path('../README.md')
        with self.assertRaises(ValueError):
            CM.check_path('C:/Windows/System32')
        with self.assertRaises(ValueError):
            CM.create_run('results/hw05r_02')  # wrong prefix
        with self.assertRaises(ValueError):
            CM.create_run('results/hw06_a/b')  # nested


if __name__ == '__main__':
    unittest.main(verbosity=2)
