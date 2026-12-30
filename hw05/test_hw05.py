"""HW-05 automatic tests: information boundary, causality, budget, isolation and safety."""
import copy
import inspect
import os
import re
import tempfile
import unittest
from pathlib import Path
import numpy as np

from hw05 import world as W
from hw05 import stream as S
from hw05 import kinematics as K
from hw05 import belief as B
from hw05 import repair as R
from hw05 import design as D
from hw05 import detect as DT
from hw05 import evaluate as E
from hw05 import jsonio as IO
from hw05.config import (CFG, SIGMA, E0, L0, J0, M0, MU0, IMPULSES, PROBES,
                         PROBE_NAMES, TOL)


def _det1d(seq):
    out = DT.run_detector('bocpd_mix', {'theta': 0.3}, seq['readings'][None])
    return {k: out[k][0] for k in ('p_change', 'p_out', 'alarm', 'commit', 'suspicion', 'z')}


class TestInformationBoundary(unittest.TestCase):
    def test_equal_observation_moved_wall_and_action_sets(self):
        m, mu, e0, e1 = M0, MU0, E0, W.E1
        x0, _ = W.stop_one(m, mu, e0, J0, L0)
        x1, _ = W.stop_one(m, mu, e1, J0, L0)
        s = (e1 / e0) ** 2
        a = L0 * (1.0 - s)
        self.assertLess(abs(x1 - x0 - 0.2004220183486), 1e-9)
        # same wall: W and S readings agree for every hitting action
        dmax, n_hit = 0.0, 0
        for J in IMPULSES:
            xw, hw = W.stop_point(m, mu, e1, J, L0)
            if bool(np.ravel(hw)[0]):
                xs, hs = W.stop_point(m, mu, e0, J, L0)
                self.assertTrue(bool(np.ravel(hs)[0]))
                yW = float(np.ravel(xw)[0])
                yS = a + s * float(np.ravel(xs)[0])
                dmax = max(dmax, abs(yS - yW))
                n_hit += 1
        self.assertGreater(n_hit, 50)
        self.assertLess(dmax, 1e-9)
        # moved wall: separation equals (1-s)(L0-L')
        for Lp in (W.MOVE_LOW, W.MOVE_HIGH):
            emax = 0.0
            for J in IMPULSES:
                xw, hw = W.stop_point(m, mu, e1, J, Lp)
                xs, hs = W.stop_point(m, mu, e0, J, Lp)
                if bool(np.ravel(hw)[0]) and bool(np.ravel(hs)[0]):
                    yW = float(np.ravel(xw)[0])
                    yS = a + s * float(np.ravel(xs)[0])
                    emax = max(emax, abs((yS - yW) - (1.0 - s) * (L0 - Lp)))
            self.assertLess(emax, 1e-6)
        # old target 0.345: e0 and e1 success sets are disjoint
        _, _, ok0 = W.terminal(m, mu, e0, IMPULSES, 0.345)
        _, _, ok1 = W.terminal(m, mu, e1, IMPULSES, 0.345)
        self.assertTrue(bool(ok0.any()) and bool(ok1.any()))
        self.assertFalse(bool(np.any(ok0 & ok1)))
        # paired noise: shared draw yields bitwise identical readings
        rng = np.random.default_rng(85101)
        eps = rng.normal(0.0, SIGMA, 100)
        self.assertTrue(np.array_equal(x1 + eps, x1 + eps))
        self.assertLess(abs((a + s * x0) - x1), 1e-9)

    def test_blind_bound_and_calibration_offset(self):
        s = (W.E1 / E0) ** 2
        a = L0 * (1.0 - s)
        self.assertLess(abs(a - 0.1562130177514793), 1e-9)
        self.assertLess(abs(a / SIGMA - 3.471400394477318), 1e-6)
        # first reading distribution is identical for W, S and matched O
        space = B.StateSpace(M0, MU0, E0, L0, B.delta_grid('controlled'))
        fm = space.first_means
        self.assertLess(float(np.max(np.abs(fm[0] - fm[1]))), 1e-12)
        self.assertLess(float(np.max(np.abs(fm[0] - fm[2]))), 1e-12)
        p1 = space.posterior_first(0.05)
        self.assertAlmostEqual(float(p1.sum(1)[0]), 1.0 / 3.0, places=10)


class TestCausalityAndOrder(unittest.TestCase):
    def test_delete_future_observations_detectors(self):
        seq = S.make_sequence(85104, 8, 'change')
        readings = seq['readings'][None]
        T0 = 45
        fut = readings.copy()
        fut[:, T0:] += 3.0
        for name in DT.DETECTORS:
            params = DT.default_params()[name]
            full = DT.run_detector(name, params, readings)
            trunc = DT.run_detector(name, params, readings[:, :T0])
            corr = DT.run_detector(name, params, fut)
            for k in ('p_change', 'p_out', 'alarm', 'commit', 'suspicion', 'z'):
                self.assertTrue(np.array_equal(full[k][:, :T0], trunc[k]),
                                f'{name} {k} truncation changed the past')
                self.assertTrue(np.array_equal(full[k][:, :T0], corr[k][:, :T0]),
                                f'{name} {k} future corruption changed the past')

    def test_delete_future_observations_policy_trace(self):
        seq = S.make_sequence(85104, 8, 'change')
        det1d = _det1d(seq)
        tr1 = E.build_trace(seq, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                            np.random.default_rng(0))
        seq2 = copy.deepcopy(seq)
        seq2['readings'][46:] += 3.0
        seq2['probe_noise'][46:] += 3.0
        tr2 = E.build_trace(seq2, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                            np.random.default_rng(0))
        for t in range(46):
            a, b = tr1['steps'][t], tr2['steps'][t]
            self.assertEqual(a['probe'], b['probe'])
            self.assertEqual(a['probe_reading'], b['probe_reading'])
            self.assertTrue(np.array_equal(a['p_final'], b['p_final']))
            if a['dec'] is not None:
                self.assertEqual(a['dec']['best_rule'], b['dec']['best_rule'])
                self.assertEqual(a['dec']['trigger'], b['dec']['trigger'])
                self.assertEqual(a['dec']['undecided'], b['dec']['undecided'])
                self.assertAlmostEqual(a['dec']['improvement'], b['dec']['improvement'], places=14)

    def test_same_history_hidden_label_swap(self):
        seq = S.make_sequence(85104, 8, 'change')
        det1d = _det1d(seq)
        tr1 = E.build_trace(seq, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                            np.random.default_rng(0))
        twin = copy.deepcopy(seq)
        twin['world'] = S.TruthWorld(M0, MU0, E0, 0.52, L0)
        twin['e1'] = 0.52
        twin['delta'] = E0 - 0.52
        tr2 = E.build_trace(twin, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                            np.random.default_rng(0))
        for a, b in zip(tr1['steps'], tr2['steps']):
            self.assertEqual(a['probe'], b['probe'])
            self.assertEqual(a['probe_reading'], b['probe_reading'])
            self.assertTrue(np.array_equal(a['p_final'], b['p_final']))
            if a['dec'] is not None:
                self.assertEqual(a['dec']['best_rule'], b['dec']['best_rule'])
                self.assertEqual(a['dec']['trigger'], b['dec']['trigger'])
        # decisions do not depend on the hidden label; only scoring may differ
        r1 = E.apply_repair_trace(tr1, seq, 'targeted', 0.05)
        r2 = E.apply_repair_trace(tr2, twin, 'targeted', 0.05)
        for a, b in zip(r1['rows'], r2['rows']):
            self.assertEqual(a['rule'], b['rule'])
            self.assertEqual(a['committed'], b['committed'])
            self.assertEqual(a['old_action'], b['old_action'])
            self.assertEqual(a['new_action'], b['new_action'])
            self.assertTrue(np.allclose(a['posterior'], b['posterior'], atol=0, rtol=0))

    def test_probe_and_sequence_order_invariance(self):
        tr = D.sample_triples(85101, 1)[0]
        an = D.analyze_triple(tr)
        scores, p1 = an['scores'], an['p1']
        keys = {'mi': 'mi', 'sep': 'sep', 'single_task': 'value_single',
                'multi_task': 'value_multi'}
        for method, key in keys.items():
            ch = R.choose_probe_online(method, p1, scores, 0.05, 2, D.DEFAULT_SHALLOW)
            vals = [scores[q][key] for q in PROBE_NAMES]
            self.assertAlmostEqual(float(scores[ch][key]), max(vals), places=12)
            rev = max(list(reversed(PROBE_NAMES)), key=lambda q: scores[q][key])
            self.assertAlmostEqual(float(scores[rev][key]), max(vals), places=12)
        for method, li in (('proposed', 2), ('proposed_l0', 0)):
            ch = R.choose_probe_online(method, p1, scores, 0.05, 2, D.DEFAULT_SHALLOW)
            vals = [float(scores[q]['value_ctrl'][li]) for q in PROBE_NAMES]
            self.assertAlmostEqual(float(scores[ch]['value_ctrl'][li]), max(vals), places=12)
        # sequence order swap does not change per-sequence results for deterministic policy
        seqs = [S.make_sequence(85104, 0, 'stable'), S.make_sequence(85104, 8, 'change')]
        params = DT.default_params()
        _, tr_a = E.build_traces(seqs, params, 'bocpd_mix', 'proposed', 8, 0.05,
                                 D.DEFAULT_SHALLOW, 0.7, 85104)
        _, tr_b = E.build_traces(list(reversed(seqs)), params, 'bocpd_mix', 'proposed', 8,
                                 0.05, D.DEFAULT_SHALLOW, 0.7, 85104)
        ev_a = E.evaluate_traces(seqs, tr_a, 'targeted', 0.05)
        ev_b = E.evaluate_traces(list(reversed(seqs)), tr_b, 'targeted', 0.05)
        sa = {s['seq']: s for s in ev_a['stats']}
        sb = {s['seq']: s for s in ev_b['stats']}
        for k in sa:
            self.assertAlmostEqual(sa[k]['hit'], sb[k]['hit'], places=14)
            self.assertEqual(sa[k]['probe_count'], sb[k]['probe_count'])
            self.assertAlmostEqual(sa[k]['cost'], sb[k]['cost'], places=14)


class TestOnlineBoundaries(unittest.TestCase):
    def test_missing_reading_is_ignored(self):
        f = B.OnlineFilter(R.ONLINE_SPACE)
        for _ in range(5):
            f.step_regular(E.MU_STABLE)
        f.step_regular(np.nan)
        self.assertTrue(bool(np.all(np.isfinite(f.p))))
        self.assertAlmostEqual(float(f.p.sum()), 1.0, places=12)
        g = B.OnlineFilter(R.ONLINE_SPACE)
        for _ in range(5):
            g.step_regular(E.MU_STABLE)
        g.transition()
        self.assertTrue(np.allclose(f.p, g.p, atol=1e-15, rtol=0))

    def test_zero_budget(self):
        seqs = [S.make_sequence(85104, 0, 'stable'), S.make_sequence(85104, 8, 'change')]
        params = DT.default_params()
        _, traces = E.build_traces(seqs, params, 'bocpd_mix', 'proposed', 0, 0.05,
                                   D.DEFAULT_SHALLOW, 0.7, 85104)
        for tr in traces:
            self.assertEqual(tr['probe_count'], 0)
            self.assertEqual(tr['cost'], 0.0)
            self.assertTrue(all(st['probe'] == 'skip' for st in tr['steps']))
        ev = E.evaluate_traces(seqs, traces, 'targeted', 0.05)
        self.assertEqual(ev['metrics']['probe_count_mean'], 0.0)
        self.assertEqual(ev['metrics']['cost_mean'], 0.0)

    def test_last_step_probe_and_score(self):
        seq = S.make_sequence(85104, 8, 'change')
        n = len(seq['readings'])
        det1d = {'p_change': np.zeros(n), 'p_out': np.zeros(n),
                 'alarm': np.zeros(n, bool), 'commit': np.zeros(n, bool),
                 'suspicion': np.zeros(n, bool),
                 'z': (seq['readings'] - E.MU_STABLE) / SIGMA}
        det1d['alarm'][79] = True
        det1d['suspicion'][79] = True
        det1d['p_change'][79] = 1.0
        det1d['commit'][79] = True
        trace = E.build_trace(seq, det1d, 'lowconf', 8, 0.05, D.DEFAULT_SHALLOW, 1.01,
                              np.random.default_rng(0))
        self.assertTrue(trace['steps'][79]['eligible'])
        self.assertEqual(trace['steps'][79]['probe'], 'move_low')
        self.assertIsNotNone(trace['steps'][79]['probe_reading'])
        self.assertEqual(trace['probe_count'], 1)
        res = E.apply_repair_trace(trace, seq, 'targeted', 0.05)
        self.assertTrue(res['rows'][79]['scored'])
        self.assertEqual(res['stats']['n_scored'], 68)
        self.assertIsInstance(res['rows'][79]['hit_new'], bool)

    def test_budget_cap_cost_and_random_times(self):
        seqs = [S.make_sequence(85104, 0, 'stable'), S.make_sequence(85104, 8, 'change'),
                S.make_sequence(85104, 4, 'glitch')]
        params = DT.default_params()
        _, traces = E.build_traces(seqs, params, 'bocpd_mix', 'proposed', 2, 0.05,
                                   D.DEFAULT_SHALLOW, 0.7, 85104, method_code=0)
        for tr in traces:
            used = [st['probe'] for st in tr['steps'] if st['probe'] != 'skip']
            self.assertLessEqual(len(used), 2)
            self.assertEqual(tr['probe_count'], len(used))
            self.assertAlmostEqual(tr['cost'], float(sum(B.probe_cost(p, L0) for p in used)),
                                   places=12)
        _, trr = E.build_traces(seqs, params, 'bocpd_mix', 'random', 3, 0.05,
                                D.DEFAULT_SHALLOW, 0.7, 85104, method_code=1)
        for tr in trr:
            times = tr['random_times']
            self.assertLessEqual(len(times), 3)
            self.assertTrue(all(12 <= t < 80 for t in times))
            used = [st['step'] for st in tr['steps'] if st['probe'] != 'skip']
            self.assertTrue(set(used).issubset(set(times)))
            self.assertLessEqual(tr['probe_count'], 3)

    def test_contact_boundary_and_tolerance(self):
        for wall in (0.20, 0.55, 0.90):
            jc = np.sqrt(2.0 * M0 * M0 * MU0 * W.G * wall)
            js = np.array([jc * 0.999, jc * 1.001, jc + 1e-6])
            xt, ht, _, _ = W.motion(M0, MU0, E0, js, wall, W.READ_TIME)
            xk, hk = K.stop_x(M0, MU0, E0, js, wall)
            xf, hf = K.forward(M0, MU0, E0, js, wall, W.READ_TIME)
            self.assertTrue(np.array_equal(ht, hk))
            self.assertTrue(np.array_equal(ht, hf))
            self.assertLess(float(np.max(np.abs(xt - xk))), 1e-9)
            self.assertLess(float(np.max(np.abs(xt - xf))), 1e-9)
            self.assertFalse(bool(hk[0]))
            self.assertTrue(bool(hk[2]))
        xt, ht, _ = W.terminal(M0, MU0, E0, IMPULSES, 0.0)
        j = int(np.flatnonzero(ht)[0])
        xj = float(xt[j])
        _, _, ok_in = W.terminal(M0, MU0, E0, IMPULSES, xj + TOL - 1e-12)
        _, _, ok_out = W.terminal(M0, MU0, E0, IMPULSES, xj + TOL + 1e-9)
        self.assertTrue(bool(ok_in[j]))
        self.assertFalse(bool(ok_out[j]))


class TestDetectionMetrics(unittest.TestCase):
    def test_stable_false_alarm_and_glitch_window(self):
        stable = S.make_sequence(85104, 0, 'stable')
        glitch = S.make_sequence(85104, 4, 'glitch')
        tg = [e['step'] for e in glitch['events'] if e['type'] == 'glitch'][0]
        seqs = [stable, glitch]
        T = 80
        alarm = np.zeros((2, T), bool)
        commit = np.zeros((2, T), bool)
        susp = np.zeros((2, T), bool)
        alarm[0, 20] = True
        alarm[0, 21] = True
        commit[1, tg + 1] = True
        d = {'alarm': alarm, 'commit': commit, 'suspicion': susp,
             'p_change': alarm.astype(float), 'p_out': np.zeros((2, T)),
             'z': np.zeros((2, T))}
        m = DT.evaluate(seqs, {'x': d}, ['x'])['x']
        self.assertEqual(m['stable_steps'], 68 * 2)
        self.assertEqual(m['alarms_stable'], 2)
        self.assertAlmostEqual(m['far_per100'], 200.0 / 136.0)
        self.assertEqual(m['n_glitches'], 3)
        self.assertEqual(m['glitch_wrong_write'], 1)
        self.assertAlmostEqual(m['glitch_wrong_write_rate'], 1.0 / 3.0)

    def test_recovery_window_excluded_from_stable(self):
        rec = S.make_sequence(85104, 12, 'recover')
        tau = rec['events'][0]['step']
        tau2 = rec['events'][1]['step']
        alarm = np.zeros((1, 80), bool)
        alarm[0, tau2 + 2] = True
        alarm[0, tau2 + 3] = True
        d = {'alarm': alarm, 'commit': np.zeros((1, 80), bool),
             'suspicion': np.zeros((1, 80), bool), 'p_change': alarm.astype(float),
             'p_out': np.zeros((1, 80)), 'z': np.zeros((1, 80))}
        m = DT.evaluate([rec], {'x': d}, ['x'])['x']
        expected = sum(1 for t in range(12, 80) if rec['states'][t] == 'N'
                       and not (tau <= t <= tau + 2) and not (tau2 <= t <= tau2 + 2))
        self.assertEqual(m['stable_steps'], expected)
        self.assertEqual(m['alarms_stable'], 1)
        # the recovery event alarm at tau2+2 is a hit (within 3 steps)
        self.assertEqual(m['hits'], 1)
        self.assertEqual(m['delays'], [2])

    def test_single_bad_reading_does_not_persist(self):
        seq = S.make_sequence(85104, 4, 'glitch')
        readings = seq['readings'][None]
        out = DT.run_detector('bocpd_mix', {'theta': 0.3}, readings)
        tg = [e['step'] for e in seq['events'] if e['type'] == 'glitch'][0]
        self.assertGreater(float(out['p_out'][0, tg]), 0.3)
        self.assertFalse(bool(out['alarm'][0, tg + 4]))
        self.assertLess(float(out['p_out'][0, tg + 4]), float(out['p_out'][0, tg]))
        # filter returns to the stable state after normal readings
        f = B.OnlineFilter(R.ONLINE_SPACE)
        x0 = float(K.stop_x(M0, MU0, E0, J0, L0)[0])
        for _ in range(12):
            f.step_regular(x0)
        p_clean = R.posterior_from_filter(f).copy()
        f.step_regular(x0 + 0.20042201834862394)
        p_glitch = R.posterior_from_filter(f).copy()
        self.assertGreater(float(p_glitch[2].sum()), 0.0)
        for _ in range(10):
            f.step_regular(x0)
        p_after = R.posterior_from_filter(f).copy()
        self.assertGreater(float(p_after[2].sum()), 0.8)
        self.assertLess(float(p_after[0].sum() + p_after[1].sum()), 0.2)
        self.assertAlmostEqual(float(p_after.sum()), 1.0, places=12)
        self.assertGreater(float(p_clean[2].sum()), 0.99)

    def test_bad_reading_gate_blocks_commit(self):
        p = np.zeros((3, 12))
        p[0, 0] = 0.5
        p[1, 0] = 0.3
        p[2, 0] = 0.2
        dec = R.rule_decision(p, R.ONLINE_TABLES, 0.05, probe_taken=True, p_change=1.0,
                              p_out=0.9, probe_signal=True)
        self.assertFalse(dec['trigger'])
        model = R.default_model()
        res = R.decide_repair('targeted', p, R.ONLINE_TABLES, model, 0.05, True, 1.0, 0.9,
                              True, 0.0, 1, dec=dec)
        self.assertFalse(res['committed'])
        p2 = np.zeros((3, 12))
        p2[0, 0] = 0.8
        p2[1, 0] = 0.15
        p2[2, 0] = 0.05
        dec2 = R.rule_decision(p2, R.ONLINE_TABLES, 0.05, probe_taken=True, p_change=1.0,
                               p_out=0.1, probe_signal=True)
        self.assertTrue(dec2['trigger'])


class TestScoringIsolation(unittest.TestCase):
    def test_camera_calibration_not_used_for_truth_score(self):
        tw = S.TruthWorld(M0, MU0, E0, W.E1, L0)
        xt, ht, _ = tw.terminal_true('S', IMPULSES, 0.0, 1.0, 0.25)
        j = int(np.flatnonzero(ht)[0])
        goal = float(xt[j])
        x, h, ok = tw.terminal_true('S', IMPULSES, goal, 1.0, 0.25)
        self.assertTrue(bool(h[j]) and bool(ok[j]))
        # camera reading is shifted but truth score is unchanged
        a, s = tw.cam_for('S')
        y = a + s * float(x[j])
        self.assertGreater(abs(y - goal), 0.05)
        tw2 = S.TruthWorld(M0, MU0, E0, W.E1, L0, kind='camera_bias', cam_bias=0.25)
        x2, h2, ok2 = tw2.terminal_true('S', IMPULSES, goal, 1.0, 0.25)
        self.assertTrue(np.array_equal(ok, ok2))
        self.assertTrue(np.array_equal(x, x2))
        # online cache scores from true terminal position, not camera reading
        seq = None
        for idx in (8, 9, 10, 11):
            cand = S.make_sequence(85104, idx, 'change')
            if 'S' in cand['states']:
                seq = cand
                break
        self.assertIsNotNone(seq)
        cache = E.seq_cache(seq)
        t = next(t for t in range(12, 80) if seq['states'][t] == 'S')
        _, _, ok_t = seq['world'].terminal_true('S', IMPULSES, seq['goals'][t],
                                                seq['task_m'][t], seq['task_mu'][t])
        self.assertTrue(np.array_equal(cache['true_ok'][t], np.asarray(ok_t).reshape(-1)))

    def test_policy_modules_do_not_import_truth_or_scoring(self):
        banned = {'world', 'stream', 'evaluate', 'detect', 'hw04', 'audit'}
        for mod in (B, R, K, D):
            src = inspect.getsource(mod)
            imports = re.findall(r'^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\., ]+))',
                                 src, re.M)
            for a, b in imports:
                names = [a] if a else [x.strip() for x in b.split(',')]
                for nm in names:
                    parts = nm.split('.')
                    self.assertFalse(any(pt in banned for pt in parts),
                                     f'{mod.__name__} imports {nm}')

    def test_verification_data_cannot_flow_back(self):
        seq = S.make_sequence(85104, 8, 'change')
        det1d = _det1d(seq)
        tr1 = E.build_trace(seq, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                            np.random.default_rng(3))
        # verification draws (ruler, stop prediction) must not change policy choices
        seq2 = copy.deepcopy(seq)
        for k in ('ruler_x', 'ruler_eps', 'stop_wall', 'stop_J'):
            seq2[k] = np.zeros_like(seq[k]) + 0.5
        tr2 = E.build_trace(seq2, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                            np.random.default_rng(3))
        for a, b in zip(tr1['steps'], tr2['steps']):
            self.assertEqual(a['probe'], b['probe'])
            self.assertEqual(a['probe_reading'], b['probe_reading'])
            self.assertTrue(np.array_equal(a['p_final'], b['p_final']))
            if a['dec'] is not None:
                self.assertEqual(a['dec']['best_rule'], b['dec']['best_rule'])
                self.assertEqual(a['dec']['trigger'], b['dec']['trigger'])
        r1 = E.apply_repair_trace(tr1, seq, 'targeted', 0.05)
        r2 = E.apply_repair_trace(tr2, seq2, 'targeted', 0.05)
        for a, b in zip(r1['rows'], r2['rows']):
            self.assertEqual(a['committed'], b['committed'])
            self.assertEqual(a['rule'], b['rule'])
            self.assertEqual(a['new_action'], b['new_action'])
            self.assertEqual(a['old_action'], b['old_action'])
            self.assertEqual(a['model'], b['model'])
        # changing the new task spec changes the planned action but not the diagnosis
        seq_t = copy.deepcopy(seq)
        for k in ('goals', 'task_m', 'task_mu'):
            seq_t[k] = np.zeros_like(seq[k]) + 0.5
        r_t = E.apply_repair_trace(tr1, seq_t, 'targeted', 0.05)
        for a, b in zip(r1['rows'], r_t['rows']):
            self.assertEqual(a['committed'], b['committed'])
            self.assertEqual(a['rule'], b['rule'])
            self.assertEqual(a['model'], b['model'])
        self.assertTrue(any(a['new_action'] != b['new_action']
                            for a, b in zip(r1['rows'], r_t['rows'])))
        # scoring itself does change when the task or the hidden world changes
        seq_g = copy.deepcopy(seq)
        seq_g['goals'] = np.full(80, 0.5)
        self.assertFalse(np.array_equal(E.seq_cache(seq)['true_ok'],
                                        E.seq_cache(seq_g)['true_ok']))
        w_seq = None
        for idx in (8, 9, 10, 11):
            cand = S.make_sequence(85104, idx, 'change')
            if 'W' in cand['states']:
                w_seq = cand
                break
        self.assertIsNotNone(w_seq)
        w2 = copy.deepcopy(w_seq)
        w2['world'] = S.TruthWorld(M0, MU0, E0, 0.52, L0)
        w2['e1'] = 0.52
        self.assertFalse(np.array_equal(E.seq_cache(w_seq)['true_ok'],
                                        E.seq_cache(w2)['true_ok']))

    def test_high_confidence_uses_pre_anomaly_probability(self):
        seq = S.make_sequence(85104, 8, 'change')
        det1d = _det1d(seq)
        trace = E.build_trace(seq, det1d, 'proposed', 8, 0.05, D.DEFAULT_SHALLOW, 0.7,
                              np.random.default_rng(4))
        res = E.apply_repair_trace(trace, seq, 'targeted', 0.05)
        cache = E.seq_cache(seq)
        for t in (20, 40, 60, 79):
            row = res['rows'][t]
            p_prev = trace['steps'][t]['p_prev']
            ok_e = cache['hit_e'][t][:, row['old_action']]
            prob = (float(p_prev[2].sum()) * ok_e[0] + float(p_prev[1].sum()) * ok_e[0]
                    + float(p_prev[0] @ ok_e[1:]))
            self.assertAlmostEqual(row['old_hit_prob'], prob, places=12)

    def test_paired_bootstrap_reproducible(self):
        a = [0.9, 0.95, 0.8, 0.85, 0.9, 0.7, 0.75, 0.8]
        b = [0.8, 0.9, 0.7, 0.8, 0.85, 0.6, 0.7, 0.7]
        groups = ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']
        r1 = E.paired_bootstrap(a, b, groups, n_boot=200, seed=85108)
        r2 = E.paired_bootstrap(a, b, groups, n_boot=200, seed=85108)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1['diff'], float(np.mean(np.array(a) - np.array(b))))
        self.assertLessEqual(r1['lo'], r1['diff'] + 1e-12)
        self.assertGreaterEqual(r1['hi'], r1['diff'] - 1e-12)
        r0 = E.paired_bootstrap(a, a, groups, n_boot=50, seed=85108)
        self.assertEqual(r0['diff'], 0.0)
        self.assertEqual(r0['lo'], 0.0)
        self.assertEqual(r0['hi'], 0.0)


class TestOutputSafety(unittest.TestCase):
    def test_output_refuses_overwrite_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'results').mkdir()
            old = os.getcwd()
            try:
                os.chdir(root)
                p = W.output('hw05_t1', root=root)
                self.assertTrue(p.is_dir())
                self.assertEqual(p.resolve().parent, (root / 'results').resolve())
                with self.assertRaises(ValueError):
                    W.output('hw05_t1', root=root)
                with self.assertRaises(ValueError):
                    W.output('hw04_t1', root=root)
                with self.assertRaises(ValueError):
                    W.output('hw05_', root=root)
                with self.assertRaises(ValueError):
                    W.output('hw05_../escape', root=root)
                with self.assertRaises(ValueError):
                    W.output('hw05_a/b', root=root)
                with self.assertRaises(ValueError):
                    W.output('hw05_c:name', root=root)
                IO.dump(p / 'x.json', {'a': 1})
                with self.assertRaises(FileExistsError):
                    IO.dump(p / 'x.json', {'a': 2})
                with self.assertRaises(FileExistsError):
                    W.dump(p / 'x.json', {'a': 3})
                link = root / 'results' / 'hw05_link'
                made = False
                try:
                    import _winapi
                    _winapi.CreateJunction(str(p), str(link))
                    made = True
                except (ImportError, AttributeError, OSError):
                    try:
                        os.symlink(p, link, target_is_directory=True)
                        made = W._is_link(link)
                    except (OSError, NotImplementedError):
                        made = False
                if made:
                    with self.assertRaises(ValueError):
                        W.output('hw05_link', root=root)
            finally:
                os.chdir(old)


if __name__ == '__main__':
    unittest.main()
