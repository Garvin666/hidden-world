"""Public smoke tests for the dev1_core_algo snapshot (repo layout, no private data)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_r import binom_upper  # noqa: E402
from paired import generator as GEN  # noqa: E402
from paired import physics as PH  # noqa: E402
from paired import policies as POL  # noqa: E402


class TestPublicExamples(unittest.TestCase):
    def test_unit_noiseless(self):
        doc = json.loads((ROOT / 'examples' / 'unit_noiseless.json').read_text(encoding='utf-8'))
        self.assertTrue(doc['all_checks_pass'])
        g1 = doc['goals'][0]
        self.assertTrue(g1['intersection']['nonempty'])
        self.assertTrue(doc['goals'][1]['disjoint'])

    def test_shared_evidence_pair_replays(self):
        pairs = json.loads((ROOT / 'examples' / 'shared_evidence_pairs.json').read_text(encoding='utf-8'))
        self.assertEqual(len(pairs), 2)
        actions = []
        for ex in pairs:
            task = dict(ex['reasoning_input']['task'])
            ev = task['evidence']
            diag = POL.diagnose(ev)
            self.assertEqual(diag['labels']['best_hypothesis'], ex['diagnosis']['labels']['best_hypothesis'])
            self.assertEqual(diag['labels']['unresolved'], ex['diagnosis']['labels']['unresolved'])
            d = POL.decide('candidate_minimax', task, diag, params=ex['prediction']['params'])
            self.assertEqual(d['action'], ex['prediction']['action'], ex['example_id'])
            actions.append(d['action'])
        self.assertEqual(sorted(actions), ['execute', 'pause'])

    def test_goal_change_pair_actions_differ(self):
        doc = json.loads((ROOT / 'examples' / 'goal_change_pair.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(len(doc['variants']), 2)
        acts = [v['prediction']['action'] for v in doc['variants']]
        self.assertEqual(sorted(acts), ['execute', 'pause'])


class TestCoreMechanism(unittest.TestCase):
    def test_shared_evidence_and_task_independent_diagnosis(self):
        fam = GEN.make_family(20260101, 3)
        a, b = fam['public_A'], fam['public_B']
        self.assertEqual(a['evidence'], b['evidence'])
        self.assertEqual(a['evidence']['evidence_sha256'], b['evidence']['evidence_sha256'])
        da = POL.diagnose(a['evidence'])
        db = POL.diagnose(b['evidence'])
        self.assertEqual(da['labels'], db['labels'])

    def test_physics_edge(self):
        v = np.array([0.0, 0.5, 1.0, 2.0])
        x = PH.x_nowall(v, 0.25, 0.8, 10.0)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertTrue(np.all(x >= 0.0))
        self.assertAlmostEqual(PH.d_const(1.0, 0.25), PH.d_linear(1.0, 0.0, 0.25), places=9)

    def test_decision_guard_conditions(self):
        fam = GEN.make_family(20260101, 3)
        task = dict(fam['public_B'])
        diag = POL.diagnose(task['evidence'])
        paused = POL.decide('candidate_minimax', task, diag, params={'tau_minimax': 1.0001})
        self.assertEqual(paused['action'], 'pause')
        execd = POL.decide('candidate_minimax', task, diag, params={'tau_minimax': 0.0})
        self.assertIn(execd['action'], ('execute', 'pause'))

    def test_binomial_upper_sanity(self):
        self.assertGreater(binom_upper(0, 64), 0.0)
        self.assertLess(binom_upper(0, 64), 0.06)


class TestBridgePublicLayout(unittest.TestCase):
    def test_ledger_budget_and_lock(self):
        from bridge import harness as H
        lg = H.SessionLedger(session_id='pub-1', max_probes=1)
        r = lg.issue_probe(action_event_id='p1', frame_id='f1', impulse_ns=1.0)
        self.assertTrue(r['budget_charged'])
        r2 = lg.issue_probe(action_event_id='p1', frame_id='f1', impulse_ns=1.0)
        self.assertTrue(r2['duplicate'])
        self.assertEqual(lg.budget_used, 1)
        with self.assertRaises(H.BudgetExceededError):
            lg.issue_probe(action_event_id='p2', frame_id='f2', impulse_ns=1.0)
        ex = lg.issue_execute(action_event_id='e1', frame_id='f3', impulse_ns=1.0)
        self.assertFalse(ex['budget_charged'])
        lg_lock = H.SessionLedger(session_id='pub-2', max_probes=2, lock_alarm=True)
        with self.assertRaises(H.LockRejectedError):
            lg_lock.issue_probe(action_event_id='p1', frame_id='f1', impulse_ns=1.0)

    def test_three_method_contract(self):
        from bridge import harness as H
        model = H.ThreeMethodOnlyModel(H.AnalyticThreeMethodModel())
        with self.assertRaises(AttributeError):
            _ = model.predict_world
        task = H.TaskSpec(task_id='t', mass_kg=1.0, mu_base=0.25, goal_cam_m=0.5, tol_m=0.02,
                          deadline_s=1.4, wall_m=None)
        ok, p1, _ = H.reversed_candidate_check(model, [], task, [0.2, 0.5, 0.9])
        self.assertTrue(ok)
        self.assertEqual(len(p1), 3)

    def test_real_cv_localize_in_repo_layout(self):
        from bridge import harness as H
        with tempfile.TemporaryDirectory() as td:
            ws = H.CVFrameWorkspace(Path(td), seed=0)
            fm = ws.render(x_cam_m=0.35)
            fm2, obs = ws.localize_frame(fm)
            self.assertTrue(obs.valid, obs.reason)
            self.assertGreater(obs.sigma_cv_m, 0.0)


if __name__ == '__main__':
    unittest.main()
