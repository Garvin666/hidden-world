"""Public Q3 smoke tests (sanitized, no private seeds/truth)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paired import worlds as W  # noqa: E402
from decision import source_effect as SE  # noqa: E402
from bridge import harness as H  # noqa: E402


class TestQ3Public(unittest.TestCase):
    def test_near_far_shared_evidence(self):
        des = W.build_near_far_design()
        ev = des['evidence']
        self.assertEqual(ev['evidence_sha256'], ev['evidence_sha256'])
        full, variants = SE.diagnose_variants(ev)
        self.assertTrue(full['ok'])
        near_task = {'goal_m': des['goals']['near'], 'tol_m': 0.05, 'mass_kg': 1.0,
                     'deadline_s': 1.4, 'same_track_as_slide': True}
        far_task = dict(near_task, goal_m=des['goals']['far'])
        near = SE.decide('candidate_source', full, near_task, evidence=ev, params={'tau': 0.5}, variants=variants)
        far = SE.decide('candidate_source', full, far_task, evidence=ev, params={'tau': 0.5}, variants=variants)
        self.assertEqual(near['action'], 'execute')
        self.assertEqual(far['action'], 'pause')

    def test_world_generation_has_no_mechanism_shortcut_fields(self):
        w = W.make_world(7, 0)
        self.assertNotIn('mechanism', w['public'])
        self.assertNotIn('truth', w['public'])
        self.assertIn('evidence_sha256', w['public']['evidence'])

    def test_execute_terminal_never_history(self):
        lg = H.SessionLedger(session_id='pub-q3', max_probes=1)
        lg.issue_execute(action_event_id='e1', frame_id='f1', impulse_ns=1.0)
        fm = H.FrameMeta(frame_id='f1', phase='execute', timestamp_s=1.0, camera_id='overhead_0')
        obs = H.CVObservation(frame_id='f1', y_hat_m=0.3, sigma_cv_m=0.01, valid=True,
                              wall_detected=False, confidence=1.0, reason='ok')
        hs, ev = lg.consume(action_event_id='e1', step_idx=0, frame=fm, obs=obs)
        self.assertIsNone(hs)
        self.assertEqual(len(lg.history), 0)
        self.assertEqual(len(lg.execute_outputs), 1)
        self.assertFalse(ev['produces_history_step'])

    def test_moving_video_last_frame_and_no_sigma_shrink(self):
        lg = H.SessionLedger(session_id='pub-q3b', max_probes=1)
        def frame(fid, ts):
            return H.FrameMeta(frame_id=fid, phase='probe', timestamp_s=ts, camera_id='overhead_0')
        def obs(fid, y):
            return H.CVObservation(frame_id=fid, y_hat_m=y, sigma_cv_m=0.01, valid=True,
                                   wall_detected=False, confidence=1.0, reason='ok')
        fm, op = lg.resolve_terminal_frames([(frame('a', 1.0), obs('a', 0.10)),
                                            (frame('b', 2.0), obs('b', 0.20)),
                                            (frame('c', 3.0), obs('c', 0.30))])
        self.assertEqual(fm.frame_id, 'c')
        self.assertAlmostEqual(op.y_hat_m, 0.30)
        fm2, op2 = lg.resolve_terminal_frames([(frame('d', 4.0), obs('d', 0.33)),
                                              (frame('e', 5.0), obs('e', 0.33))])
        self.assertAlmostEqual(op2.sigma_cv_m, 0.01)


if __name__ == '__main__':
    unittest.main()
