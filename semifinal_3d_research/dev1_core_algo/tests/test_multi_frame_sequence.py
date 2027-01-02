"""Q4/05 multi-frame continuous CV sequence test.

Real Dev3 CV pipeline (opencv-headless renderer + OverheadCVFrontend, fixed copy) renders a
continuous sequence; the hardened SessionLedger must uphold, end to end:
  valid -> occluded (no history step) -> recovered (history resumes) -> lock (probe/execute
  refused, budget unchanged) -> execute terminal isolation (never a HistoryStep).

Run: python -B -X utf8 -m pytest tests/test_multi_frame_sequence.py -v
"""
import shutil as _shutil
import sys
import tempfile
import unittest
from pathlib import Path

R_DIR = Path(__file__).resolve().parents[1]
if str(R_DIR) not in sys.path:
    sys.path.insert(0, str(R_DIR))

from bridge import harness as H  # noqa: E402


class TestMultiFrameSequence(unittest.TestCase):
    def _workspace(self, tag):
        base = Path(tempfile.mkdtemp(prefix=f'hwseq-{tag}-'))
        self.addCleanup(lambda: _shutil.rmtree(base, ignore_errors=True))
        return H.CVFrameWorkspace(base / tag, seed=7)

    def test_valid_occluded_recovered_lock_execute(self):
        led = H.SessionLedger(session_id='sess-cv-seq', max_probes=8)
        ws = self._workspace('seq1')
        ts = 1.0
        history_positions = []

        def deliver(action_id, fid, phase, frame, obs, step_idx, ts_now):
            rc = (led.issue_probe(action_event_id=action_id, frame_id=fid, impulse_ns=1.0)
                  if phase == 'probe' else
                  (led.record_regular(action_event_id=action_id, frame_id=fid, impulse_ns=1.0)
                   if phase == 'regular' else
                   led.issue_execute(action_event_id=action_id, frame_id=fid, impulse_ns=1.0)))
            # FrameMeta is frozen; rebuild with the delivery phase/timestamp (image content
            # already localized from the rendered frame above).
            fm = H.FrameMeta(frame_id=fid, phase=phase, timestamp_s=ts_now, camera_id='overhead_0',
                             width_px=frame.width_px, height_px=frame.height_px)
            hs, ev = led.consume(action_event_id=action_id, step_idx=step_idx, frame=fm, obs=obs)
            return hs, ev

        # 1) valid probe observation -> history step
        ts = 1.0
        f1 = ws.render(x_cam_m=0.10, frame_id='s1_v1')
        _, o1 = ws.localize_frame(f1)
        self.assertTrue(o1.valid)
        hs1, ev1 = deliver('p1', 's1_v1', 'probe', f1, o1, 0, ts)
        self.assertIsNotNone(hs1)
        self.assertEqual(ev1['produces_history_step'], True)
        self.assertEqual(len(led.history), 1)
        history_positions.append(o1.y_hat_m)

        # 2) occluded frame -> invalid observation, NO history step, budget not refunded
        ts = 2.0
        f2 = ws.render(x_cam_m=None, occluded=True, frame_id='s1_occ')
        _, o2 = ws.localize_frame(f2)
        self.assertFalse(o2.valid)
        hs2, ev2 = deliver('p2', 's1_occ', 'probe', f2, o2, 1, ts)
        self.assertIsNone(hs2)
        self.assertEqual(ev2['produces_history_step'], False)
        self.assertEqual(len(led.history), 1)

        # 3) recovered frame -> history resumes; moving trajectory must NOT be fused
        ts = 3.0
        f3 = ws.render(x_cam_m=0.30, frame_id='s1_v3')
        _, o3 = ws.localize_frame(f3)
        self.assertTrue(o3.valid)
        hs3, ev3 = deliver('p3', 's1_v3', 'probe', f3, o3, 2, ts)
        self.assertIsNotNone(hs3)
        self.assertEqual(len(led.history), 2)
        self.assertGreater(float(o3.y_hat_m), history_positions[0] + 0.05)

        # 4) lock alarm: probe and execute refused, budget frozen
        led.lock_alarm = True
        budget_at_lock = led.budget_used
        with self.assertRaises(H.LockRejectedError):
            led.issue_probe(action_event_id='p4', frame_id='s1_v4', impulse_ns=1.0)
        with self.assertRaises(H.LockRejectedError):
            led.issue_execute(action_event_id='x1', frame_id='s1_x1', impulse_ns=1.0)
        self.assertEqual(led.budget_used, budget_at_lock)
        led.lock_alarm = False

        # 5) execute terminal isolation: terminal frame never becomes a history step
        ts = 4.0
        fx = ws.render(x_cam_m=0.35, frame_id='s1_x1')
        _, ox = ws.localize_frame(fx)
        hsx, evx = deliver('x1', 's1_x1', 'execute', fx, ox, 3, ts)
        self.assertIsNone(hsx)
        self.assertEqual(evx['produces_history_step'], False)
        self.assertEqual(len(led.history), 2)                    # unchanged by execute
        self.assertEqual(len(led.execute_outputs), 1)
        self.assertEqual(led.execute_outputs[0]['action_event_id'], 'x1')
        self.assertTrue(led.execute_outputs[0]['valid_terminal'])

        # blind three-way assertion
        self.assertEqual(len(led.history), 2)
        self.assertEqual(led.budget_used, budget_at_lock)        # lock-refused issues and the
        # execute never charge budget: 3 probes issued+consumed, nothing else touched it
        self.assertEqual(len(led.execute_outputs), 1)

    def test_moving_frames_fuse_is_refused_by_terminal_rule(self):
        """A multi-frame delivery whose terminal frame is moving must keep the terminal
        reading, never average the motion history into a fake stop position."""
        led = H.SessionLedger(session_id='sess-mv', max_probes=1)
        frames = [(H.FrameMeta(frame_id='m1', phase='probe', timestamp_s=1.0, camera_id='oh'),
                   H.CVObservation(frame_id='m1', y_hat_m=0.10, sigma_cv_m=0.01, valid=True)),
                  (H.FrameMeta(frame_id='m2', phase='probe', timestamp_s=2.0, camera_id='oh'),
                   H.CVObservation(frame_id='m2', y_hat_m=0.20, sigma_cv_m=0.01, valid=True)),
                  (H.FrameMeta(frame_id='m3', phase='probe', timestamp_s=3.0, camera_id='oh'),
                   H.CVObservation(frame_id='m3', y_hat_m=0.30, sigma_cv_m=0.01, valid=True))]
        fm, obs = led.resolve_terminal_frames(frames)
        self.assertEqual(fm.frame_id, 'm3')
        self.assertAlmostEqual(float(obs.y_hat_m), 0.30, places=9)

    def test_non_terminal_malformed_frame_rejected_p1_8(self):
        """Q4 P1-8: a malformed NON-terminal frame must be rejected, not silently averaged."""
        led = H.SessionLedger(session_id='sess-bad', max_probes=1)
        good = H.CVObservation(frame_id='g1', y_hat_m=0.30, sigma_cv_m=0.02, valid=True)
        bad_sigma = H.CVObservation(frame_id='b1', y_hat_m=0.30, sigma_cv_m=0.0, valid=True)
        bad_y = H.CVObservation(frame_id='b2', y_hat_m=float('nan'), sigma_cv_m=0.02, valid=True)
        fm1 = H.FrameMeta(frame_id='g1', phase='probe', timestamp_s=1.0, camera_id='oh')
        fm2 = H.FrameMeta(frame_id='b1', phase='probe', timestamp_s=2.0, camera_id='oh')
        fm3 = H.FrameMeta(frame_id='b2', phase='probe', timestamp_s=3.0, camera_id='oh')
        with self.assertRaises(H.InvalidReadingError):
            led.resolve_terminal_frames([(fm1, good), (fm2, bad_sigma)])
        with self.assertRaises(H.InvalidReadingError):
            led.resolve_terminal_frames([(fm1, good), (fm3, bad_y)])


if __name__ == '__main__':
    unittest.main()
