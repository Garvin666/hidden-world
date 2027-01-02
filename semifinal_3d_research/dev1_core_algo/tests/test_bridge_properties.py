"""Q4/05 property-based tests (hypothesis) for the hardened bridge.

Properties (each scoped to the branch where it physically holds):
  P1  renaming non-terminal frame_ids never changes the resolved (y, sigma) decision
  P2  permuting frames inside a STATIONARY window never changes the fused decision
      (fusion is set-valued: mean of ys, max of sigmas).  For moving sequences the
      terminal frame IS the max-timestamp frame, so permuting values legitimately
      changes which value is terminal -- only determinism is asserted there.
  P3  no fake precision: fusion branch sigma == max input sigma; terminal branch
      sigma == the terminal frame's own sigma (no averaging, no shrink claim)
  P4  duplicate receipts are idempotent for state (history/budget/consumed/frames)
  P5  NaN/Inf readings always rejected pre-float (injected cases, not from strategy)

Run: python -B -X utf8 -m pytest tests/test_bridge_properties.py -v
"""
import sys
import unittest
from pathlib import Path

R_DIR = Path(__file__).resolve().parents[1]
if str(R_DIR) not in sys.path:
    sys.path.insert(0, str(R_DIR))

from bridge import harness as H  # noqa: E402
from contracts.interface_v1 import CVObservation, FrameMeta  # noqa: E402

try:
    from hypothesis import given, strategies as st, settings
    HAVE_HYPOTHESIS = True
except ImportError:                      # honest fallback marker
    HAVE_HYPOTHESIS = False

FLOATS = st.floats(min_value=0.05, max_value=1.20, allow_nan=False, allow_infinity=False)
SIGMAS = st.floats(min_value=0.001, max_value=0.10, allow_nan=False, allow_infinity=False)
SMALL_OFFSETS = st.floats(min_value=-0.005, max_value=0.005, allow_nan=False, allow_infinity=False)


def _frames(ys, sigmas):
    out = []
    for i, (y, s) in enumerate(zip(ys, sigmas)):
        out.append((FrameMeta(frame_id=f'f{i}', phase='probe', timestamp_s=float(i) + 1.0,
                              camera_id='oh'),
                    CVObservation(frame_id=f'f{i}', y_hat_m=float(y), sigma_cv_m=float(s),
                                  valid=True)))
    return out


def _rename(frames):
    out = []
    for i, (f, o) in enumerate(frames):
        nf = FrameMeta(frame_id=f'z{i}', phase=f.phase, timestamp_s=f.timestamp_s,
                       camera_id=f.camera_id)
        no = CVObservation(frame_id=f'z{i}', y_hat_m=o.y_hat_m, sigma_cv_m=o.sigma_cv_m,
                           valid=o.valid, wall_detected=o.wall_detected,
                           confidence=o.confidence, reason=o.reason)
        out.append((nf, no))
    return out


if HAVE_HYPOTHESIS:
    class TestTerminalProperties(unittest.TestCase):
        @settings(max_examples=40, deadline=None)
        @given(st.lists(FLOATS, min_size=2, max_size=6), st.lists(SIGMAS, min_size=2, max_size=6))
        def test_rename_invariant_both_branches(self, ys, sigmas):
            n = min(len(ys), len(sigmas))
            ys, sigmas = ys[:n], sigmas[:n]
            led = H.SessionLedger(session_id='prop-r', max_probes=5)
            _, o1 = led.resolve_terminal_frames(_frames(ys, sigmas))
            led2 = H.SessionLedger(session_id='prop-n', max_probes=5)
            _, o2 = led2.resolve_terminal_frames(_rename(_frames(ys, sigmas)))
            self.assertEqual(float(o1.y_hat_m), float(o2.y_hat_m))
            self.assertEqual(float(o1.sigma_cv_m), float(o2.sigma_cv_m))
            self.assertEqual(o1.reason, o2.reason)

        @settings(max_examples=40, deadline=None)
        @given(FLOATS, st.lists(SMALL_OFFSETS, min_size=1, max_size=4),
               st.lists(SIGMAS, min_size=2, max_size=5))
        def test_permute_invariant_stationary_window(self, base, offsets, sigmas):
            """All values within motion_tol -> fusion decision must be set-valued."""
            n = min(len(offsets) + 1, len(sigmas))
            ys = [base] + [base + max(-0.019, min(0.019, off)) for off in offsets[:n - 1]]
            sig = sigmas[:n]
            import random as _random
            order = list(range(n))
            _random.Random(20261231).shuffle(order)
            led = H.SessionLedger(session_id='prop-p1', max_probes=5)
            _, o1 = led.resolve_terminal_frames(_frames(ys, sig))
            led2 = H.SessionLedger(session_id='prop-p2', max_probes=5)
            _, o2 = led2.resolve_terminal_frames(_frames([ys[i] for i in order],
                                                         [sig[i] for i in order]))
            self.assertEqual(o1.reason, 'stationary_window_fusion_no_sigma_gain')
            self.assertEqual(o2.reason, 'stationary_window_fusion_no_sigma_gain')
            self.assertAlmostEqual(float(o1.y_hat_m), float(o2.y_hat_m), places=6)
            self.assertAlmostEqual(float(o1.sigma_cv_m), float(o2.sigma_cv_m), places=6)
            # no fake precision in fusion branch
            self.assertGreaterEqual(float(o1.sigma_cv_m), max(sig) - 1e-6)

        @settings(max_examples=30, deadline=None)
        @given(st.lists(FLOATS, min_size=2, max_size=5), st.lists(SIGMAS, min_size=2, max_size=5))
        def test_moving_branch_deterministic_no_fake_precision(self, ys, sigmas):
            n = min(len(ys), len(sigmas))
            ys, sigmas = ys[:n], sigmas[:n]
            if max(ys) - min(ys) <= 0.02:
                return                      # stationary case covered by the other property
            led = H.SessionLedger(session_id='prop-m', max_probes=5)
            frames = _frames(ys, sigmas)
            fm, obs = led.resolve_terminal_frames(frames)
            # terminal frame = max timestamp; its own sigma is kept verbatim
            self.assertEqual(fm.timestamp_s, float(n))          # last index + 1
            self.assertAlmostEqual(float(obs.sigma_cv_m), round(sigmas[-1], 12), places=9)
            self.assertAlmostEqual(float(obs.y_hat_m), round(ys[-1], 12), places=9)
            self.assertNotEqual(obs.reason, 'stationary_window_fusion_no_sigma_gain')

    class TestInjectedInvalid(unittest.TestCase):
        def test_nan_inf_sigma_rejected(self):
            for bad in (float('nan'), float('inf'), -float('inf'), 0.0, -0.01):
                led = H.SessionLedger(session_id='bad', max_probes=1)
                frames = _frames([0.3, 0.3], [0.02, 0.02])
                fm2, _o2 = frames[1]
                frames[1] = (fm2, CVObservation(frame_id='f1', y_hat_m=0.3,
                                                sigma_cv_m=bad, valid=True))
                with self.assertRaises(H.InvalidReadingError):
                    led.resolve_terminal_frames(frames)

        def test_nan_y_on_valid_frame_rejected(self):
            led = H.SessionLedger(session_id='bad2', max_probes=1)
            frames = _frames([0.3, 0.3], [0.02, 0.02])
            fm2, _o2 = frames[1]
            frames[1] = (fm2, CVObservation(frame_id='f1', y_hat_m=float('nan'),
                                            sigma_cv_m=0.02, valid=True))
            with self.assertRaises(H.InvalidReadingError):
                led.resolve_terminal_frames(frames)

        def test_duplicate_receipt_idempotent(self):
            led = H.SessionLedger(session_id='dup', max_probes=2)
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
            led.consume(action_event_id='a1', step_idx=0,
                        frame=FrameMeta(frame_id='f1', phase='probe', timestamp_s=1.0,
                                        camera_id='oh'),
                        obs=CVObservation(frame_id='f1', y_hat_m=0.30, sigma_cv_m=0.02,
                                          valid=True))
            state1 = (len(led.history), led.budget_used, dict(led.consumed),
                      set(led.frame_ids_used))
            hs, _ev = led.consume(action_event_id='a1', step_idx=1,
                                  frame=FrameMeta(frame_id='f1', phase='probe', timestamp_s=2.0,
                                                  camera_id='oh'),
                                  obs=CVObservation(frame_id='f1', y_hat_m=0.30, sigma_cv_m=0.02,
                                                    valid=True))
            state2 = (len(led.history), led.budget_used, dict(led.consumed),
                      set(led.frame_ids_used))
            self.assertIsNone(hs)
            self.assertEqual(state1, state2)   # audit events may append; core state identical
else:
    class TestHypothesisMissing(unittest.TestCase):
        def test_hypothesis_not_installed(self):
            self.skipTest('hypothesis not installed; run seeded property suite instead')
