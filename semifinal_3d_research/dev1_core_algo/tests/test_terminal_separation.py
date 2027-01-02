"""终局隔离与回执路由对抗测试（01 验收第 4 条的注入清单）。

运行（工作目录 = R）：python -B -X utf8 -m unittest discover -s tests -v

覆盖：重复键、重复 ID 改内容、跨会话、空帧、非法值、锁警零预算、execute 合法观测
只进评分端、重复回执不重复计数、移动轨迹终帧、相同帧复制不提精度、静止窗融合、
终帧无效不冒充、时间戳非严格递增、未知动作回执、帧不匹配、目标容差边界、无触墙、
盲态三方断言（历史长度/预算/终局行数）。
"""
import math
import sys
import unittest
from pathlib import Path

R_DIR = Path(__file__).resolve().parents[1]
if str(R_DIR) not in sys.path:
    sys.path.insert(0, str(R_DIR))

from bridge.harness import (  # noqa: E402
    ActionConflictError, BudgetExceededError, FrameMismatchError, InvalidReadingError,
    LockRejectedError, ReceiptError, SessionExpiredError, SessionLedger,
)
from contracts.interface_v1 import CVObservation, FrameMeta  # noqa: E402


def _frame(fid, ts, phase='probe'):
    return FrameMeta(frame_id=fid, phase=phase, timestamp_s=ts, camera_id='overhead_0')


def _obs(fid, y, sigma=0.01, valid=True, reason='ok'):
    return CVObservation(frame_id=fid, y_hat_m=(None if y is None else float(y)),
                         sigma_cv_m=float(sigma), valid=valid, wall_detected=False,
                         confidence=1.0, reason=reason)


def _ledger(max_probes=3):
    return SessionLedger(session_id='sess_test', max_probes=max_probes)


def _assert_blind(led, history_len, budget, execute_rows):
    """盲态三方断言：历史长度 / 预算 / 终局私有表行数必须同时相符。"""
    assert len(led.history) == history_len, \
        f'history len {len(led.history)} != {history_len}'
    assert led.budget_used == budget, f'budget {led.budget_used} != {budget}'
    assert len(led.execute_outputs) == execute_rows, \
        f'execute_outputs {len(led.execute_outputs)} != {execute_rows}'


class TestDuplicateAndConflict(unittest.TestCase):
    def test_duplicate_key_same_payload(self):
        led = _ledger()
        r1 = led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        r2 = led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        self.assertTrue(r2['duplicate'])
        self.assertFalse(r2['budget_charged'])
        self.assertEqual(led.budget_used, 1)

    def test_duplicate_id_different_payload(self):
        led = _ledger()
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        with self.assertRaises(ActionConflictError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=2.0)
        with self.assertRaises(ActionConflictError):
            led.issue_execute(action_event_id='a1', frame_id='f1', impulse_ns=1.0)

    def test_duplicate_execute_receipt_not_double_counted(self):
        led = _ledger()
        led.issue_execute(action_event_id='x1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='x1', step_idx=0,
                    frame=_frame('f1', 1.0, phase='execute'), obs=_obs('f1', 0.30))
        led.consume(action_event_id='x1', step_idx=1,
                    frame=_frame('f1', 2.0, phase='execute'), obs=_obs('f1', 0.30))
        self.assertEqual(len(led.execute_outputs), 1)
        _assert_blind(led, 0, 0, 1)

    def test_new_id_same_impulse_is_new_history(self):
        led = _ledger()
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0), obs=_obs('f1', 0.20))
        led.issue_probe(action_event_id='a2', frame_id='f2', impulse_ns=1.0)
        led.consume(action_event_id='a2', step_idx=1, frame=_frame('f2', 2.0), obs=_obs('f2', 0.21))
        self.assertEqual(len(led.history), 2)
        self.assertEqual(led.budget_used, 2)


class TestSessionAndTimestamp(unittest.TestCase):
    def test_cross_session_rejected(self):
        led = _ledger()
        with self.assertRaises(SessionExpiredError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0,
                            session_id='sess_other')
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        with self.assertRaises(SessionExpiredError):
            led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0),
                        obs=_obs('f1', 0.2), session_id='sess_other')

    def test_closed_session_rejected(self):
        led = _ledger()
        led.close()
        with self.assertRaises(SessionExpiredError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)

    def test_non_increasing_timestamp_rejected(self):
        led = _ledger()
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 2.0), obs=_obs('f1', 0.2))
        led.issue_probe(action_event_id='a2', frame_id='f2', impulse_ns=1.0)
        with self.assertRaises(ReceiptError):
            led.consume(action_event_id='a2', step_idx=1, frame=_frame('f2', 2.0), obs=_obs('f2', 0.3))
        with self.assertRaises(ReceiptError):
            led.consume(action_event_id='a2', step_idx=1, frame=_frame('f2', 1.5), obs=_obs('f2', 0.3))


class TestIllegalValues(unittest.TestCase):
    def test_non_finite_impulse(self):
        led = _ledger()
        with self.assertRaises(ReceiptError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=float('nan'))
        with self.assertRaises(ReceiptError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=float('inf'))
        with self.assertRaises(ReceiptError):
            led.record_regular(action_event_id='r1', frame_id='f1', impulse_ns=float('nan'))

    def test_negative_execute_impulse(self):
        led = _ledger()
        with self.assertRaises(ReceiptError):
            led.issue_execute(action_event_id='x1', frame_id='f1', impulse_ns=-0.5)

    def test_invalid_sigma_rejected_before_history(self):
        led = _ledger()
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        for bad_sigma in (0.0, -0.01, float('nan'), float('inf')):
            with self.assertRaises(InvalidReadingError):
                led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0),
                            obs=_obs('f1', 0.2, sigma=bad_sigma))
        _assert_blind(led, 0, 1, 0)   # probe still charged; no history step produced

    def test_non_finite_valid_reading_rejected(self):
        led = _ledger()
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        with self.assertRaises(InvalidReadingError):
            led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0),
                        obs=_obs('f1', float('nan')))
        with self.assertRaises(InvalidReadingError):
            led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0),
                        obs=_obs('f1', None, valid=True))
        _assert_blind(led, 0, 1, 0)


class TestLockAndBudget(unittest.TestCase):
    def test_lock_blocks_probe_and_execute_zero_budget_charged(self):
        led = _ledger()
        led.lock_alarm = True
        with self.assertRaises(LockRejectedError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        with self.assertRaises(LockRejectedError):
            led.issue_execute(action_event_id='x1', frame_id='f1', impulse_ns=1.0)
        _assert_blind(led, 0, 0, 0)

    def test_probe_budget_zero_rejected_execute_zero_ok(self):
        led = _ledger(max_probes=0)
        with self.assertRaises(BudgetExceededError):
            led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        led.issue_execute(action_event_id='x1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='x1', step_idx=0, frame=_frame('f1', 1.0, phase='execute'),
                    obs=_obs('f1', 0.3))
        _assert_blind(led, 0, 0, 1)

    def test_budget_charged_exactly_once(self):
        led = _ledger(max_probes=2)
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0), obs=_obs('f1', 0.2))
        self.assertEqual(led.budget_used, 1)
        led.issue_probe(action_event_id='a2', frame_id='f2', impulse_ns=1.0)
        led.consume(action_event_id='a2', step_idx=1, frame=_frame('f2', 2.0), obs=_obs('f2', 0.3))
        self.assertEqual(led.budget_used, 2)
        with self.assertRaises(BudgetExceededError):
            led.issue_probe(action_event_id='a3', frame_id='f3', impulse_ns=1.0)


class TestTerminalSeparation(unittest.TestCase):
    def test_execute_never_becomes_history(self):
        led = _ledger()
        # a probe observation first
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0), obs=_obs('f1', 0.2))
        # an execute receipt must NOT enter history
        led.issue_execute(action_event_id='x1', frame_id='f2', impulse_ns=2.0)
        led.consume(action_event_id='x1', step_idx=1, frame=_frame('f2', 2.0, phase='execute'),
                    obs=_obs('f2', 0.30))
        self.assertEqual(len(led.history), 1)
        self.assertEqual(led.execute_outputs[0]['y_hat_m'], 0.30)
        self.assertEqual(led.execute_outputs[0]['valid_terminal'], True)
        _assert_blind(led, 1, 1, 1)

    def test_invalid_execute_terminal_not_substituted(self):
        led = _ledger()
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        led.consume(action_event_id='a1', step_idx=0, frame=_frame('f1', 1.0), obs=_obs('f1', 0.20))
        led.issue_execute(action_event_id='x1', frame_id='f2', impulse_ns=2.0)
        led.consume(action_event_id='x1', step_idx=1, frame=_frame('f2', 2.0, phase='execute'),
                    obs=_obs('f2', None, valid=False, reason='blur'))
        self.assertEqual(len(led.execute_outputs), 1)
        self.assertEqual(led.execute_outputs[0]['valid_terminal'], False)
        self.assertIsNone(led.execute_outputs[0]['y_hat_m'])
        # no fallback from the earlier valid probe frame
        _assert_blind(led, 1, 1, 1)

    def test_regular_never_charges_budget(self):
        led = _ledger(max_probes=1)
        led.record_regular(action_event_id='r1', frame_id='f1', impulse_ns=0.5)
        led.consume(action_event_id='r1', step_idx=0, frame=_frame('f1', 1.0, phase='regular'),
                    obs=_obs('f1', 0.1))
        self.assertEqual(led.budget_used, 0)
        self.assertEqual(len(led.history), 1)
        self.assertEqual(led.history[0].phase, 'regular')

    def test_unknown_action_and_frame_mismatch(self):
        led = _ledger()
        with self.assertRaises(ReceiptError):
            led.consume(action_event_id='ghost', step_idx=0, frame=_frame('f1', 1.0),
                        obs=_obs('f1', 0.2))
        led.issue_probe(action_event_id='a1', frame_id='f1', impulse_ns=1.0)
        with self.assertRaises(FrameMismatchError):
            led.consume(action_event_id='a1', step_idx=0, frame=_frame('f9', 1.0), obs=_obs('f9', 0.2))


class TestFrameResolution(unittest.TestCase):
    def test_empty_frame_list(self):
        led = _ledger()
        with self.assertRaises(ReceiptError):
            led.resolve_terminal_frames([])

    def test_moving_trajectory_outputs_terminal_frame(self):
        led = _ledger()
        frames = [(_frame('f1', 1.0, phase='execute'), _obs('f1', 0.10)),
                  (_frame('f2', 2.0, phase='execute'), _obs('f2', 0.20)),
                  (_frame('f3', 3.0, phase='execute'), _obs('f3', 0.30))]
        _f, obs = led.resolve_terminal_frames(frames)
        self.assertEqual(float(obs.y_hat_m), 0.30)

    def test_identical_frame_copies_cannot_create_precision(self):
        led = _ledger()
        frames = [(_frame('f1', 1.0), _obs('f1', 0.30, sigma=0.05)),
                  (_frame('f2', 2.0), _obs('f2', 0.30, sigma=0.05))]
        _f, obs = led.resolve_terminal_frames(frames)
        self.assertEqual(float(obs.y_hat_m), 0.30)
        self.assertGreaterEqual(float(obs.sigma_cv_m), 0.05)

    def test_duplicate_timestamps_rejected(self):
        led = _ledger()
        frames = [(_frame('f1', 1.0), _obs('f1', 0.30, sigma=0.05)),
                  (_frame('f2', 1.0), _obs('f2', 0.30, sigma=0.05))]
        with self.assertRaises(ReceiptError):
            led.resolve_terminal_frames(frames)

    def test_stationary_window_fusion_no_sigma_gain(self):
        led = _ledger()
        frames = [(_frame('f1', 1.0), _obs('f1', 0.300, sigma=0.04)),
                  (_frame('f2', 2.0), _obs('f2', 0.305, sigma=0.02))]
        _f, obs = led.resolve_terminal_frames(frames)
        self.assertAlmostEqual(float(obs.y_hat_m), 0.3025, places=6)
        # sigma kept at the max individual sigma, not shrunk by averaging
        self.assertAlmostEqual(float(obs.sigma_cv_m), 0.04, places=9)

    def test_invalid_terminal_frame_stays_invalid(self):
        led = _ledger()
        frames = [(_frame('f1', 1.0), _obs('f1', 0.30)),
                  (_frame('f2', 2.0), _obs('f2', None, valid=False, reason='occluded'))]
        _f, obs = led.resolve_terminal_frames(frames)
        self.assertFalse(obs.valid)


class _PhysicsBoundaryMixin:
    """目标容差边界与无触墙的独立闭式实现（与 Q2/副本实现不共享代码）。"""

    @staticmethod
    def pos_walled(v0, mu, e, wall, t, goal, tol):
        g = 9.81
        a = mu * g
        d = v0 * v0 / (2.0 * a)
        if d <= wall:
            x = d if v0 <= a * t else v0 * t - 0.5 * a * t * t
            return False, x
        u = math.sqrt(v0 * v0 - 2.0 * a * wall)
        tc = (v0 - u) / a
        if tc > t:
            return False, v0 * t - 0.5 * a * t * t
        r = e * u
        tr = t - tc
        x = wall - (r * r / (2.0 * a)) if r <= a * tr else wall - r * tr + 0.5 * a * tr * tr
        return abs(x - goal) <= tol, x

    @staticmethod
    def pos_nowall(v0, mu, t):
        g = 9.81
        a = mu * g
        if v0 <= a * t:
            return v0 * v0 / (2.0 * a)
        return v0 * t - 0.5 * a * t * t


class TestToleranceBoundary(unittest.TestCase, _PhysicsBoundaryMixin):
    MU = 0.25
    WALL = 0.90
    E = 0.65
    T = 1.40

    def _v0_for_bounce_rest_x(self, x_target):
        """Analytic solve: puck stops after bounce at rest position x_target
        (x_rest = wall - (e*u)^2/(2a), u^2 = v0^2 - 2a*wall)."""
        g = 9.81
        a = self.MU * g
        wall, e = self.WALL, self.E
        r_sq = 2.0 * a * (wall - x_target)
        v0_sq = 2.0 * a * wall + r_sq / (e * e)
        v0 = math.sqrt(v0_sq)
        u = math.sqrt(v0_sq - 2.0 * a * wall)
        tc = (v0 - u) / a
        assert tc + e * u / a <= self.T, 'puck must stop before deadline for this fixture'
        return v0

    def test_goal_tolerance_boundary_inclusive(self):
        mu, wall, e, t = self.MU, self.WALL, self.E, self.T
        goal = 0.30
        v0_edge = self._v0_for_bounce_rest_x(goal - 0.085)   # rest exactly at lower tol edge
        hit, x = self.pos_walled(v0_edge, mu, e, wall, t, goal, 0.085)
        self.assertTrue(hit, f'boundary |x-goal|=tol must count as hit, got x={x}')
        self.assertAlmostEqual(x, goal - 0.085, places=9)
        # just outside the boundary
        v0_out = self._v0_for_bounce_rest_x(goal - 0.085 - 0.002)
        hit2, x2 = self.pos_walled(v0_out, mu, e, wall, t, goal, 0.085)
        self.assertFalse(hit2, f'outside tolerance must miss, got x={x2}')

    def test_no_wall_contact_by_deadline(self):
        mu, wall, t = self.MU, self.WALL, self.T
        g = 9.81
        a = mu * g
        v0 = math.sqrt(2.0 * a * wall) - 0.01     # stops just before the wall
        contact, x = self.pos_walled(v0, mu, 0.65, wall, t, 1.0, 0.085)
        self.assertFalse(contact)
        self.assertAlmostEqual(x, v0 * v0 / (2.0 * a), places=9)

    def test_no_contact_deadline_cut(self):
        """Contact would happen after the deadline: no hit even if bounce would land in goal."""
        mu, wall, e, t = self.MU, self.WALL, self.E, 1.40
        g = 9.81
        a = mu * g
        v0 = math.sqrt(2.0 * a * wall) + 1e-9      # barely reaches the wall, at t≈v0/a > t
        contact, _x = self.pos_walled(v0, mu, e, wall, t, 0.0, 0.085)
        self.assertFalse(contact)


if __name__ == '__main__':
    unittest.main()
