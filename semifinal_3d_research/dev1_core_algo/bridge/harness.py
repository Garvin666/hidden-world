"""Task 04 bridge: strict budget/receipt/session ledger + Dev3 CV adapters (Q2 reimplementation).

Key rules implemented (fixing Q's old all-phase budget charging):
  * regular observations and execute requests NEVER consume probe budget;
  * only a successfully issued probe is charged exactly once; invalid observations are NOT
    refunded nor zero-filled; duplicate receipts are ignored (no second charge, no history);
  * same action id with different payload (impulse/frame/phase) is rejected;
  * a new action id with the same numeric impulse IS recorded as a new history step;
  * expired / cross-session receipts and lock-alarm probe/execute are rejected;
  * consume() can never declare a new charge;
  * execute works with budget 0; probe with budget 0 is rejected;
  * one action -> one terminal frame (video frames must be merged before consumption).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Public snapshot layout: reuses Dev3 contracts/cv_pipeline from sibling directories
# of semifinal_3d_research/ (no private vendor tree is bundled).
VENDOR = Path(__file__).resolve().parents[2]
for _p in (str(VENDOR), str(VENDOR / 'cv_pipeline')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts.interface_v1 import (  # noqa: E402
    CVObservation, FrameMeta, HistoryStep, PredictionDist, ProbeAction, TaskSpec,
    validate_cv_observation, validate_prediction, validate_feasible_probs, SCHEMA_VERSION,
    to_json_dict, DEFAULT_CONSTANTS,
)
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.overhead_renderer import (  # noqa: E402
    DEFAULT_CAL, TrackCalibration, render_overhead_frame, save_bgr_image, load_bgr_image,
)

SIGMA_PHYS_M = 0.045


class BridgeError(Exception):
    """Base class with stable error code."""

    code = 'bridge_error'

    def __init__(self, detail: str = ''):
        super().__init__(f'{self.code}: {detail}')
        self.detail = detail


class BudgetExceededError(BridgeError):
    code = 'budget_exceeded'


class ActionConflictError(BridgeError):
    code = 'same_id_different_payload'


class ReceiptError(BridgeError):
    code = 'receipt_invalid'


class FrameMismatchError(ReceiptError):
    code = 'frame_mismatch'


class SessionExpiredError(ReceiptError):
    code = 'expired_cross_session'


class LockRejectedError(BridgeError):
    code = 'lock_alarm_rejected'


class IllegalProbabilityError(BridgeError):
    code = 'illegal_probability'


class ActionOrderError(BridgeError):
    code = 'candidate_order_mismatch'


class InvalidReadingError(ReceiptError):
    code = 'invalid_reading'


def _payload_hash(obj: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()



def _validate_reading_pre_float(obs):
    """Validate sigma and (if valid) y before any float conversion; raise InvalidReadingError."""
    sig = getattr(obs, 'sigma_cv_m', None)
    if sig is None or isinstance(sig, bool) or not isinstance(sig, (int, float)) or not math.isfinite(float(sig)) or float(sig) <= 0.0:
        raise InvalidReadingError(f'sigma_cv_m is missing/non-finite/non-positive: {sig!r}')
    if obs.valid:
        y = getattr(obs, 'y_hat_m', None)
        if y is None or isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(float(y)):
            raise InvalidReadingError(f'valid observation has missing/non-finite y_hat_m: {y!r}')
    return True

def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


@dataclass
class ActionReceipt:
    action_event_id: str
    session_id: str
    phase: str          # probe | execute | regular
    frame_id: str
    impulse_ns: float
    wall_m: Optional[float]
    payload_sha256: str
    probe_id: Optional[str] = None


@dataclass
class SessionLedger:
    """Single-session event ledger with budget + receipt validation and provenance sidecar."""
    session_id: str
    max_probes: int
    sigma_phys_m: float = SIGMA_PHYS_M
    cv_includes_sensor_noise: bool = True
    prediction_backend_id: str = 'dev3-overhead-cv-frontend'
    decision_backend_id: str = 'dev1-analytic-three-method'
    budget_used: int = 0
    lock_alarm: bool = False
    closed: bool = False
    history: List[HistoryStep] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    actions: Dict[str, ActionReceipt] = field(default_factory=dict)
    consumed: Dict[str, str] = field(default_factory=dict)  # action_id -> terminal frame_id
    frame_ids_used: set = field(default_factory=set)
    last_timestamp_s: Optional[float] = None
    decisions_out: List[Dict[str, Any]] = field(default_factory=list)      # isolated scoring end
    execute_outputs: List[Dict[str, Any]] = field(default_factory=list)    # terminal execute results (never history)
    pending_receipts: List[Dict[str, Any]] = field(default_factory=list)   # raw actions awaiting merge

    # ---------------- helpers
    def _log(self, kind: str, **kw) -> Dict[str, Any]:
        ev = {'seq': len(self.events), 'event': kind, 'session_id': self.session_id,
              'budget_used': self.budget_used, 'budget_max': self.max_probes, **kw}
        self.events.append(ev)
        return ev

    def _check_open(self) -> None:
        if self.closed:
            raise SessionExpiredError(f'session {self.session_id} is closed')

    def resolve_terminal_frames(self, frames: Sequence[Tuple[FrameMeta, CVObservation]],
                                 motion_tol_m: float = 0.02) -> Tuple[FrameMeta, CVObservation]:
        """One action -> one terminal frame.  If the terminal frame is invalid, it stays invalid
        (earlier valid frames are NEVER substituted).  Multi-frame fusion is allowed only after
        a stationary-window check, and sigma is conservatively kept at max individual sigma
        (correlated/duplicate frames cannot create fake precision)."""
        if not frames:
            raise ReceiptError('empty frame list cannot be resolved')
        ts = [float(f.timestamp_s) for f, _ in frames]
        if len(set(ts)) != len(ts):
            raise ReceiptError('ambiguous multi-frame video: duplicate timestamps')
        for _f, _o in frames:
            _validate_reading_pre_float(_o)
        order = sorted(range(len(frames)), key=lambda i: ts[i])
        frame, obs = frames[order[-1]]
        if not obs.valid:
            return frame, obs
        valids = [o for _, o in frames if o.valid]
        if len(valids) <= 1:
            return frame, obs
        ys = [float(o.y_hat_m) for o in valids]
        if max(ys) - min(ys) <= float(motion_tol_m):
            # stationary window: fusion allowed but no sigma shrinkage
            y = float(np.mean(ys))
            sig = float(max(float(o.sigma_cv_m) for o in valids))
            return frame, CVObservation(frame_id=frame.frame_id, y_hat_m=round(y, 6),
                                        sigma_cv_m=round(sig, 6), valid=True,
                                        wall_detected=obs.wall_detected,
                                        confidence=float(np.mean([o.confidence for o in valids])),
                                        reason='stationary_window_fusion_no_sigma_gain')
        # moving trajectory: terminal frame only (do not average motion history)
        return frame, obs

    # backward-compatible name
    def merge_video_frames(self, frames, motion_tol_m: float = 0.02):
        return self.resolve_terminal_frames(frames, motion_tol_m=motion_tol_m)

    # ---------------- probe / execute issue
    def issue_probe(self, *, action_event_id: str, frame_id: str, impulse_ns: float,
                    wall_m: Optional[float] = None, probe_id: Optional[str] = None,
                    session_id: Optional[str] = None) -> Dict[str, Any]:
        self._check_open()
        if session_id is not None and session_id != self.session_id:
            raise SessionExpiredError(f'receipt session {session_id} != {self.session_id}')
        if self.lock_alarm:
            raise LockRejectedError('probe refused while alarm_locked')
        if not _finite(impulse_ns):
            raise ReceiptError(f'non-finite probe impulse: {impulse_ns!r}')
        payload = {'phase': 'probe', 'frame_id': str(frame_id), 'impulse_ns': float(impulse_ns),
                   'wall_m': None if wall_m is None else float(wall_m), 'probe_id': probe_id,
                   'session_id': self.session_id}
        ph = _payload_hash(payload)
        if str(action_event_id) in self.actions:
            prev = self.actions[str(action_event_id)]
            if prev.payload_sha256 != ph:
                raise ActionConflictError(f'action {action_event_id} reused with different payload')
            ev = self._log('duplicate_action', action_event_id=str(action_event_id), charged=False,
                           budget_charged=False)
            return {'duplicate': True, 'budget_charged': False, 'receipt': prev, 'event': ev}
        if self.budget_used >= self.max_probes:
            raise BudgetExceededError(f'probe budget exhausted: used={self.budget_used} max={self.max_probes}')
        rc = ActionReceipt(str(action_event_id), self.session_id, 'probe', str(frame_id),
                           float(impulse_ns), None if wall_m is None else float(wall_m), ph, probe_id)
        self.actions[str(action_event_id)] = rc
        self.budget_used += 1
        self.pending_receipts.append({'action_event_id': str(action_event_id), 'phase': 'probe'})
        ev = self._log('probe_issued', action_event_id=str(action_event_id), frame_id=str(frame_id),
                       impulse_ns=float(impulse_ns), charged=True, budget_charged=True,
                       budget_used_after=self.budget_used)
        return {'duplicate': False, 'budget_charged': True, 'receipt': rc, 'event': ev}

    def issue_execute(self, *, action_event_id: str, frame_id: str, impulse_ns: float,
                      wall_m: Optional[float] = None, session_id: Optional[str] = None) -> Dict[str, Any]:
        self._check_open()
        if session_id is not None and session_id != self.session_id:
            raise SessionExpiredError(f'receipt session {session_id} != {self.session_id}')
        if self.lock_alarm:
            raise LockRejectedError('execute refused while alarm_locked')
        if not _finite(impulse_ns) or float(impulse_ns) < 0.0:
            raise ReceiptError(f'illegal execute impulse: {impulse_ns!r}')
        payload = {'phase': 'execute', 'frame_id': str(frame_id), 'impulse_ns': float(impulse_ns),
                   'wall_m': None if wall_m is None else float(wall_m), 'session_id': self.session_id}
        ph = _payload_hash(payload)
        if str(action_event_id) in self.actions:
            prev = self.actions[str(action_event_id)]
            if prev.payload_sha256 != ph:
                raise ActionConflictError(f'action {action_event_id} reused with different payload')
            ev = self._log('duplicate_action', action_event_id=str(action_event_id), charged=False)
            return {'duplicate': True, 'budget_charged': False, 'receipt': prev, 'event': ev}
        rc = ActionReceipt(str(action_event_id), self.session_id, 'execute', str(frame_id),
                           float(impulse_ns), None if wall_m is None else float(wall_m), ph)
        self.actions[str(action_event_id)] = rc
        ev = self._log('execute_issued', action_event_id=str(action_event_id), frame_id=str(frame_id),
                       impulse_ns=float(impulse_ns), charged=False, budget_charged=False,
                       budget_used_after=self.budget_used)
        return {'duplicate': False, 'budget_charged': False, 'receipt': rc, 'event': ev}

    def record_regular(self, *, action_event_id: str, frame_id: str, impulse_ns: float) -> Dict[str, Any]:
        """Regular (non-probe) observation request: never charges probe budget."""
        self._check_open()
        if not _finite(impulse_ns):
            raise ReceiptError(f'non-finite impulse: {impulse_ns!r}')
        payload = {'phase': 'regular', 'frame_id': str(frame_id), 'impulse_ns': float(impulse_ns),
                   'session_id': self.session_id}
        ph = _payload_hash(payload)
        if str(action_event_id) in self.actions:
            prev = self.actions[str(action_event_id)]
            if prev.payload_sha256 != ph:
                raise ActionConflictError(f'action {action_event_id} reused with different payload')
            ev = self._log('duplicate_regular_action', action_event_id=str(action_event_id), charged=False)
            return {'duplicate': True, 'budget_charged': False, 'receipt': prev, 'event': ev}
        rc = ActionReceipt(str(action_event_id), self.session_id, 'regular', str(frame_id),
                           float(impulse_ns), None, ph)
        self.actions[str(action_event_id)] = rc
        ev = self._log('regular_issued', action_event_id=str(action_event_id), frame_id=str(frame_id),
                       charged=False, budget_charged=False, budget_used_after=self.budget_used)
        return {'duplicate': False, 'budget_charged': False, 'receipt': rc, 'event': ev}

    # ---------------- receipt / observation consumption
    def consume(self, *, action_event_id: str, step_idx: int, frame: FrameMeta,
                obs: CVObservation, session_id: Optional[str] = None) -> Tuple[Optional[HistoryStep], Dict[str, Any]]:
        """Deliver one terminal frame for an issued action.
        * regular/probe valid observation -> one HistoryStep (except duplicate receipts);
        * execute valid observation -> isolated execute_outputs ONLY (never HistoryStep);
        * malformed/invalid sigma or non-finite readings rejected BEFORE any float conversion;
        * never charges budget; never falls back to an older valid frame."""
        self._check_open()
        if session_id is not None and session_id != self.session_id:
            raise SessionExpiredError(f'receipt session {session_id} != {self.session_id}')
        aid = str(action_event_id)
        rc = self.actions.get(aid)
        if rc is None:
            raise ReceiptError(f'observation for unknown action_event_id={aid}')
        if str(frame.frame_id) != rc.frame_id or str(obs.frame_id) != rc.frame_id:
            raise FrameMismatchError(f'frame_id mismatch: obs={obs.frame_id} frame={frame.frame_id} receipt={rc.frame_id}')
        expected_phase = 'regular' if rc.phase == 'regular' else rc.phase
        if frame.phase != expected_phase:
            raise ReceiptError(f'phase mismatch: frame {frame.phase} vs action {rc.phase}')
        # strict validation BEFORE mutating state / float conversion
        sig = getattr(obs, 'sigma_cv_m', None)
        if sig is None or isinstance(sig, bool) or not isinstance(sig, (int, float)) or not math.isfinite(float(sig)) or float(sig) <= 0.0:
            raise InvalidReadingError(f'sigma_cv_m is missing/non-finite/non-positive: {sig!r}')
        if obs.valid:
            yv = getattr(obs, 'y_hat_m', None)
            if yv is None or isinstance(yv, bool) or not isinstance(yv, (int, float)) or not math.isfinite(float(yv)):
                raise InvalidReadingError(f'valid observation has missing/non-finite y_hat_m: {yv!r}')
        if aid in self.consumed:
            ev = self._log('duplicate_receipt', action_event_id=aid, frame_id=rc.frame_id,
                           produces_history_step=False, budget_charged=False, charged=False,
                           budget_used_after=self.budget_used)
            return None, ev
        if str(frame.frame_id) in self.frame_ids_used:
            ev = self._log('duplicate_frame', action_event_id=aid, frame_id=str(frame.frame_id),
                           produces_history_step=False, budget_charged=False, charged=False)
            return None, ev
        if self.last_timestamp_s is not None and float(frame.timestamp_s) <= self.last_timestamp_s:
            raise ReceiptError('frame timestamp is not strictly increasing within session')
        validate_cv_observation(obs)
        self.last_timestamp_s = float(frame.timestamp_s)
        self.frame_ids_used.add(str(frame.frame_id))
        self.consumed[aid] = str(frame.frame_id)
        # execute path: terminal result goes ONLY to the isolated scoring side
        if rc.phase == 'execute':
            got = {'action_event_id': aid, 'frame_id': str(frame.frame_id),
                   'valid_terminal': bool(obs.valid),
                   'y_hat_m': (float(obs.y_hat_m) if obs.valid else None),
                   'sigma_cv_m': (float(obs.sigma_cv_m) if obs.valid else None),
                   'reason': obs.reason, 'impulse_ns': float(rc.impulse_ns),
                   'wall_m': rc.wall_m}
            self.execute_outputs.append(got)
            ev = self._log('execute_terminal', action_event_id=aid, frame_id=str(frame.frame_id),
                           valid_terminal=bool(obs.valid), produces_history_step=False,
                           budget_charged=False, charged=False, budget_used_after=self.budget_used,
                           reason=obs.reason)
            return None, ev
        if not obs.valid:
            ev = self._log('invalid_observation', action_event_id=aid, frame_id=str(frame.frame_id),
                           valid=False, reason=obs.reason, produces_history_step=False,
                           budget_charged=False, charged=False, budget_used_after=self.budget_used,
                           phase=rc.phase)
            return None, ev
        sigma_obs = float(obs.sigma_cv_m) if self.cv_includes_sensor_noise else \
            float(math.sqrt(float(obs.sigma_cv_m) ** 2 + self.sigma_phys_m ** 2))
        hist_phase = 'probe' if rc.phase == 'probe' else 'regular'
        hs = HistoryStep(step_idx=int(step_idx), phase=hist_phase, impulse_ns=float(rc.impulse_ns),
                         wall_m=rc.wall_m, y_obs_m=float(obs.y_hat_m), sigma_obs_m=sigma_obs)
        self.history.append(hs)
        ev = self._log('observation', action_event_id=aid, frame_id=str(frame.frame_id), valid=True,
                       reason=obs.reason, y_obs_m=float(obs.y_hat_m), sigma_cv_m=float(obs.sigma_cv_m),
                       sigma_obs_m=sigma_obs, sigma_obs_includes_sensor_noise=self.cv_includes_sensor_noise,
                       produces_history_step=True, budget_charged=False, charged=False,
                       budget_used_after=self.budget_used, phase=rc.phase)
        return hs, ev

    def record_score_output(self, *, episode_id: str, decision: Dict[str, Any]) -> None:
        """Execution/decision outputs go ONLY to the isolated scoring side, never into history."""
        self.decisions_out.append({'episode_id': episode_id, **decision})

    def close(self) -> None:
        self.closed = True

    def provenance(self) -> Dict[str, Any]:
        return {
            'prediction_backend_id': self.prediction_backend_id,
            'decision_backend_id': self.decision_backend_id,
            'fallback_reason': None,
            'coordinate_frame': 'camera_x_m',
            'units': {'distance': 'm', 'impulse': 'N*s', 'time': 's', 'speed': 'm/s'},
            'sigma_cv_is_measurement_only': True,
            'sigma_cv_includes_sensor_noise': self.cv_includes_sensor_noise,
            'sigma_phys_m': self.sigma_phys_m,
        }


# ====================================================================== CV frame factory + provider
class CVFrameWorkspace:
    """Render unlabeled frames with Dev3's public renderer and localize via OverheadCVFrontend."""

    def __init__(self, out_dir: Path, seed: int = 0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.frontend = OverheadCVFrontend(cal=DEFAULT_CAL, base_sigma_m=0.004, base_dir=self.out_dir)
        self.manifest: List[Dict[str, Any]] = []
        self._n = 0
        self._seed = int(seed)

    def render(self, *, x_cam_m: Optional[float], wall_m: Optional[float] = None,
               occluded: bool = False, blur_sigma: float = 0.0, img_noise_std: float = 0.0,
               frame_id: Optional[str] = None) -> FrameMeta:
        self._n += 1
        fid = frame_id or f'f{self._n:04d}'
        img = render_overhead_frame(x_cam_m=x_cam_m, wall_m=wall_m, occluded=occluded,
                                    blur_sigma=blur_sigma, img_noise_std=img_noise_std,
                                    seed=self._seed + self._n, cal=DEFAULT_CAL)
        rel = f'{fid}.png'
        save_bgr_image(self.out_dir / rel, img)
        self.manifest.append({'frame_id': fid, 'image_path': rel, 'rendered': True})
        return FrameMeta(frame_id=fid, phase='regular', timestamp_s=0.0, camera_id='overhead_0',
                         image_path=rel, width_px=DEFAULT_CAL.width_px, height_px=DEFAULT_CAL.height_px)

    def localize_frame(self, frame: FrameMeta) -> Tuple[FrameMeta, CVObservation]:
        path = self.out_dir / (frame.image_path or '')
        fm = FrameMeta(frame_id=frame.frame_id, phase=frame.phase, timestamp_s=frame.timestamp_s,
                       camera_id=frame.camera_id, image_path=str(path) if frame.image_path else None,
                       width_px=frame.width_px, height_px=frame.height_px)
        return fm, self.frontend.localize(fm)


# ====================================================================== three-method analytic backend
class ThreeMethodOnlyModel:
    """Wraps any model and exposes ONLY the three frozen latent-interface-v1.0 methods."""

    _ALLOWED = ('predict_observation', 'predict_task_outcome', 'feasible_action_probs', 'model_id')

    def __init__(self, inner: Any):
        for m in ('predict_observation', 'predict_task_outcome', 'feasible_action_probs'):
            if not callable(getattr(inner, m, None)):
                raise TypeError(f'inner model missing required three-method interface: {m}')
        object.__setattr__(self, '_inner', inner)
        object.__setattr__(self, 'model_id', getattr(inner, 'model_id', 'three-method-analytic'))

    def __getattr__(self, name: str) -> Any:
        if name in self._ALLOWED:
            return getattr(object.__getattribute__(self, '_inner'), name)
        raise AttributeError(f'ThreeMethodOnlyModel forbids access to {name!r}')

    def predict_observation(self, history: Sequence[HistoryStep], probe: ProbeAction) -> PredictionDist:
        pred = self._inner.predict_observation(history, probe)
        validate_prediction(pred)
        return pred

    def predict_task_outcome(self, history: Sequence[HistoryStep], task: TaskSpec, impulse_ns: float):
        pred, roll = self._inner.predict_task_outcome(history, task, impulse_ns)
        validate_prediction(pred)
        return pred, roll

    def feasible_action_probs(self, history: Sequence[HistoryStep], task: TaskSpec,
                              candidate_impulses_ns: Sequence[float]) -> List[float]:
        probs = list(self._inner.feasible_action_probs(history, task, candidate_impulses_ns))
        check_prob_vector(probs, len(candidate_impulses_ns))
        return [float(p) for p in probs]


def check_prob_vector(probs: Sequence[Any], expected_len: int) -> None:
    if len(probs) != expected_len:
        raise IllegalProbabilityError(f'probability vector length {len(probs)} != {expected_len}')
    for i, p in enumerate(probs):
        if not _finite(p) or not (0.0 <= float(p) <= 1.0):
            raise IllegalProbabilityError(f'probability[{i}]={p!r} is not finite in [0,1]')


class AnalyticThreeMethodModel:
    """Offline analytic stand-in implementing ONLY the three contract methods (no 5-method posterior)."""

    model_id = 'dev1-analytic-three-method-q2'
    # camera-track reference physics for the wall-less P7-style transfer task
    G = 9.81
    MU = 0.25
    L = 0.55

    def __init__(self, mu: float = 0.25, sigma: float = 0.045):
        self.mu = float(mu)
        self.sigma = float(sigma)

    def _x_at_deadline(self, impulse_ns: float, mass: float, mu: float, deadline_s: float) -> float:
        v = float(impulse_ns) / float(mass)
        a = mu * self.G
        tc = v / a
        t = min(float(deadline_s), tc)
        return v * t - 0.5 * a * t * t

    def predict_observation(self, history: Sequence[HistoryStep], probe: ProbeAction) -> PredictionDist:
        # single-point probe on a wall-less rail: predicts stop position at a 1.4 s horizon
        x = self._x_at_deadline(probe.impulse_ns, 1.0, self.mu, 1.4)
        return PredictionDist(mean_m=float(x), std_m=float(self.sigma), p05_m=float(x - 1.645 * self.sigma),
                              p95_m=float(x + 1.645 * self.sigma), hit_wall_prob=0.0)

    def predict_task_outcome(self, history: Sequence[HistoryStep], task: TaskSpec, impulse_ns: float):
        x = self._x_at_deadline(impulse_ns, task.mass_kg, self.mu, task.deadline_s)
        pred = PredictionDist(mean_m=float(x), std_m=float(self.sigma), p05_m=float(x - 1.645 * self.sigma),
                              p95_m=float(x + 1.645 * self.sigma), hit_wall_prob=0.0)
        return pred, None

    def feasible_action_probs(self, history: Sequence[HistoryStep], task: TaskSpec,
                              candidate_impulses_ns: Sequence[float]) -> List[float]:
        out = []
        for j in candidate_impulses_ns:
            x = self._x_at_deadline(j, task.mass_kg, self.mu, task.deadline_s)
            # Gaussian window measuring P(|x - goal| <= tol), sigma = measurement + tolerance spread
            sig = math.sqrt(self.sigma ** 2 + (0.35 * float(task.tol_m)) ** 2)
            z_hi = (float(task.goal_cam_m) + float(task.tol_m) - x) / sig
            z_lo = (float(task.goal_cam_m) - float(task.tol_m) - x) / sig
            p = 0.5 * (math.erf(z_hi / math.sqrt(2.0)) - math.erf(z_lo / math.sqrt(2.0)))
            out.append(float(min(1.0, max(0.0, p))))
        return out


def reversed_candidate_check(model: Any, history: Sequence[HistoryStep], task: TaskSpec,
                             candidates: Sequence[float]) -> Tuple[bool, List[float], List[float]]:
    """Call backend with candidates and reversed(candidates); probabilities must align 1:1."""
    p1 = model.feasible_action_probs(history, task, list(candidates))
    p2 = model.feasible_action_probs(history, task, list(reversed(candidates)))
    check_prob_vector(p1, len(candidates))
    check_prob_vector(p2, len(candidates))
    aligned = all(abs(a - b) <= 1e-12 for a, b in zip(p2, list(reversed(p1))))
    if not aligned:
        raise ActionOrderError('reversed candidate order does not return aligned probabilities')
    return True, p1, p2


def load_dev2_model_artifact(search_dirs: Sequence[Path]) -> Optional[Path]:
    """Look for a real Dev2 neural model artifact; never fabricate one."""
    names = ('model_capability_artifact.json', 'dev2_world_model.pt', 'dev2_model.pt',
             'world_model_weights.npz', 'dev2_world_model.pkl')
    for d in search_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for n in names:
            if (p / n).exists():
                return p / n
    return None
