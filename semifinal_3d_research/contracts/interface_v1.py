"""Zero-dependency plug-in interface contracts (v1.0) for Team LATENT HIDDEN-WORLD.

Decouples three parallel full-stack workstreams:
  - Dev 1 (Core Algo): Stage-1 self-questioning, Stage-2 action-conflict exploration,
    optimal stopping, risk-controlled execution planning.
  - Dev 2 (Neural World Model + Independent Eval): Forward prediction/uncertainty rollout
    and independent computation of the 4 minimal-interaction metrics.
  - Dev 3 (CV Perception + 3D UI): Image-to-position localization frontend and live 3D
    visualization/execution driver.

Coordinate & sign convention (matches v0.2.1 and R1-R3 benchmarks):
  - 1D main track axis x (meters), origin at launch pad x = 0.0 m.
  - Positive bench tilt angle `tilt_deg > 0` tilts +x DOWNHILL (a+ = g(mu*cos(th)-sin(th))).
  - Units: meters (m), seconds (s), kilograms (kg), Newton-seconds (N*s), degrees (deg).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

SCHEMA_VERSION = "latent-interface-v1.0"

# Canonical nominal constants aligned with v0.2.1 and R1-R3 benchmarks.
DEFAULT_CONSTANTS: Dict[str, Any] = {
    "G": 9.81,
    "M0_KG": 1.0,
    "MU0": 0.25,
    "E0": 0.65,
    "L0_M": 0.55,
    "J0_NS": 3.3,
    "SIG_NOM_M": 0.045,
    "TERM_WALL_M": 0.90,
    "TERM_TIME_S": 1.40,
    "TASK_M_KG": 1.05,
    "TASK_MU": 0.24,
    "GOAL_M": 0.46,
    "TOL_M": 0.085,
    "P7_GOAL_M": 0.60,
    "P7_TOL_M": 0.06,
}

Stage1Status = Literal["normal", "suspect", "ood_abstain", "t_identified", "f_identified", "w_identified", "s_identified"]
DecisionType = Literal["probe", "execute", "abstain"]


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# ---------------------------------------------------------------------------
# 1. CV Frontend Contract (Dev 3 -> Dev 1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameMeta:
    """Metadata passed to CV frontend; MUST NOT carry hidden world physics."""

    frame_id: str
    phase: Literal["regular", "probe", "execute"]
    timestamp_s: float
    camera_id: str = "overhead_0"
    image_path: Optional[str] = None
    width_px: int = 1280
    height_px: int = 720


@dataclass(frozen=True)
class CVObservation:
    """Scalar puck position estimate extracted from a single visual frame."""

    frame_id: str
    y_hat_m: Optional[float]
    sigma_cv_m: float
    valid: bool
    wall_detected: bool = False
    confidence: float = 1.0
    reason: str = "ok"


class CVFrontend(Protocol):
    """Protocol implemented by Dev 3's vision localization pipeline."""

    def localize(self, frame: FrameMeta) -> CVObservation:
        """Estimate puck position in camera frame from image metadata/pixels."""
        ...


def validate_cv_observation(obs: CVObservation) -> None:
    """Validate CVObservation fields; raise ValueError on any contract breach."""
    if not obs.frame_id:
        raise ValueError("CVObservation.frame_id must be non-empty")
    if not _is_finite(obs.sigma_cv_m) or obs.sigma_cv_m <= 0.0:
        raise ValueError(f"CVObservation.sigma_cv_m must be finite and > 0, got {obs.sigma_cv_m}")
    if not _is_finite(obs.confidence) or not (0.0 <= obs.confidence <= 1.0):
        raise ValueError(f"CVObservation.confidence must be in [0, 1], got {obs.confidence}")
    if obs.valid:
        if obs.y_hat_m is None or not _is_finite(obs.y_hat_m):
            raise ValueError(f"Valid CVObservation must carry finite y_hat_m, got {obs.y_hat_m}")
    else:
        if not obs.reason:
            raise ValueError("Invalid CVObservation must provide a non-empty reason")


# ---------------------------------------------------------------------------
# 2. World Model Contract (Dev 2 <-> Dev 1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeAction:
    """Candidate diagnostic probe action (signed impulse; 0.0 = static camera cal)."""

    probe_id: str
    impulse_ns: float
    target_x_m: float
    wall_m: Optional[float] = None
    cost: float = 1.0
    description: str = ""


@dataclass(frozen=True)
class TaskSpec:
    """Downstream execution task specification. wall_m=None represents wall-less transfer (e.g. P7)."""

    task_id: str
    mass_kg: float
    mu_base: float
    goal_cam_m: float
    tol_m: float
    deadline_s: float
    wall_m: Optional[float] = 0.90


@dataclass(frozen=True)
class HistoryStep:
    """One observed interaction step visible to the model (no hidden truth allowed)."""

    step_idx: int
    phase: Literal["regular", "probe"]
    impulse_ns: float
    wall_m: Optional[float]
    y_obs_m: float
    sigma_obs_m: float


@dataclass(frozen=True)
class PredictionDist:
    """Predictive distribution for a scalar stopping position (meters)."""

    mean_m: float
    std_m: float
    p05_m: float
    p95_m: float
    hit_wall_prob: float = 0.0


@dataclass(frozen=True)
class RolloutResult:
    """Optional trajectory rollout returned for 3D UI visualization & planning checks."""

    times_s: Tuple[float, ...]
    x_mean_m: Tuple[float, ...]
    x_std_m: Tuple[float, ...]
    hit_wall_prob: float = 0.0


class WorldModel(Protocol):
    """Protocol implemented by Dev 2's neural residual/ensemble model and analytic baselines."""

    model_id: str

    def predict_observation(
        self,
        history: Sequence[HistoryStep],
        probe: ProbeAction,
    ) -> PredictionDist:
        """Predict next probe observation distribution given public history."""
        ...

    def predict_task_outcome(
        self,
        history: Sequence[HistoryStep],
        task: TaskSpec,
        impulse_ns: float,
    ) -> Tuple[PredictionDist, Optional[RolloutResult]]:
        """Predict downstream stopping distribution and optional rollout trajectory."""
        ...

    def feasible_action_probs(
        self,
        history: Sequence[HistoryStep],
        task: TaskSpec,
        candidate_impulses_ns: Sequence[float],
    ) -> List[float]:
        """Return P_feas(a | h) in [0, 1] aligned 1:1 with candidate_impulses_ns."""
        ...


def validate_prediction(pred: PredictionDist) -> None:
    """Validate predictive scalar distribution invariants."""
    for name, val in (
        ("mean_m", pred.mean_m),
        ("std_m", pred.std_m),
        ("p05_m", pred.p05_m),
        ("p95_m", pred.p95_m),
        ("hit_wall_prob", pred.hit_wall_prob),
    ):
        if not _is_finite(val):
            raise ValueError(f"PredictionDist.{name} must be finite, got {val}")
    if pred.std_m < 0.0:
        raise ValueError(f"PredictionDist.std_m must be >= 0, got {pred.std_m}")
    if pred.p05_m > pred.p95_m:
        raise ValueError(f"PredictionDist.p05_m ({pred.p05_m}) > p95_m ({pred.p95_m})")
    if not (0.0 <= pred.hit_wall_prob <= 1.0):
        raise ValueError(f"PredictionDist.hit_wall_prob must be in [0, 1], got {pred.hit_wall_prob}")


def validate_feasible_probs(probs: Sequence[float], expected_len: int) -> None:
    """Validate P_feas(a | h) vector shape and range."""
    if len(probs) != expected_len:
        raise ValueError(f"feasible_action_probs length {len(probs)} != {expected_len}")
    for i, p in enumerate(probs):
        if not _is_finite(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"feasible_action_probs[{i}] must be finite in [0, 1], got {p}")


# ---------------------------------------------------------------------------
# 3. Decision & Execution Contract (Dev 1 -> Dev 3 3D UI & Dev 2 Eval)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Stage1Diagnosis:
    """Stage-1 self-questioning state computed strictly from public history."""

    status: Stage1Status
    alarm_locked: bool
    chi2_min: Optional[float]
    chi2_thresh: Optional[float]
    family_probs: Dict[str, float]
    theta_hat_deg: Optional[float] = None
    reason: str = ""


@dataclass(frozen=True)
class ActionInterval:
    """Contiguous impulse interval [j_min_ns, j_max_ns] feasible for a plausible world cluster."""

    label: str
    j_min_ns: float
    j_max_ns: float
    posterior_weight: float


@dataclass(frozen=True)
class AgentDecision:
    """Unified output emitted at every decision point for 3D UI & independent evaluator."""

    schema_version: str
    episode_id: str
    decision_type: DecisionType
    stage1: Stage1Diagnosis
    budget_used: int
    budget_max: int
    max_feas_prob: float
    overlap_satisfied: bool
    feasible_intervals: Tuple[ActionInterval, ...]
    stop_reason: str
    next_probe: Optional[ProbeAction] = None
    final_impulse_ns: Optional[float] = None
    abstain_reason: Optional[str] = None
    expected_voi: Optional[float] = None
    candidate_voi: Optional[Dict[str, float]] = None
    rollout: Optional[RolloutResult] = None


class DecisionPolicy(Protocol):
    """Protocol implemented by Dev 1's Stage-1 + Stage-2 + execution policy."""

    policy_id: str

    def decide(
        self,
        episode_id: str,
        history: Sequence[HistoryStep],
        task: TaskSpec,
        probe_menu: Sequence[ProbeAction],
        candidate_impulses_ns: Sequence[float],
        budget_used: int,
        budget_max: int,
        world_model: WorldModel,
    ) -> AgentDecision:
        """Emit next probe, final execution impulse, or safe abstention."""
        ...


def validate_decision(dec: AgentDecision) -> None:
    """Strictly enforce hard safety & mutual-exclusion invariants on AgentDecision."""
    if dec.schema_version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {dec.schema_version!r}, expected {SCHEMA_VERSION!r}")
    if dec.budget_max < 0 or dec.budget_used < 0 or dec.budget_used > dec.budget_max:
        raise ValueError(f"Invalid budget: used={dec.budget_used}, max={dec.budget_max}")
    if not _is_finite(dec.max_feas_prob) or not (0.0 <= dec.max_feas_prob <= 1.0):
        raise ValueError(f"max_feas_prob must be finite in [0, 1], got {dec.max_feas_prob}")
    if dec.expected_voi is not None and not _is_finite(dec.expected_voi):
        raise ValueError(f"expected_voi must be finite, got {dec.expected_voi}")

    for iv in dec.feasible_intervals:
        if not (_is_finite(iv.j_min_ns) and _is_finite(iv.j_max_ns) and _is_finite(iv.posterior_weight)):
            raise ValueError(f"ActionInterval {iv.label!r} contains non-finite value")
        if iv.j_min_ns > iv.j_max_ns:
            raise ValueError(f"ActionInterval {iv.label!r} inverted: {iv.j_min_ns} > {iv.j_max_ns}")
        if not (0.0 <= iv.posterior_weight <= 1.0):
            raise ValueError(f"ActionInterval {iv.label!r} weight out of [0, 1]: {iv.posterior_weight}")

    # Critical anti-waste invariant (addresses HW-08 370/753 pre-crossed alarm waste).
    if dec.stage1.alarm_locked and dec.decision_type == "probe":
        raise ValueError("Invariant breach: decision_type='probe' is forbidden when stage1.alarm_locked=True")

    if dec.decision_type == "probe":
        if dec.next_probe is None:
            raise ValueError("decision_type='probe' requires next_probe")
        if dec.final_impulse_ns is not None or dec.abstain_reason is not None:
            raise ValueError("decision_type='probe' must leave final_impulse_ns and abstain_reason as None")
        if dec.budget_used >= dec.budget_max:
            raise ValueError("decision_type='probe' requested when budget is already exhausted")
    elif dec.decision_type == "execute":
        if dec.final_impulse_ns is None or not _is_finite(dec.final_impulse_ns):
            raise ValueError("decision_type='execute' requires finite final_impulse_ns")
        if dec.next_probe is not None or dec.abstain_reason is not None:
            raise ValueError("decision_type='execute' must leave next_probe and abstain_reason as None")
    elif dec.decision_type == "abstain":
        if not dec.abstain_reason:
            raise ValueError("decision_type='abstain' requires non-empty abstain_reason")
        if dec.next_probe is not None or dec.final_impulse_ns is not None:
            raise ValueError("decision_type='abstain' must leave next_probe and final_impulse_ns as None")
    else:
        raise ValueError(f"Unknown decision_type: {dec.decision_type!r}")


# ---------------------------------------------------------------------------
# 4. Evaluation & Minimal-Interaction Metrics (Dev 2 Independent Eval)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EpisodeRecord:
    """Per-episode output consumed independently by Dev 2's metric verifier."""

    episode_id: str
    group: str
    policy_id: str
    executed: bool
    hit: bool
    hc_err: bool
    probes_used: int
    overlap_before_probe: bool
    alarm_locked_before_probe: bool
    final_impulse_ns: Optional[float] = None
    x_end_m: Optional[float] = None
    stop_reason: str = ""


def compute_core_metrics(
    records: Sequence[EpisodeRecord],
    *,
    dp_lower_bound: Optional[float] = None,
    fixed_ref_probes: Optional[float] = None,
    lambda_err: float = 1.0,
    probe_cost: float = 0.05,
) -> Dict[str, Any]:
    """Compute the 4 minimal-interaction & safety metrics with pre-registered weights."""
    n = len(records)
    if n == 0:
        raise ValueError("compute_core_metrics requires at least one EpisodeRecord")
    if not _is_finite(lambda_err) or lambda_err < 0.0:
        raise ValueError(f"lambda_err must be finite and >= 0, got {lambda_err}")
    if not _is_finite(probe_cost) or probe_cost < 0.0:
        raise ValueError(f"probe_cost must be finite and >= 0, got {probe_cost}")

    hits = sum(1 for r in records if r.executed and r.hit)
    hc_errs = sum(1 for r in records if r.executed and r.hc_err)
    abstains = sum(1 for r in records if not r.executed)
    probes_sorted = sorted(int(r.probes_used) for r in records)
    if probes_sorted[0] < 0:
        raise ValueError("EpisodeRecord.probes_used must be >= 0")

    t_bar = sum(probes_sorted) / n
    # Nearest-rank P90 percentile.
    p90_idx = max(0, math.ceil(0.9 * n) - 1)
    t_p90 = probes_sorted[p90_idx]
    zero_probe_rate = sum(1 for t in probes_sorted if t == 0) / n

    excess_probes = (t_bar - dp_lower_bound) if dp_lower_bound is not None else None
    rho = (t_bar / dp_lower_bound) if (dp_lower_bound is not None and dp_lower_bound > 0.0) else None
    saving_rate = (1.0 - t_bar / fixed_ref_probes) if (fixed_ref_probes is not None and fixed_ref_probes > 0.0) else None

    u_sum = 0.0
    for r in records:
        reward = 1.0 if (r.executed and r.hit) else 0.0
        err_pen = lambda_err if (r.executed and not r.hit) else 0.0
        u_sum += reward - err_pen - probe_cost * r.probes_used

    overlap_eps = [r for r in records if r.overlap_before_probe]
    locked_eps = [r for r in records if r.alarm_locked_before_probe]
    waste_overlap = (sum(1 for r in overlap_eps if r.probes_used > 0) / len(overlap_eps)) if overlap_eps else None
    waste_locked = (sum(1 for r in locked_eps if r.probes_used > 0) / len(locked_eps)) if locked_eps else None

    return {
        "schema_version": SCHEMA_VERSION,
        "n_episodes": n,
        "hit_rate": round(hits / n, 6),
        "hc_err_rate": round(hc_errs / n, 6),
        "abstain_rate": round(abstains / n, 6),
        "t_bar": round(t_bar, 6),
        "t_p90": int(t_p90),
        "zero_probe_rate": round(zero_probe_rate, 6),
        "dp_lower_bound": dp_lower_bound,
        "excess_probes": round(excess_probes, 6) if excess_probes is not None else None,
        "competitive_ratio_rho": round(rho, 6) if rho is not None else None,
        "fixed_ref_probes": fixed_ref_probes,
        "probe_saving_rate": round(saving_rate, 6) if saving_rate is not None else None,
        "lambda_err": lambda_err,
        "probe_cost": probe_cost,
        "u_net_mean": round(u_sum / n, 6),
        "wasted_probe_when_overlap_rate": round(waste_overlap, 6) if waste_overlap is not None else None,
        "wasted_probe_when_alarm_locked_rate": round(waste_locked, 6) if waste_locked is not None else None,
        "overlap_episodes": len(overlap_eps),
        "alarm_locked_episodes": len(locked_eps),
    }


# ---------------------------------------------------------------------------
# 5. Strict JSON Serialization Helpers
# ---------------------------------------------------------------------------

def to_json_dict(obj: Any) -> Dict[str, Any]:
    """Convert any dataclass contract object to a plain dict."""
    if not is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"Expected dataclass instance, got {type(obj).__name__}")
    return asdict(obj)


def to_json_str(obj: Any, *, indent: Optional[int] = None) -> str:
    """Serialize contract dataclass/dict strictly rejecting NaN/Inf."""
    payload = to_json_dict(obj) if (is_dataclass(obj) and not isinstance(obj, type)) else obj
    return json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False)
