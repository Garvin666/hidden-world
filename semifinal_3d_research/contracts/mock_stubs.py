"""Zero-dependency mock stubs implementing interface_v1 for parallel Dev 2 / Dev 3 work.

Run directly to verify 3 illustrative scenarios end-to-end:
  1. Soft-overlap zero-probe execute (P0-like)
  2. Action-conflict probe request -> execution on wall-less transfer (P7-like)
  3. Locked Stage-1 alarm -> immediate safe abstention with 0 wasted probes (P2/P6-like)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from interface_v1 import (
    DEFAULT_CONSTANTS,
    SCHEMA_VERSION,
    ActionInterval,
    AgentDecision,
    CVObservation,
    EpisodeRecord,
    FrameMeta,
    HistoryStep,
    PredictionDist,
    ProbeAction,
    RolloutResult,
    Stage1Diagnosis,
    TaskSpec,
    compute_core_metrics,
    to_json_str,
    validate_cv_observation,
    validate_decision,
    validate_feasible_probs,
    validate_prediction,
)


def _forward_tilted_1d(
    mass_kg: float,
    mu: float,
    theta_deg: float,
    e: float,
    impulse_ns: float,
    wall_m: Optional[float],
    deadline_s: float,
) -> Tuple[float, bool]:
    g = DEFAULT_CONSTANTS["G"]
    th = math.radians(theta_deg)
    a_plus = max(0.05, g * (mu * math.cos(th) - math.sin(th)))
    a_minus = max(0.05, g * (mu * math.cos(th) + math.sin(th)))
    v = impulse_ns / mass_kg
    if wall_m is not None:
        u2 = v * v - 2.0 * a_plus * wall_m
        if u2 > 0.0:
            u = math.sqrt(u2)
            t_hit = 2.0 * wall_m / (v + u)
            if t_hit <= deadline_s:
                r = u * e
                dt = min(max(deadline_s - t_hit, 0.0), r / a_minus)
                return wall_m - r * dt + 0.5 * a_minus * dt * dt, True
    tf = min(deadline_s, v / a_plus)
    return v * tf - 0.5 * a_plus * tf * tf, False


class MockCVFrontend:
    """Dev-3 stub returning caller-supplied scalar readings mapped into CVObservation."""

    def __init__(self, readings_by_frame: Dict[str, Optional[float]], sigma_cv_m: float = 0.018):
        self._readings = dict(readings_by_frame)
        self._sigma_cv_m = sigma_cv_m

    def localize(self, frame: FrameMeta) -> CVObservation:
        if frame.frame_id not in self._readings or self._readings[frame.frame_id] is None:
            obs = CVObservation(
                frame_id=frame.frame_id,
                y_hat_m=None,
                sigma_cv_m=self._sigma_cv_m,
                valid=False,
                wall_detected=False,
                confidence=0.0,
                reason="mock_occlusion_or_missing_frame",
            )
        else:
            obs = CVObservation(
                frame_id=frame.frame_id,
                y_hat_m=float(self._readings[frame.frame_id]),
                sigma_cv_m=self._sigma_cv_m,
                valid=True,
                wall_detected=(frame.phase == "regular"),
                confidence=0.95,
                reason="ok",
            )
        validate_cv_observation(obs)
        return obs


class MockAnalyticWorldModel:
    """Dev-2 stub supporting wall-rebound and wall-less transfer with analytic tilt physics."""

    model_id = "mock-analytic-tilt-v1"

    def __init__(self, mu_hat: float = 0.25, theta_deg: float = 0.0, e_hat: float = 0.65, sigma_m: float = 0.045):
        self._mu = mu_hat
        self._theta = theta_deg
        self._e = e_hat
        self._sigma = sigma_m

    def predict_observation(self, history: Sequence[HistoryStep], probe: ProbeAction) -> PredictionDist:
        del history
        g = DEFAULT_CONSTANTS["G"]
        m0 = DEFAULT_CONSTANTS["M0_KG"]
        if probe.impulse_ns == 0.0:
            mean = 0.0
        elif probe.impulse_ns > 0.0:
            a_p = max(0.05, g * (self._mu * math.cos(math.radians(self._theta)) - math.sin(math.radians(self._theta))))
            d_p = (probe.impulse_ns ** 2) / (2.0 * m0 * m0 * a_p)
            if probe.wall_m is not None and d_p > probe.wall_m:
                a_m = max(0.05, g * (self._mu * math.cos(math.radians(self._theta)) + math.sin(math.radians(self._theta))))
                mean = probe.wall_m - (self._e ** 2) * (a_p / a_m) * (d_p - probe.wall_m)
            else:
                mean = d_p
        else:
            a_m = max(0.05, g * (self._mu * math.cos(math.radians(self._theta)) + math.sin(math.radians(self._theta))))
            mean = -(probe.impulse_ns ** 2) / (2.0 * m0 * m0 * a_m)
        pred = PredictionDist(
            mean_m=mean,
            std_m=self._sigma,
            p05_m=mean - 1.645 * self._sigma,
            p95_m=mean + 1.645 * self._sigma,
            hit_wall_prob=1.0 if (probe.wall_m is not None and probe.impulse_ns > 0.0 and mean < probe.wall_m) else 0.0,
        )
        validate_prediction(pred)
        return pred

    def predict_task_outcome(
        self,
        history: Sequence[HistoryStep],
        task: TaskSpec,
        impulse_ns: float,
    ) -> Tuple[PredictionDist, Optional[RolloutResult]]:
        del history
        x_end, hit_wall = _forward_tilted_1d(
            task.mass_kg, task.mu_base, self._theta, self._e, impulse_ns, task.wall_m, task.deadline_s
        )
        pred = PredictionDist(
            mean_m=x_end,
            std_m=self._sigma,
            p05_m=x_end - 1.645 * self._sigma,
            p95_m=x_end + 1.645 * self._sigma,
            hit_wall_prob=1.0 if hit_wall else 0.0,
        )
        validate_prediction(pred)
        ts = (0.0, round(0.5 * task.deadline_s, 4), task.deadline_s)
        xs = (0.0, round(0.5 * x_end, 4), round(x_end, 4))
        stds = (0.0, round(0.5 * self._sigma, 4), self._sigma)
        return pred, RolloutResult(times_s=ts, x_mean_m=xs, x_std_m=stds, hit_wall_prob=pred.hit_wall_prob)

    def feasible_action_probs(
        self,
        history: Sequence[HistoryStep],
        task: TaskSpec,
        candidate_impulses_ns: Sequence[float],
    ) -> List[float]:
        del history
        probs: List[float] = []
        inv_s = 1.0 / (self._sigma * math.sqrt(2.0))
        for j in candidate_impulses_ns:
            x_end, hw = _forward_tilted_1d(
                task.mass_kg, task.mu_base, self._theta, self._e, float(j), task.wall_m, task.deadline_s
            )
            if task.wall_m is not None and not hw:
                probs.append(0.0)
                continue
            hi = (task.goal_cam_m + task.tol_m - x_end) * inv_s
            lo = (task.goal_cam_m - task.tol_m - x_end) * inv_s
            p = 0.5 * (math.erf(hi) - math.erf(lo))
            probs.append(max(0.0, min(1.0, p)))
        validate_feasible_probs(probs, len(candidate_impulses_ns))
        return probs


class MockConflictDecisionPolicy:
    """Dev-1 stub illustrating soft-overlap skip, conflict probe, and locked-alarm stop."""

    policy_id = "mock-conflict-stopping-v1"

    def __init__(self, overlap_thresh: float = 0.90, chi2_thresh: float = 12.838):
        self._overlap_thresh = overlap_thresh
        self._chi2_thresh = chi2_thresh

    def decide(
        self,
        episode_id: str,
        history: Sequence[HistoryStep],
        task: TaskSpec,
        probe_menu: Sequence[ProbeAction],
        candidate_impulses_ns: Sequence[float],
        budget_used: int,
        budget_max: int,
        world_model: MockAnalyticWorldModel,
    ) -> AgentDecision:
        # Simplified mock Stage-1 residual check
        alarm_locked = False
        chi2_min = 0.8
        if history:
            reg_obs = [h.y_obs_m for h in history if h.phase == "regular"]
            if reg_obs and any(abs(y - 0.112) > 0.30 for y in reg_obs):
                alarm_locked = True
                chi2_min = 24.5

        if alarm_locked:
            dec = AgentDecision(
                schema_version=SCHEMA_VERSION,
                episode_id=episode_id,
                decision_type="abstain",
                stage1=Stage1Diagnosis(
                    status="ood_abstain",
                    alarm_locked=True,
                    chi2_min=chi2_min,
                    chi2_thresh=self._chi2_thresh,
                    family_probs={"N": 0.0, "W": 0.0, "S": 0.0, "F": 0.0, "T": 0.0},
                    reason="mock_residual_exceeded",
                ),
                budget_used=budget_used,
                budget_max=budget_max,
                max_feas_prob=0.0,
                overlap_satisfied=False,
                feasible_intervals=(),
                stop_reason="exit_b_alarm_locked_no_probe",
                abstain_reason="Stage-1 alarm locked: refuse wasted probe and unsafe execution",
            )
            validate_decision(dec)
            return dec

        probs = world_model.feasible_action_probs(history, task, candidate_impulses_ns)
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        max_p = probs[best_idx]
        best_j = float(candidate_impulses_ns[best_idx])

        feas_js = [float(candidate_impulses_ns[i]) for i, p in enumerate(probs) if p >= 0.50]
        intervals = (
            (ActionInterval("nominal_cluster", min(feas_js), max(feas_js), 1.0),)
            if feas_js
            else ()
        )
        overlap_ok = max_p >= self._overlap_thresh

        if not overlap_ok and budget_used < budget_max and probe_menu:
            chosen = probe_menu[-1]
            voi_map = {p.probe_id: round(0.18 if p.probe_id == chosen.probe_id else 0.06, 4) for p in probe_menu}
            dec = AgentDecision(
                schema_version=SCHEMA_VERSION,
                episode_id=episode_id,
                decision_type="probe",
                stage1=Stage1Diagnosis(
                    status="suspect",
                    alarm_locked=False,
                    chi2_min=4.2,
                    chi2_thresh=self._chi2_thresh,
                    family_probs={"N": 0.15, "W": 0.10, "S": 0.05, "F": 0.35, "T": 0.35},
                    theta_hat_deg=4.8,
                    reason="mock_action_conflict",
                ),
                budget_used=budget_used,
                budget_max=budget_max,
                max_feas_prob=round(max_p, 6),
                overlap_satisfied=False,
                feasible_intervals=intervals,
                stop_reason="continue_probe_to_resolve_conflict",
                next_probe=chosen,
                expected_voi=voi_map[chosen.probe_id],
                candidate_voi=voi_map,
            )
            validate_decision(dec)
            return dec

        _, rollout = world_model.predict_task_outcome(history, task, best_j)
        dec = AgentDecision(
            schema_version=SCHEMA_VERSION,
            episode_id=episode_id,
            decision_type="execute",
            stage1=Stage1Diagnosis(
                status="normal" if max_p >= self._overlap_thresh else "t_identified",
                alarm_locked=False,
                chi2_min=chi2_min,
                chi2_thresh=self._chi2_thresh,
                family_probs={"N": 0.90, "W": 0.03, "S": 0.02, "F": 0.03, "T": 0.02},
                reason="mock_ready_to_execute",
            ),
            budget_used=budget_used,
            budget_max=budget_max,
            max_feas_prob=round(max_p, 6),
            overlap_satisfied=overlap_ok,
            feasible_intervals=intervals,
            stop_reason="exit_a_overlap_zero_probe" if budget_used == 0 else "exit_a_post_probe_execute",
            final_impulse_ns=best_j,
            rollout=rollout,
        )
        validate_decision(dec)
        return dec


def run_demo() -> dict:
    """Run 3 illustrative episodes validating all 3 contract boundaries."""
    impulses = [round(1.0 + 0.05 * i, 4) for i in range(65)]
    probe_menu = [
        ProbeAction("rev_n0275", -1.1614, -0.275, None, 1.0, "reverse uphill probe"),
        ProbeAction("cal_0000", 0.0, 0.0, None, 1.0, "static camera calibration"),
        ProbeAction("fwd_0550", 1.6424, 0.55, None, 1.0, "long forward free slide"),
    ]
    cv = MockCVFrontend({"f_norm": 0.112, "f_p7": 0.220, "f_ood": -0.260})
    pol = MockConflictDecisionPolicy(overlap_thresh=0.90)

    # Episode 1: P0 soft-overlap zero-probe execute
    obs1 = cv.localize(FrameMeta("f_norm", "regular", 1.0))
    t1 = TaskSpec("p0_rebound", 1.05, 0.24, 0.46, 0.085, 1.40, 0.90)
    d1 = pol.decide(
        "ep_p0",
        [HistoryStep(0, "regular", 3.3, 0.55, obs1.y_hat_m or 0.0, obs1.sigma_cv_m)],
        t1, probe_menu, impulses, 0, 2, MockAnalyticWorldModel(0.25, 0.0, 0.65, 0.045),
    )

    # Episode 2: P7 wall-less transfer conflict -> probe request
    obs2 = cv.localize(FrameMeta("f_p7", "regular", 1.0))
    t2 = TaskSpec("p7_transfer", 1.05, 0.24, 0.60, 0.06, 1.40, None)
    d2 = pol.decide(
        "ep_p7",
        [HistoryStep(0, "regular", 3.3, 0.55, obs2.y_hat_m or 0.0, obs2.sigma_cv_m)],
        t2, probe_menu, impulses, 0, 2, MockAnalyticWorldModel(0.36, 4.8, 0.65, 0.12),
    )

    # Episode 3: Locked Stage-1 alarm -> immediate safe abstention (0 probes)
    obs3 = cv.localize(FrameMeta("f_ood", "regular", 1.0))
    d3 = pol.decide(
        "ep_ood",
        [HistoryStep(0, "regular", 3.3, 0.55, obs3.y_hat_m or 0.0, obs3.sigma_cv_m)],
        t1, probe_menu, impulses, 0, 2, MockAnalyticWorldModel(0.25, 0.0, 0.65, 0.045),
    )

    recs = [
        EpisodeRecord("ep_p0", "P0_stable", pol.policy_id, True, True, False, 0, True, False, d1.final_impulse_ns, 0.46, d1.stop_reason),
        EpisodeRecord("ep_p7", "P7_tilt_transfer", pol.policy_id, True, True, False, 1, False, False, 1.35, 0.58, "mock_resolved_after_probe"),
        EpisodeRecord("ep_ood", "P2_cam_shift", pol.policy_id, False, False, False, 0, False, True, None, None, d3.stop_reason),
    ]
    metrics = compute_core_metrics(recs, dp_lower_bound=0.33, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)
    return {
        "schema_version": SCHEMA_VERSION,
        "decisions": [
            {"id": d1.episode_id, "type": d1.decision_type, "final_j": d1.final_impulse_ns, "stop": d1.stop_reason},
            {"id": d2.episode_id, "type": d2.decision_type, "next_probe": d2.next_probe.probe_id if d2.next_probe else None, "voi": d2.expected_voi},
            {"id": d3.episode_id, "type": d3.decision_type, "alarm_locked": d3.stage1.alarm_locked, "budget_used": d3.budget_used},
        ],
        "metrics": metrics,
    }


if __name__ == "__main__":
    print(to_json_str(run_demo(), indent=2))
