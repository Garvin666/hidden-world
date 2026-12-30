"""Unit tests for Team LATENT HIDDEN-WORLD interface_v1 contracts and mock stubs."""

from __future__ import annotations

import json
import math
import unittest

from interface_v1 import (
    SCHEMA_VERSION,
    ActionInterval,
    AgentDecision,
    CVObservation,
    EpisodeRecord,
    FrameMeta,
    HistoryStep,
    PredictionDist,
    ProbeAction,
    Stage1Diagnosis,
    TaskSpec,
    compute_core_metrics,
    to_json_str,
    validate_cv_observation,
    validate_decision,
    validate_feasible_probs,
    validate_prediction,
)
from mock_stubs import (
    MockAnalyticWorldModel,
    MockCVFrontend,
    MockConflictDecisionPolicy,
    run_demo,
)


def _diag(alarm_locked: bool = False) -> Stage1Diagnosis:
    return Stage1Diagnosis(
        status="ood_abstain" if alarm_locked else "normal",
        alarm_locked=alarm_locked,
        chi2_min=20.0 if alarm_locked else 1.2,
        chi2_thresh=12.838,
        family_probs={"N": 0.0 if alarm_locked else 1.0},
    )


class TestInterfaceV1(unittest.TestCase):
    def test_cv_observation_validation(self) -> None:
        validate_cv_observation(CVObservation("f1", 0.35, 0.02, True, False, 0.9, "ok"))
        validate_cv_observation(CVObservation("f2", None, 0.02, False, False, 0.0, "occluded"))

        with self.assertRaises(ValueError):
            validate_cv_observation(CVObservation("f3", float("nan"), 0.02, True))
        with self.assertRaises(ValueError):
            validate_cv_observation(CVObservation("f4", 0.1, 0.0, True))
        with self.assertRaises(ValueError):
            validate_cv_observation(CVObservation("f5", 0.1, 0.02, True, confidence=1.2))
        with self.assertRaises(ValueError):
            validate_cv_observation(CVObservation("f6", None, 0.02, False, reason=""))

    def test_prediction_and_probs_validation(self) -> None:
        validate_prediction(PredictionDist(0.45, 0.04, 0.38, 0.52, 0.8))
        validate_feasible_probs([0.0, 0.5, 1.0], 3)

        with self.assertRaises(ValueError):
            validate_prediction(PredictionDist(0.45, -0.01, 0.38, 0.52, 0.5))
        with self.assertRaises(ValueError):
            validate_prediction(PredictionDist(0.45, 0.04, 0.60, 0.52, 0.5))
        with self.assertRaises(ValueError):
            validate_prediction(PredictionDist(0.45, 0.04, 0.38, 0.52, 1.5))
        with self.assertRaises(ValueError):
            validate_feasible_probs([0.2, 0.5], 3)
        with self.assertRaises(ValueError):
            validate_feasible_probs([0.2, 1.1, 0.0], 3)

    def test_decision_safety_invariants(self) -> None:
        p = ProbeAction("fwd_0550", 1.6424, 0.55, None, 1.0)
        # Valid execute & abstain & probe
        validate_decision(
            AgentDecision(
                SCHEMA_VERSION, "e1", "execute", _diag(False), 0, 2, 0.95, True,
                (ActionInterval("N", 3.1, 3.3, 1.0),), "exit_a_overlap", final_impulse_ns=3.2,
            )
        )
        validate_decision(
            AgentDecision(
                SCHEMA_VERSION, "e2", "abstain", _diag(True), 0, 2, 0.0, False,
                (), "exit_b_alarm", abstain_reason="ood",
            )
        )
        validate_decision(
            AgentDecision(
                SCHEMA_VERSION, "e3", "probe", _diag(False), 0, 2, 0.5, False,
                (), "conflict", next_probe=p, expected_voi=0.12,
            )
        )

        # Forbidden: probing when Stage-1 alarm is already locked
        with self.assertRaises(ValueError):
            validate_decision(
                AgentDecision(
                    SCHEMA_VERSION, "bad1", "probe", _diag(True), 0, 2, 0.2, False,
                    (), "illegal_probe", next_probe=p,
                )
            )
        # Forbidden: budget overflow
        with self.assertRaises(ValueError):
            validate_decision(
                AgentDecision(
                    SCHEMA_VERSION, "bad2", "probe", _diag(False), 2, 2, 0.5, False,
                    (), "over_budget", next_probe=p,
                )
            )
        # Forbidden: mutually exclusive fields both populated
        with self.assertRaises(ValueError):
            validate_decision(
                AgentDecision(
                    SCHEMA_VERSION, "bad3", "execute", _diag(False), 0, 2, 0.95, True,
                    (), "mixed", next_probe=p, final_impulse_ns=3.2,
                )
            )
        with self.assertRaises(ValueError):
            validate_decision(
                AgentDecision(
                    SCHEMA_VERSION, "bad4", "abstain", _diag(True), 0, 2, 0.0, False,
                    (), "mixed_abs", final_impulse_ns=3.2, abstain_reason="ood",
                )
            )

    def test_json_rejects_nan(self) -> None:
        bad = PredictionDist(float("nan"), 0.04, 0.1, 0.2, 0.0)
        with self.assertRaises(ValueError):
            to_json_str(bad)

    def test_world_model_wall_and_wallless(self) -> None:
        wm = MockAnalyticWorldModel(mu_hat=0.36, theta_deg=4.8, e_hat=0.65, sigma_m=0.045)
        t_wall = TaskSpec("rebound", 1.05, 0.24, 0.46, 0.085, 1.40, 0.90)
        t_free = TaskSpec("p7", 1.05, 0.24, 0.60, 0.06, 1.40, None)

        p_obs = wm.predict_observation([], ProbeAction("rev", -1.1614, -0.275, None, 1.0))
        self.assertLess(p_obs.mean_m, 0.0)
        self.assertGreater(p_obs.mean_m, -0.20)  # uphill stops shorter than -0.275 m

        pred_w, ro_w = wm.predict_task_outcome([], t_wall, 3.2)
        pred_f, ro_f = wm.predict_task_outcome([], t_free, 1.35)
        self.assertIsNotNone(ro_w)
        self.assertIsNotNone(ro_f)
        self.assertEqual(pred_f.hit_wall_prob, 0.0)
        self.assertTrue(0.45 < pred_f.mean_m < 0.75)

        probs = wm.feasible_action_probs([], t_free, [1.0, 1.35, 2.5])
        self.assertGreater(probs[1], probs[0])
        self.assertGreater(probs[1], probs[2])

    def test_mock_cv_invalid_frame(self) -> None:
        cv = MockCVFrontend({"good": 0.25})
        self.assertTrue(cv.localize(FrameMeta("good", "probe", 0.5)).valid)
        bad = cv.localize(FrameMeta("missing", "probe", 0.6))
        self.assertFalse(bad.valid)
        self.assertIsNone(bad.y_hat_m)

    def test_compute_core_metrics_exact(self) -> None:
        recs = [
            # hit, 0 probes, overlap
            EpisodeRecord("1", "P0", "m", True, True, False, 0, True, False),
            # wrong_exec, 1 probe, overlap (wasted probe!)
            EpisodeRecord("2", "P0", "m", True, False, True, 1, True, False),
            # abstain, 0 probes, alarm_locked (no waste)
            EpisodeRecord("3", "P2", "m", False, False, False, 0, False, True),
            # abstain, 1 probe, alarm_locked (wasted probe!)
            EpisodeRecord("4", "P6", "m", False, False, False, 1, False, True),
        ]
        m = compute_core_metrics(recs, dp_lower_bound=0.25, fixed_ref_probes=1.0, lambda_err=2.0, probe_cost=0.1)
        self.assertAlmostEqual(m["hit_rate"], 0.25)
        self.assertAlmostEqual(m["hc_err_rate"], 0.25)
        self.assertAlmostEqual(m["abstain_rate"], 0.50)
        self.assertAlmostEqual(m["t_bar"], 0.50)
        self.assertEqual(m["t_p90"], 1)
        self.assertAlmostEqual(m["zero_probe_rate"], 0.50)
        self.assertAlmostEqual(m["excess_probes"], 0.25)
        self.assertAlmostEqual(m["competitive_ratio_rho"], 2.0)
        self.assertAlmostEqual(m["probe_saving_rate"], 0.50)
        # U_net: (1 - 0) + (0 - 2 - 0.1) + 0 + (0 - 0.1) = -1.2 / 4 = -0.3
        self.assertAlmostEqual(m["u_net_mean"], -0.30)
        self.assertAlmostEqual(m["wasted_probe_when_overlap_rate"], 0.50)
        self.assertAlmostEqual(m["wasted_probe_when_alarm_locked_rate"], 0.50)

    def test_end_to_end_demo_serializes_cleanly(self) -> None:
        out = run_demo()
        raw = to_json_str(out)
        parsed = json.loads(raw)
        self.assertEqual(parsed["schema_version"], SCHEMA_VERSION)
        self.assertEqual([d["type"] for d in parsed["decisions"]], ["execute", "probe", "abstain"])
        self.assertEqual(parsed["metrics"]["wasted_probe_when_alarm_locked_rate"], 0.0)
        self.assertTrue(math.isfinite(parsed["metrics"]["u_net_mean"]))

    def test_policy_never_leaks_probe_on_locked_alarm(self) -> None:
        pol = MockConflictDecisionPolicy()
        wm = MockAnalyticWorldModel()
        task = TaskSpec("p0", 1.05, 0.24, 0.46, 0.085, 1.40, 0.90)
        dec = pol.decide(
            "locked",
            [HistoryStep(0, "regular", 3.3, 0.55, -0.35, 0.045)],
            task,
            [ProbeAction("fwd", 1.64, 0.55, None, 1.0)],
            [2.0, 3.0],
            0,
            2,
            wm,
        )
        self.assertEqual(dec.decision_type, "abstain")
        self.assertTrue(dec.stage1.alarm_locked)
        self.assertEqual(dec.budget_used, 0)


if __name__ == "__main__":
    unittest.main()
