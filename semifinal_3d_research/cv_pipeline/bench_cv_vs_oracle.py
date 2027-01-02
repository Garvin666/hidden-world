"""Paired benchmark: Dev 3 wide-FOV CV closed-loop vs Oracle/Sensor camera-coordinate upper bound.

Supports two explicitly labeled modes:
  1. `--real-e2e` (preferred when Dev 1 `dev1_core_algo` & Dev 2 `dev2_environment`/`dev2_transfer`
     are on PYTHONPATH): runs paired episodes across `wall` and `free` tasks using:
       - REAL Dev 3 `OverheadCVFrontend` (wide FOV [-0.85, +1.20] m, NO boundary clipping)
       - REAL Dev 2 `HiddenWorldEnv(engine="r3")` + `t4-slide-1-neural-public-v1` (85-frame neural model)
       - REAL Dev 1 `Q6Session` (`bridge/harness.py` `SessionLedger` + `ThreeMethodOnlyModel`)
     comparing `observation="sensor"` vs `observation="cv"` on identical seeds.
  2. Standalone fallback (`--mock-fallback`): runs wide-FOV paired benchmark on unified 121-point
     impulse axis [0.6, 5.5] N·s with `contracts/mock_stubs.py`, clearly labeled as mock policy.

Outputs `cv_pipeline/cv_vs_oracle_report.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
for _p in (str(_SEMIFINAL_DIR), str(_SEMIFINAL_DIR / "contracts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts.interface_v1 import (  # noqa: E402
    DEFAULT_CONSTANTS,
    EpisodeRecord,
    FrameMeta,
    HistoryStep,
    ProbeAction,
    TaskSpec,
    compute_core_metrics,
    validate_decision,
)
from contracts.mock_stubs import (  # noqa: E402
    MockAnalyticWorldModel,
    MockConflictDecisionPolicy,
    _forward_tilted_1d,
)
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.overhead_renderer import DEFAULT_CAL, render_overhead_frame, save_bgr_image  # noqa: E402

CV_DIR = Path(__file__).resolve().parent
REPORT_PATH = CV_DIR / "cv_vs_oracle_report.json"


def run_real_e2e_benchmark(*, n_per_kind: int = 16, seed_start: int = 100) -> Dict[str, Any]:
    """Run REAL 3-way paired benchmark: Dev 3 CV + Dev 2 R3 Env/T4 + Dev 1 Q6Session."""
    from dev2_environment.api import HiddenWorldEnv
    from dev2_environment.q6 import Q6Session, run_demo

    sensor_recs: List[EpisodeRecord] = []
    cv_recs: List[EpisodeRecord] = []
    abs_errs_mm: List[float] = []
    cv_invalid_frames = 0
    cv_total_frames = 0
    sensor_history_steps = 0
    cv_history_steps = 0
    history_len_mismatch_episodes = 0
    decision_matches = 0
    hit_matches = 0
    per_kind: Dict[str, Dict[str, Any]] = {}

    for kind in ("wall", "free"):
        k_sensor_hits = 0
        k_cv_hits = 0
        k_errs: List[float] = []
        for idx in range(n_per_kind):
            sd = seed_start + idx + (0 if kind == "wall" else 1000)
            env_s = HiddenWorldEnv(engine="r3", observation="sensor", budget=2, strict_axis=True, seed=sd)
            sess_s = Q6Session(env_s, kind=kind)
            r_s = run_demo(sess_s)

            env_c = HiddenWorldEnv(engine="r3", observation="cv", budget=2, strict_axis=True, seed=sd)
            sess_c = Q6Session(env_c, kind=kind)
            r_c = run_demo(sess_c)

            # Audit history step counts & actual CV frame drops without silent zip truncation
            s_hist = sess_s.ledger.history
            c_hist = sess_c.ledger.history
            sensor_history_steps += len(s_hist)
            cv_history_steps += len(c_hist)
            expected_cv_steps = 2 + int(r_c.probes_used)
            if len(c_hist) < expected_cv_steps:
                cv_invalid_frames += expected_cv_steps - len(c_hist)
            if len(s_hist) != len(c_hist):
                history_len_mismatch_episodes += 1
            for hs, hc in zip(s_hist, c_hist):
                cv_total_frames += 1
                err_mm = abs(float(hc.y_obs_m) - float(hs.y_obs_m)) * 1000.0
                abs_errs_mm.append(err_mm)
                k_errs.append(err_mm)

            k_sensor_hits += int(bool(r_s.hit))
            k_cv_hits += int(bool(r_c.hit))
            if r_s.stop_reason == r_c.stop_reason and r_s.probes_used == r_c.probes_used:
                decision_matches += 1
            if bool(r_s.hit) == bool(r_c.hit):
                hit_matches += 1

            for recs, r, pol_id in (
                (sensor_recs, r_s, "real_q6_dev2_sensor"),
                (cv_recs, r_c, "real_q6_dev2_cv"),
            ):
                recs.append(
                    EpisodeRecord(
                        episode_id=f"{kind}_{sd}",
                        group=kind,
                        policy_id=pol_id,
                        executed=bool(r.executed),
                        hit=bool(r.hit),
                        hc_err=bool(r.executed and not r.hit),
                        probes_used=int(r.probes_used),
                        overlap_before_probe=bool(r.probes_used == 0 and r.executed),
                        alarm_locked_before_probe=False,
                        final_impulse_ns=r.final_impulse_ns,
                        x_end_m=None if r.x_end_m is None else round(float(r.x_end_m), 6),
                        stop_reason=str(r.stop_reason),
                    )
                )

        per_kind[kind] = {
            "n": n_per_kind,
            "sensor_hit_rate": round(k_sensor_hits / n_per_kind, 4),
            "cv_hit_rate": round(k_cv_hits / n_per_kind, 4),
            "cv_vs_sensor_mae_mm": round(float(np.mean(k_errs)), 4) if k_errs else 0.0,
        }

    m_sensor = compute_core_metrics(sensor_recs, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)
    m_cv = compute_core_metrics(cv_recs, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)
    total = len(sensor_recs)

    report = {
        "schema_version": "latent-interface-v1.0",
        "mode": "real_3way_integration",
        "components_used": {
            "cv_frontend": "REAL cv_pipeline.OverheadCVFrontend (wide FOV [-0.85, +1.20] m, NO clipping)",
            "environment_and_world_model": "REAL dev2_environment.HiddenWorldEnv(engine='r3') + t4-slide-1-neural-public-v1 (85 frames, 121-point axis)",
            "decision_ledger": "REAL dev1_core_algo bridge/harness.py Q6Session",
            "mock_components": [],
        },
        "calibration_fov_m": [DEFAULT_CAL.x_min_m, DEFAULT_CAL.x_max_m],
        "sigma_cv_semantics": "pure_visual_std_combined_in_quadrature_with_upstream_sensor_noise",
        "total_worlds": total,
        "n_per_kind": n_per_kind,
        "seed_start": seed_start,
        "cv_frames_compared": cv_total_frames,
        "sensor_history_steps": sensor_history_steps,
        "cv_history_steps": cv_history_steps,
        "history_len_mismatch_episodes": history_len_mismatch_episodes,
        "cv_invalid_frames": cv_invalid_frames,
        "cv_vs_sensor_mae_mm": round(float(np.mean(abs_errs_mm)), 4) if abs_errs_mm else 0.0,
        "cv_vs_sensor_max_err_mm": round(float(np.max(abs_errs_mm)), 4) if abs_errs_mm else 0.0,
        "decision_agreement_rate": round(decision_matches / max(total, 1), 4),
        "hit_agreement_rate": round(hit_matches / max(total, 1), 4),
        "per_kind": per_kind,
        "oracle_coord_upper_bound": m_sensor,
        "cv_closed_loop": m_cv,
        "delta_cv_minus_oracle": {
            "hit_rate_pp": round((m_cv["hit_rate"] - m_sensor["hit_rate"]) * 100.0, 3),
            "hc_err_rate_pp": round((m_cv["hc_err_rate"] - m_sensor["hc_err_rate"]) * 100.0, 3),
            "u_net_diff": round(m_cv["u_net_mean"] - m_sensor["u_net_mean"], 6),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_mock_fallback_benchmark(n_per_group: int = 32, seed: int = 20270101) -> Dict[str, Any]:
    """Standalone wide-FOV paired benchmark using mock policy (when Dev 1/2 are not on PYTHONPATH)."""
    rng = np.random.default_rng(seed)
    impulses = [round(float(j), 6) for j in np.linspace(0.6, 5.5, 121)]
    probe_menu = [
        ProbeAction("rev_n0500", -1.5660459763365826, -0.50, None, 1.0, "long reverse free slide"),
        ProbeAction("cal_0000", 0.0, 0.0, None, 1.0, "static camera calibration"),
        ProbeAction("fwd_0750", 1.9178, 0.75, None, 1.0, "long forward free slide"),
    ]
    pol = MockConflictDecisionPolicy(overlap_thresh=0.90)
    oracle_recs: List[EpisodeRecord] = []
    cv_recs: List[EpisodeRecord] = []
    errs_mm: List[float] = []
    agreements = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cv = OverheadCVFrontend(cal=DEFAULT_CAL, base_dir=tmp_dir)
        for i in range(n_per_group):
            x_true = float(rng.uniform(-0.70, 0.90))
            fname = f"m_{i:03d}.png"
            save_bgr_image(
                tmp_dir / fname,
                render_overhead_frame(x_cam_m=x_true, wall_m=0.55, blur_sigma=0.8, img_noise_std=5.0, seed=seed + i),
            )
            obs = cv.localize(FrameMeta(f"m_{i:03d}", "regular", 1.0, image_path=fname))
            assert obs.valid and obs.y_hat_m is not None
            errs_mm.append(abs(obs.y_hat_m - x_true) * 1000.0)
            task = TaskSpec("T_reg", DEFAULT_CONSTANTS["TASK_M_KG"], DEFAULT_CONSTANTS["TASK_MU"], 0.46, 0.085, 1.40, 0.90)
            wm = MockAnalyticWorldModel(sigma_m=0.045)
            d_o = pol.decide(f"o_{i}", [HistoryStep(0, "regular", 3.3, 0.55, x_true, 0.018)], task, probe_menu, impulses, 0, 2, wm)
            d_c = pol.decide(f"c_{i}", [HistoryStep(0, "regular", 3.3, 0.55, obs.y_hat_m, obs.sigma_cv_m)], task, probe_menu, impulses, 0, 2, wm)
            validate_decision(d_o)
            validate_decision(d_c)
            if d_o.decision_type == d_c.decision_type:
                agreements += 1
            for recs, dec, pid in ((oracle_recs, d_o, "mock_oracle"), (cv_recs, d_c, "mock_cv")):
                ex = dec.decision_type == "execute" and dec.final_impulse_ns is not None
                x_end, hw = _forward_tilted_1d(task.mass_kg, 0.25, 0.0, 0.65, dec.final_impulse_ns or 3.2, task.wall_m, task.deadline_s)
                hit = ex and abs(x_end - task.goal_cam_m) <= task.tol_m and hw
                recs.append(EpisodeRecord(dec.episode_id, "mock", pid, ex, hit, ex and not hit, 0, dec.overlap_satisfied, dec.stage1.alarm_locked, dec.final_impulse_ns, round(x_end, 6), dec.stop_reason))

    m_o = compute_core_metrics(oracle_recs, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)
    m_c = compute_core_metrics(cv_recs, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)
    report = {
        "schema_version": "latent-interface-v1.0",
        "mode": "mock_fallback_standalone",
        "components_used": {
            "cv_frontend": "REAL cv_pipeline.OverheadCVFrontend (wide FOV [-0.85, +1.20] m)",
            "mock_components": ["MockAnalyticWorldModel", "MockConflictDecisionPolicy"],
        },
        "total_worlds": n_per_group,
        "cv_vs_sensor_mae_mm": round(float(np.mean(errs_mm)), 4),
        "decision_agreement_rate": round(agreements / max(n_per_group, 1), 4),
        "oracle_coord_upper_bound": m_o,
        "cv_closed_loop": m_c,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-e2e", action="store_true", help="Require real Dev 1 + Dev 2 integration")
    ap.add_argument("--mock-fallback", action="store_true", help="Force standalone mock-policy benchmark")
    ap.add_argument("--n-per-kind", type=int, default=16)
    args = ap.parse_args()
    if args.mock_fallback:
        rep = run_mock_fallback_benchmark(n_per_group=args.n_per_kind * 2)
    elif args.real_e2e:
        rep = run_real_e2e_benchmark(n_per_kind=args.n_per_kind)
    else:
        try:
            rep = run_real_e2e_benchmark(n_per_kind=args.n_per_kind)
        except ImportError:
            rep = run_mock_fallback_benchmark(n_per_group=args.n_per_kind * 2)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
