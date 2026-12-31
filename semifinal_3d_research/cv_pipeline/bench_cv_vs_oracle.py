"""Paired benchmark: CV visual localization closed-loop vs Oracle camera-coordinate upper bound.

Runs deterministic paired episodes across 5 representative multi-factor regimes
(P0_normal, P1_friction, P2_cam_shift, P4_cancel_tilt, P7_tilt_transfer) comparing:
  - `oracle_coord`: Policy receives exact camera-frame position y_cam directly.
  - `cv_closed_loop`: Policy receives `OverheadCVFrontend.localize(frame)` extracted from
    a rendered 1280x720 overhead frame with realistic PSF blur & Gaussian sensor noise.

Outputs `cv_vs_oracle_report.json` with paired `compute_core_metrics()` summaries,
decision agreement rate, and per-group localization MAE for Dev 2 independent review
and the 1/3 22:00 hard gate.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from cv_pipeline.overhead_renderer import render_overhead_frame, save_bgr_image  # noqa: E402

CV_DIR = Path(__file__).resolve().parent
REPORT_PATH = CV_DIR / "cv_vs_oracle_report.json"


def _simulate_group_worlds(rng: np.random.Generator, group: str, n: int) -> List[Dict[str, Any]]:
    """Sample deterministic physical worlds for each multi-factor regime."""
    worlds = []
    for i in range(n):
        mu = 0.25
        e = 0.65
        tilt = 0.0
        bias = 0.0
        wall_task = 0.90
        goal = DEFAULT_CONSTANTS["GOAL_M"]
        tol = DEFAULT_CONSTANTS["TOL_M"]

        if group == "P0_normal":
            mu = float(rng.uniform(0.242, 0.258))
            e = float(rng.uniform(0.63, 0.67))
        elif group == "P1_friction":
            mu = float(rng.uniform(0.32, 0.38))
        elif group == "P2_cam_shift":
            bias = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.36))
        elif group == "P4_cancel_tilt":
            mu = float(rng.uniform(0.33, 0.37))
            tilt = float(rng.uniform(4.5, 5.8))
        elif group == "P7_tilt_transfer":
            mu = float(rng.uniform(0.24, 0.28))
            tilt = float(rng.uniform(4.2, 5.6))
            wall_task = None
            goal = DEFAULT_CONSTANTS["P7_GOAL_M"]
            tol = DEFAULT_CONSTANTS["P7_TOL_M"]
        else:
            raise ValueError(f"Unknown group {group}")

        worlds.append(
            {
                "world_id": f"{group}_{i:03d}",
                "group": group,
                "mu": mu,
                "e": e,
                "tilt_deg": tilt,
                "bias_m": bias,
                "wall_task": wall_task,
                "goal_m": goal,
                "tol_m": tol,
                "blur_sigma": float(rng.uniform(0.6, 1.3)),
                "img_noise_std": float(rng.uniform(4.0, 9.0)),
                "noise_seed": int(rng.integers(1, 10**7)),
            }
        )
    return worlds


def _run_episode(
    w: Dict[str, Any],
    *,
    mode: str,
    cv: OverheadCVFrontend,
    frame_dir: Path,
    pol: MockConflictDecisionPolicy,
    impulses: List[float],
    probe_menu: List[ProbeAction],
) -> Tuple[EpisodeRecord, str, float]:
    """Run one episode in either `oracle_coord` or `cv_closed_loop` mode."""
    # Regular step observation in true world -> camera frame
    x_reg_true, _ = _forward_tilted_1d(
        DEFAULT_CONSTANTS["M0_KG"],
        w["mu"],
        w["tilt_deg"],
        w["e"],
        DEFAULT_CONSTANTS["J0_NS"],
        DEFAULT_CONSTANTS["L0_M"],
        20.0,
    )
    y_cam_true = x_reg_true + w["bias_m"]
    # Clip into observable track range [-0.40, +0.98] for realistic camera FOV
    y_cam_true = float(np.clip(y_cam_true, -0.40, 0.98))

    if mode == "oracle_coord":
        y_obs = y_cam_true
        sigma_obs = 0.018
        abs_err_m = 0.0
    else:
        fname = f"{w['world_id']}.png"
        img = render_overhead_frame(
            x_cam_m=y_cam_true,
            wall_m=DEFAULT_CONSTANTS["L0_M"],
            occluded=False,
            blur_sigma=w["blur_sigma"],
            img_noise_std=w["img_noise_std"],
            seed=w["noise_seed"],
        )
        save_bgr_image(frame_dir / fname, img)
        obs = cv.localize(FrameMeta(w["world_id"], "regular", 1.0, image_path=fname))
        assert obs.valid and obs.y_hat_m is not None
        y_obs = obs.y_hat_m
        sigma_obs = obs.sigma_cv_m
        abs_err_m = abs(y_obs - y_cam_true)

    task = TaskSpec(
        task_id=w["group"],
        mass_kg=DEFAULT_CONSTANTS["TASK_M_KG"],
        mu_base=DEFAULT_CONSTANTS["TASK_MU"],
        goal_cam_m=w["goal_m"],
        tol_m=w["tol_m"],
        deadline_s=DEFAULT_CONSTANTS["TERM_TIME_S"],
        wall_m=w["wall_task"],
    )
    wm = MockAnalyticWorldModel(sigma_m=0.045 if w["wall_task"] is not None else 0.12)
    hist = [HistoryStep(0, "regular", DEFAULT_CONSTANTS["J0_NS"], DEFAULT_CONSTANTS["L0_M"], y_obs, sigma_obs)]

    dec = pol.decide(w["world_id"], hist, task, probe_menu, impulses, 0, 2, wm)
    validate_decision(dec)

    probes_used = 0
    if dec.decision_type == "probe" and dec.next_probe is not None:
        probes_used = 1
        # Simulate probe execution & second decision step
        x_pr_true, _ = _forward_tilted_1d(
            DEFAULT_CONSTANTS["M0_KG"],
            w["mu"],
            w["tilt_deg"],
            w["e"],
            dec.next_probe.impulse_ns,
            dec.next_probe.wall_m,
            20.0,
        )
        y_pr_cam = float(np.clip(x_pr_true + w["bias_m"], -0.40, 0.98))
        if mode == "oracle_coord":
            y_pr_obs, sig_pr = y_pr_cam, 0.018
        else:
            pfname = f"{w['world_id']}_p1.png"
            pimg = render_overhead_frame(
                x_cam_m=y_pr_cam,
                wall_m=dec.next_probe.wall_m,
                occluded=False,
                blur_sigma=w["blur_sigma"],
                img_noise_std=w["img_noise_std"],
                seed=w["noise_seed"] + 1,
            )
            save_bgr_image(frame_dir / pfname, pimg)
            pobs = cv.localize(FrameMeta(w["world_id"] + "_p1", "probe", 2.0, image_path=pfname))
            assert pobs.valid and pobs.y_hat_m is not None
            y_pr_obs, sig_pr = pobs.y_hat_m, pobs.sigma_cv_m
        hist.append(HistoryStep(1, "probe", dec.next_probe.impulse_ns, dec.next_probe.wall_m, y_pr_obs, sig_pr))
        # After 1 probe, force final execute/abstain decision using updated model
        wm_post = MockAnalyticWorldModel(sigma_m=0.03)
        dec = pol.decide(w["world_id"], hist, task, probe_menu, impulses, 1, 1, wm_post)
        validate_decision(dec)

    executed = dec.decision_type == "execute" and dec.final_impulse_ns is not None
    hit = False
    x_end = None
    if executed and dec.final_impulse_ns is not None:
        x_end, hit_wall = _forward_tilted_1d(
            task.mass_kg,
            w["mu"],
            w["tilt_deg"],
            w["e"],
            dec.final_impulse_ns,
            task.wall_m,
            task.deadline_s,
        )
        hit = abs(x_end - task.goal_cam_m) <= task.tol_m and (task.wall_m is None or hit_wall)

    rec = EpisodeRecord(
        episode_id=w["world_id"],
        group=w["group"],
        policy_id=mode,
        executed=executed,
        hit=hit,
        hc_err=bool(executed and not hit),
        probes_used=probes_used,
        overlap_before_probe=bool(dec.overlap_satisfied and probes_used == 0),
        alarm_locked_before_probe=bool(dec.stage1.alarm_locked),
        final_impulse_ns=dec.final_impulse_ns,
        x_end_m=None if x_end is None else round(float(x_end), 6),
        stop_reason=dec.stop_reason,
    )
    return rec, dec.decision_type, abs_err_m


def run_benchmark(n_per_group: int = 32, seed: int = 20270101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    groups = ("P0_normal", "P1_friction", "P2_cam_shift", "P4_cancel_tilt", "P7_tilt_transfer")
    impulses = [round(1.0 + 0.05 * i, 4) for i in range(65)]
    probe_menu = [
        ProbeAction("rev_n0275", -1.1614, -0.275, None, 1.0, "reverse uphill probe"),
        ProbeAction("cal_0000", 0.0, 0.0, None, 1.0, "static camera calibration"),
        ProbeAction("fwd_0550", 1.6424, 0.55, None, 1.0, "long forward free slide"),
    ]
    pol = MockConflictDecisionPolicy(overlap_thresh=0.90)

    oracle_recs: List[EpisodeRecord] = []
    cv_recs: List[EpisodeRecord] = []
    agreements = 0
    total = 0
    per_group_mae_mm: Dict[str, float] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cv = OverheadCVFrontend(base_dir=tmp_dir)

        for grp in groups:
            worlds = _simulate_group_worlds(rng, grp, n_per_group)
            errs_mm: List[float] = []
            for w in worlds:
                o_rec, o_dec, _ = _run_episode(
                    w, mode="oracle_coord", cv=cv, frame_dir=tmp_dir, pol=pol, impulses=impulses, probe_menu=probe_menu
                )
                c_rec, c_dec, err_m = _run_episode(
                    w, mode="cv_closed_loop", cv=cv, frame_dir=tmp_dir, pol=pol, impulses=impulses, probe_menu=probe_menu
                )
                oracle_recs.append(o_rec)
                cv_recs.append(c_rec)
                errs_mm.append(err_m * 1000.0)
                total += 1
                if o_dec == c_dec:
                    agreements += 1
            per_group_mae_mm[grp] = round(float(np.mean(errs_mm)), 3)

    m_oracle = compute_core_metrics(oracle_recs, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)
    m_cv = compute_core_metrics(cv_recs, fixed_ref_probes=1.0, lambda_err=1.0, probe_cost=0.05)

    report = {
        "schema_version": "latent-interface-v1.0",
        "seed": seed,
        "n_per_group": n_per_group,
        "total_worlds": total,
        "note": "Paired benchmark using MockConflictDecisionPolicy; swap in Dev 1 R4/Stage-2 policy directly via DecisionPolicy protocol.",
        "decision_agreement_rate": round(agreements / max(total, 1), 4),
        "per_group_cv_mae_mm": per_group_mae_mm,
        "oracle_coord_upper_bound": m_oracle,
        "cv_closed_loop": m_cv,
        "delta_cv_minus_oracle": {
            "hit_rate_pp": round((m_cv["hit_rate"] - m_oracle["hit_rate"]) * 100.0, 3),
            "hc_err_rate_pp": round((m_cv["hc_err_rate"] - m_oracle["hc_err_rate"]) * 100.0, 3),
            "u_net_diff": round(m_cv["u_net_mean"] - m_oracle["u_net_mean"], 6),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
