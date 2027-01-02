"""Evaluate OverheadCVFrontend localization MAE, wall accuracy, occlusion recall,
and end-to-end compatibility with contracts/mock_stubs.py.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
for _p in (str(_SEMIFINAL_DIR), str(_SEMIFINAL_DIR / "contracts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts.interface_v1 import (  # noqa: E402
    DEFAULT_CONSTANTS,
    FrameMeta,
    HistoryStep,
    ProbeAction,
    TaskSpec,
    validate_decision,
)
from contracts.mock_stubs import (  # noqa: E402
    MockAnalyticWorldModel,
    MockConflictDecisionPolicy,
)
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.export_frames import OUT_DIR  # noqa: E402
from cv_pipeline.overhead_renderer import render_overhead_frame, save_bgr_image  # noqa: E402


def _summarize_errors(errs_m: List[float], sigmas_m: List[float]) -> Dict[str, float]:
    arr = np.asarray(errs_m, dtype=np.float64)
    abs_arr = np.abs(arr)
    sig_arr = np.asarray(sigmas_m, dtype=np.float64)
    rmse = float(math.sqrt(float(np.mean(arr ** 2)))) if len(arr) else 0.0
    return {
        "n": int(len(arr)),
        "mae_m": round(float(np.mean(abs_arr)), 6),
        "mae_mm": round(float(np.mean(abs_arr)) * 1000.0, 3),
        "rmse_mm": round(rmse * 1000.0, 3),
        "p95_abs_err_mm": round(float(np.percentile(abs_arr, 95)) * 1000.0, 3),
        "max_abs_err_mm": round(float(np.max(abs_arr)) * 1000.0, 3),
        "mean_sigma_cv_mm": round(float(np.mean(sig_arr)) * 1000.0, 3),
    }


def evaluate_cv_pipeline(data_dir: Path = OUT_DIR) -> Dict[str, Any]:
    """Run full CV localization benchmark and closed-loop contract smoke test."""
    pub = json.loads((data_dir / "public_frames.json").read_text(encoding="utf-8"))
    labels = json.loads((data_dir / "eval_labels.json").read_text(encoding="utf-8"))["labels"]
    meta_by_id = {f["frame_id"]: FrameMeta(**f) for f in pub["frames"]}

    cv = OverheadCVFrontend(base_dir=data_dir)

    subset_errs: Dict[str, List[float]] = {
        "clean": [],
        "noisy": [],
        "no_contact_twins": [],
        "left_negative_rev": [],
    }
    subset_sigs: Dict[str, List[float]] = {
        "clean": [],
        "noisy": [],
        "no_contact_twins": [],
        "left_negative_rev": [],
    }
    wall_correct_all = 0
    wall_total_all = 0
    wall_correct_valid = 0
    wall_total_valid = 0
    valid_tp = 0
    valid_total = 0
    occ_rejected = 0
    occ_total = 0
    oov_rejected = 0
    oov_total = 0
    false_accept_invalid = 0

    for row in labels:
        meta = meta_by_id[row["frame_id"]]
        obs = cv.localize(meta)
        subset = row["subset"]

        wall_total_all += 1
        if obs.wall_detected == row["wall_present"]:
            wall_correct_all += 1

        if row["expected_valid"]:
            valid_total += 1
            wall_total_valid += 1
            if obs.wall_detected == row["wall_present"]:
                wall_correct_valid += 1
            if obs.valid and obs.y_hat_m is not None:
                valid_tp += 1
                err = float(obs.y_hat_m) - float(row["x_cam_true_m"])
                subset_errs[subset].append(err)
                subset_sigs[subset].append(float(obs.sigma_cv_m))
                if float(row["x_cam_true_m"]) <= -0.45:
                    subset_errs["left_negative_rev"].append(err)
                    subset_sigs["left_negative_rev"].append(float(obs.sigma_cv_m))
        else:
            if obs.valid:
                false_accept_invalid += 1
            if subset == "out_of_view":
                oov_total += 1
                if not obs.valid:
                    oov_rejected += 1
            else:
                occ_total += 1
                if not obs.valid:
                    occ_rejected += 1

    # End-to-end closed-loop smoke test plugging real OverheadCVFrontend into Dev 1/2 stubs
    smoke_dir = data_dir / "smoke_frames"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_cv = OverheadCVFrontend(base_dir=smoke_dir)
    wm = MockAnalyticWorldModel()
    pol = MockConflictDecisionPolicy(overlap_thresh=0.90)
    impulses = [round(float(j), 6) for j in np.linspace(0.6, 5.5, 121)]
    probe_menu = [
        ProbeAction("rev_n0500", -1.5660459763365826, -0.50, None, 1.0, "long reverse free slide"),
        ProbeAction("cal_0000", 0.0, 0.0, None, 1.0, "static camera calibration"),
        ProbeAction("fwd_0750", 1.9178, 0.75, None, 1.0, "long forward free slide"),
    ]
    task_reg = TaskSpec("T_reg", DEFAULT_CONSTANTS["TASK_M_KG"], DEFAULT_CONSTANTS["TASK_MU"], 0.46, 0.085, 1.40, 0.90)
    task_p7 = TaskSpec("P7_transfer", DEFAULT_CONSTANTS["TASK_M_KG"], DEFAULT_CONSTANTS["TASK_MU"], 0.60, 0.06, 1.40, None)

    smoke_results = []
    for ep_id, x_true, wall_m, task, wm_eval in (
        ("ep_cv_p0", 0.112, 0.55, task_reg, wm),
        ("ep_cv_p7", 0.220, 0.55, task_p7, MockAnalyticWorldModel(sigma_m=0.12)),
        ("ep_cv_ood", -0.260, 0.55, task_reg, wm),
        ("ep_cv_rev500", -0.680, None, task_reg, wm),
    ):
        fname = f"{ep_id}.png"
        img = render_overhead_frame(x_cam_m=x_true, wall_m=wall_m, blur_sigma=0.8, img_noise_std=5.0, seed=77)
        save_bgr_image(smoke_dir / fname, img)
        obs = smoke_cv.localize(FrameMeta(ep_id, "regular", 1.0, image_path=fname))
        assert obs.valid and obs.y_hat_m is not None
        hist = [HistoryStep(0, "regular", 3.3, wall_m, obs.y_hat_m, obs.sigma_cv_m)]
        dec = pol.decide(ep_id, hist, task, probe_menu, impulses, 0, 2, wm_eval)
        validate_decision(dec)
        smoke_results.append(
            {
                "episode_id": ep_id,
                "x_true_m": x_true,
                "y_hat_m": obs.y_hat_m,
                "abs_err_mm": round(abs(obs.y_hat_m - x_true) * 1000.0, 3),
                "sigma_cv_mm": round(obs.sigma_cv_m * 1000.0, 3),
                "decision_type": dec.decision_type,
                "stop_reason": dec.stop_reason,
            }
        )

    report = {
        "schema_version": "latent-interface-v1.0",
        "calibration_fov_m": [cv.cal.x_min_m, cv.cal.x_max_m],
        "px_per_m": round(cv.cal.px_per_m, 4),
        "sigma_cv_semantics": "pure_visual_localization_std_excluding_upstream_sensor_noise",
        "subsets": {
            name: _summarize_errors(subset_errs[name], subset_sigs[name])
            for name in ("clean", "noisy", "no_contact_twins", "left_negative_rev")
        },
        "valid_detection_rate": round(valid_tp / max(valid_total, 1), 4),
        "occlusion_rejection_rate": round(occ_rejected / max(occ_total, 1), 4),
        "out_of_view_rejection_rate": round(oov_rejected / max(oov_total, 1), 4),
        "false_accept_invalid_count": false_accept_invalid,
        "wall_detection_accuracy_valid": round(wall_correct_valid / max(wall_total_valid, 1), 4),
        "wall_detection_accuracy_all": round(wall_correct_all / max(wall_total_all, 1), 4),
        "closed_loop_smoke": smoke_results,
    }
    (data_dir / "cv_mae_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = evaluate_cv_pipeline()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
