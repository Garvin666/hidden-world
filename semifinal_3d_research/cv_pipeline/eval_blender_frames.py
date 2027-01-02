"""Evaluate OverheadCVFrontend directly on real Blender Cycles GPU ray-traced frames."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
for _p in (str(_SEMIFINAL_DIR), str(_SEMIFINAL_DIR / "contracts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts.interface_v1 import FrameMeta  # noqa: E402
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.overhead_renderer import LEGACY_CAL, TrackCalibration, load_bgr_image  # noqa: E402

CV_DIR = Path(__file__).resolve().parent
BL_DIR = CV_DIR / "blender_frames"


def main() -> None:
    man = json.loads((BL_DIR / "blender_manifest.json").read_text(encoding="utf-8"))
    # Historical Blender renders used ortho_scale=1.92 (LEGACY_CAL [-0.45, +1.05] m)
    # unless the manifest explicitly declares a different calibration.
    cal_spec = man.get("calibration")
    if isinstance(cal_spec, dict) and "x_min_m" in cal_spec and "x_max_m" in cal_spec:
        cal = TrackCalibration(x_min_m=float(cal_spec["x_min_m"]), x_max_m=float(cal_spec["x_max_m"]))
    else:
        cal = LEGACY_CAL
    cv = OverheadCVFrontend(cal=cal, base_dir=BL_DIR)

    rows = []
    errs_mm = []
    wall_ok = 0
    for f in man["frames"]:
        obs = cv.localize(FrameMeta(f["frame_id"], f["phase"], 1.0, image_path=f["image_path"]))
        assert obs.valid and obs.y_hat_m is not None, f"Failed on {f['frame_id']}: {obs}"
        err_mm = abs(obs.y_hat_m - f["x_cam_true_m"]) * 1000.0
        errs_mm.append(err_mm)
        if obs.wall_detected == f["wall_present"]:
            wall_ok += 1
        rows.append(
            {
                "frame_id": f["frame_id"],
                "x_true_m": f["x_cam_true_m"],
                "y_hat_m": obs.y_hat_m,
                "abs_err_mm": round(err_mm, 3),
                "sigma_cv_mm": round(obs.sigma_cv_m * 1000.0, 3),
                "wall_detected": obs.wall_detected,
                "wall_present": f["wall_present"],
            }
        )

    # Check Blender ray-traced twin pixel zero-leakage
    img_a = load_bgr_image(BL_DIR / "images/bl_twin_00_a.png")
    img_b = load_bgr_image(BL_DIR / "images/bl_twin_00_b.png")
    twin_px_diff = int(np.max(np.abs(img_a.astype(np.int16) - img_b.astype(np.int16))))

    report = {
        "schema_version": "latent-interface-v1.0",
        "calibration_fov_m": [cal.x_min_m, cal.x_max_m],
        "render_backend": man["backend"],
        "blender_version": man["blender_version"],
        "n_frames": len(rows),
        "mae_mm": round(float(np.mean(errs_mm)), 3),
        "max_abs_err_mm": round(float(np.max(errs_mm)), 3),
        "wall_detection_accuracy": round(wall_ok / len(rows), 4),
        "twin_max_abs_pixel_diff": twin_px_diff,
        "frames": rows,
    }
    (CV_DIR / "blender_cv_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
