"""CVFrontend implementation conforming strictly to contracts/interface_v1.py.

Extracts puck camera-frame position (y_hat_m), calibrated visual uncertainty (sigma_cv_m),
bumper gate state (wall_detected), and validity/occlusion/out-of-FOV flags directly from
1280x720 overhead optical-bench images without any hidden ground-truth access.

Noise & Calibration Semantics (for Dev 1 / Dev 2 integration):
  - `base_sigma_m = 0.004 m` (4.0 mm) is PURE visual localization std (pixel-to-meter
    quantization ~2.05 mm/px on the wide [-0.85, +1.20] m FOV, scaled dynamically by
    Laplacian blur and circularity penalty; conservatively upper-bounds both synthetic
    <0.1 mm and Blender OPTIX 0.745 mm MAE).
  - `sigma_cv_m` does NOT include upstream physical/camera sensor noise (Dev 2 nominal
    training range 0.015-0.075 m, V1 nominal 0.045 m).
  - Downstream integrators combining independent upstream sensor noise `sigma_sensor`
    should form total observation std via `math.hypot(sigma_sensor, obs.sigma_cv_m)`
    and set `cv_includes_sensor_noise=True` when passing total std into Dev 1 Q6.
  - Out-of-view or edge-cropped detections strictly return `valid=False, y_hat_m=None`
    with an explicit reason; coordinates are NEVER clipped to the FOV boundary.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Ensure `contracts` package is importable whether called from repo root or subdir.
_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
if str(_SEMIFINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_SEMIFINAL_DIR))

from contracts.interface_v1 import (  # noqa: E402
    CVObservation,
    FrameMeta,
    validate_cv_observation,
)
from cv_pipeline.overhead_renderer import (  # noqa: E402
    DEFAULT_CAL,
    TrackCalibration,
    load_bgr_image,
)


class OverheadCVFrontend:
    """Subpixel color-centroid localizer implementing `contracts.CVFrontend`."""

    def __init__(
        self,
        cal: TrackCalibration = DEFAULT_CAL,
        *,
        base_sigma_m: float = 0.004,
        base_dir: Optional[Path] = None,
    ) -> None:
        self.cal = cal
        self.base_sigma_m = float(base_sigma_m)
        self.base_dir = Path(base_dir) if base_dir is not None else None

    def _resolve_path(self, image_path: Optional[str]) -> Optional[Path]:
        if not image_path:
            return None
        p = Path(image_path)
        if not p.is_absolute() and self.base_dir is not None:
            p = self.base_dir / p
        return p

    def _detect_wall(self, track_roi_bgr: np.ndarray) -> bool:
        """Detect lowered orange pneumatic bumper gate inside the track ROI."""
        hsv = cv2.cvtColor(track_roi_bgr, cv2.COLOR_BGR2HSV)
        # GateOrange BGR (66, 140, 255) -> OpenCV HSV around H~11, S~189, V~255
        mask = cv2.inRange(
            hsv,
            np.array([4, 110, 140], dtype=np.uint8),
            np.array([25, 255, 255], dtype=np.uint8),
        )
        return int(cv2.countNonZero(mask)) >= 350

    def _locate_puck(
        self, track_roi_bgr: np.ndarray, roi_x0: int
    ) -> Tuple[Optional[float], float, float, str]:
        """Return (u_hat_px, sigma_cv_m, confidence, reason) from track ROI."""
        hsv = cv2.cvtColor(track_roi_bgr, cv2.COLOR_BGR2HSV)
        # IonLime puck BGR (142, 241, 182) -> OpenCV HSV around H~48, S~105, V~241
        mask = cv2.inRange(
            hsv,
            np.array([34, 55, 130], dtype=np.uint8),
            np.array([72, 255, 255], dtype=np.uint8),
        )

        # Remove isolated salt-and-pepper noise pixels while preserving subpixel contour
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        expected_area = math.pi * (self.cal.puck_radius_px ** 2)

        best_idx = -1
        best_area = 0
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_idx = idx

        # Reject missing or severely occluded puck (< 35% of nominal disk area)
        if best_idx < 0 or best_area < 0.35 * expected_area:
            return None, max(self.base_sigma_m * 4.0, 0.025), 0.0, "puck_occluded_or_out_of_view"

        # Reject puck touching or cropped by left/right track ROI aperture (NEVER clip to edge)
        x_left = int(stats[best_idx, cv2.CC_STAT_LEFT])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        x_right = x_left + bw
        if x_left <= 2 or x_right >= track_roi_bgr.shape[1] - 2:
            return None, max(self.base_sigma_m * 4.0, 0.025), 0.0, "out_of_view_edge_cropped"

        # Check aspect ratio & fill ratio to catch partial arm occlusion
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        area_ratio = best_area / max(expected_area, 1.0)
        if aspect > 1.55 or area_ratio < 0.45 or area_ratio > 1.65:
            return None, max(self.base_sigma_m * 4.0, 0.025), 0.15, "puck_partially_occluded"

        # Subpixel intensity-weighted centroid using green-excess weights in padded bbox
        x0 = max(0, int(stats[best_idx, cv2.CC_STAT_LEFT]) - 3)
        y0 = max(0, int(stats[best_idx, cv2.CC_STAT_TOP]) - 3)
        x1 = min(track_roi_bgr.shape[1], x0 + bw + 6)
        y1 = min(track_roi_bgr.shape[0], y0 + bh + 6)

        patch = track_roi_bgr[y0:y1, x0:x1].astype(np.float64)
        # Green-channel excess cleanly isolates IonLime (#b6f18e) over dark background
        green_excess = np.clip(patch[:, :, 1] - 0.5 * (patch[:, :, 0] + patch[:, :, 2]) - 15.0, 0.0, None)
        weight_sum = float(green_excess.sum())
        if weight_sum <= 1e-6:
            return None, max(self.base_sigma_m * 4.0, 0.025), 0.0, "low_contrast_puck"

        xs = np.arange(x0, x1, dtype=np.float64)[None, :]
        u_local = float((green_excess * xs).sum() / weight_sum)
        u_hat_px = float(roi_x0) + u_local

        # Estimate dynamic uncertainty from circularity & edge sharpness
        circ_penalty = abs(1.0 - area_ratio) + 0.35 * max(0.0, aspect - 1.05)
        lap_var = float(cv2.Laplacian(patch[:, :, 1], cv2.CV_64F).var())
        blur_factor = 1.0 + max(0.0, (900.0 - min(lap_var, 900.0)) / 900.0)
        sigma_cv_m = max(self.base_sigma_m * blur_factor * (1.0 + circ_penalty), 0.002)

        confidence = float(np.clip(0.98 - 0.25 * circ_penalty - 0.08 * (blur_factor - 1.0), 0.50, 0.99))
        return u_hat_px, sigma_cv_m, confidence, "ok"

    def localize(self, frame: FrameMeta) -> CVObservation:
        """Estimate scalar puck position in camera coordinates from `FrameMeta`."""
        img_path = self._resolve_path(frame.image_path)
        if img_path is None or not img_path.exists():
            obs = CVObservation(
                frame_id=frame.frame_id,
                y_hat_m=None,
                sigma_cv_m=max(self.base_sigma_m * 5.0, 0.030),
                valid=False,
                wall_detected=False,
                confidence=0.0,
                reason="missing_image_file",
            )
            validate_cv_observation(obs)
            return obs

        img_bgr = load_bgr_image(img_path)
        ry = self.cal.rail_y_center_px
        rh = self.cal.rail_half_h_px
        roi_x0, roi_x1 = 105, 1175
        track_roi = img_bgr[ry - rh : ry + rh, roi_x0:roi_x1]

        wall_detected = self._detect_wall(track_roi)
        u_hat_px, sigma_cv_m, confidence, reason = self._locate_puck(track_roi, roi_x0)

        if u_hat_px is None:
            obs = CVObservation(
                frame_id=frame.frame_id,
                y_hat_m=None,
                sigma_cv_m=sigma_cv_m,
                valid=False,
                wall_detected=wall_detected,
                confidence=confidence,
                reason=reason,
            )
        else:
            y_hat_m = self.cal.px_to_m(u_hat_px)
            # Enforce calibrated FOV bounds strictly (zero slack); NEVER clip out-of-FOV coordinates
            if y_hat_m < self.cal.x_min_m or y_hat_m > self.cal.x_max_m:
                obs = CVObservation(
                    frame_id=frame.frame_id,
                    y_hat_m=None,
                    sigma_cv_m=max(self.base_sigma_m * 4.0, 0.025),
                    valid=False,
                    wall_detected=wall_detected,
                    confidence=0.0,
                    reason="out_of_calibrated_fov",
                )
            else:
                obs = CVObservation(
                    frame_id=frame.frame_id,
                    y_hat_m=round(float(y_hat_m), 6),
                    sigma_cv_m=round(float(sigma_cv_m), 6),
                    valid=True,
                    wall_detected=wall_detected,
                    confidence=round(float(confidence), 4),
                    reason="ok",
                )

        validate_cv_observation(obs)
        return obs
