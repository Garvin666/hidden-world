"""Deterministic overhead optical-bench frame renderer (1280x720) for CV benchmarking.

Design & Anti-Leakage Guarantee:
  - Accepts ONLY observable camera-frame geometry (x_cam_m, wall_m, occluded,
    blur_sigma, img_noise_std, seed).
  - NEVER accepts hidden world physics (mu, e, tilt_deg, true_bias, true_scale).
  - Consequently, any two worlds with different hidden physics that share the
    same pre-contact observable puck position produce bit-for-bit identical pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class TrackCalibration:
    """Fixed overhead camera pixel-to-meter calibration (1280x720).

    Wide FOV default [-0.85 m, +1.20 m] covers the team's long reverse probe
    `rev_n0500` (nominal -0.50 m, up to ~-0.75 m under P2/P5 perturbations)
    without left-edge drop-outs. Pixel scale: 1000 px / 2.05 m = 487.80 px/m
    (~2.05 mm/px).
    """

    width_px: int = 1280
    height_px: int = 720
    x_min_m: float = -0.85
    x_max_m: float = 1.20
    u_left_px: float = 140.0
    u_right_px: float = 1140.0
    rail_y_center_px: int = 360
    rail_half_h_px: int = 58
    puck_radius_px: float = 18.0

    @property
    def px_per_m(self) -> float:
        return (self.u_right_px - self.u_left_px) / (self.x_max_m - self.x_min_m)

    def m_to_px(self, x_m: float) -> float:
        return self.u_left_px + (x_m - self.x_min_m) * self.px_per_m

    def px_to_m(self, u_px: float) -> float:
        return self.x_min_m + (u_px - self.u_left_px) / self.px_per_m


DEFAULT_CAL = TrackCalibration()
WIDE_CAL = DEFAULT_CAL
LEGACY_CAL = TrackCalibration(x_min_m=-0.45, x_max_m=1.05)


def save_bgr_image(path: Path, img_bgr: np.ndarray) -> None:
    """Save BGR image safely even when Windows paths contain non-ASCII characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    buf.tofile(str(path))


def load_bgr_image(path: Path) -> np.ndarray:
    """Load BGR image safely even when Windows paths contain non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Unable to decode image: {path}")
    return img


def render_overhead_frame(
    *,
    x_cam_m: Optional[float],
    wall_m: Optional[float] = None,
    occluded: bool = False,
    blur_sigma: float = 0.0,
    img_noise_std: float = 0.0,
    seed: int = 0,
    cal: TrackCalibration = DEFAULT_CAL,
) -> np.ndarray:
    """Render a synthetic 1280x720 overhead camera BGR frame of the optical bench.

    Color palette matches `world3d_02/build_blender_robot_scene.py`:
      - OpticalTop: #131d24 -> BGR (36, 29, 19)
      - TrackBed:   #1b2830 -> BGR (48, 40, 27)
      - AluFrame:   #2c3740 -> BGR (64, 55, 44)
      - IonLime:    #b6f18e -> BGR (142, 241, 182)  [workpiece puck]
      - GateOrange: #ff8c42 -> BGR (66, 140, 255)   [pneumatic bumper gate]
      - TickInk:    #9db5c2 -> BGR (194, 181, 157)  [cm ruler ticks]
    """
    h, w = cal.height_px, cal.width_px
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (24, 19, 12)  # Studio floor (#0c1318)

    # Optical bench top
    bench_top, bench_bot = 150, 570
    bench_l, bench_r = 70, 1210
    cv2.rectangle(img, (bench_l, bench_top), (bench_r, bench_bot), (36, 29, 19), -1)
    cv2.rectangle(img, (bench_l, bench_top), (bench_r, bench_bot), (64, 55, 44), 3)

    # Subtle optical breadboard grid holes (purely geometric, invariant to hidden physics)
    for gx in range(110, 1190, 40):
        for gy in range(180, 550, 40):
            if abs(gy - cal.rail_y_center_px) > cal.rail_half_h_px + 26:
                cv2.circle(img, (gx, gy), 2, (26, 22, 16), -1)

    # Linear track bed & titanium guide rails
    ry = cal.rail_y_center_px
    rh = cal.rail_half_h_px
    cv2.rectangle(img, (105, ry - rh), (1175, ry + rh), (48, 40, 27), -1)
    cv2.rectangle(img, (105, ry - rh - 10), (1175, ry - rh), (138, 126, 112), -1)
    cv2.rectangle(img, (105, ry + rh), (1175, ry + rh + 10), (138, 126, 112), -1)

    # Centimeter / decimeter ruler ticks along the lower bezel (adapts to calibration FOV)
    dm_lo = int(np.ceil(cal.x_min_m * 10.0))
    dm_hi = int(np.floor(cal.x_max_m * 10.0))
    for dm in range(dm_lo, dm_hi + 1):
        xm = dm * 0.1
        u = int(round(cal.m_to_px(xm)))
        if 110 <= u <= 1170:
            tick_h = 18 if dm % 2 == 0 else 11
            col = (194, 181, 157) if dm != 0 else (255, 220, 120)
            cv2.line(img, (u, ry + rh + 12), (u, ry + rh + 12 + tick_h), col, 2)

    # Calibration fiducial squares at x_min_m and x_max_m (cyan)
    for xm in (cal.x_min_m, cal.x_max_m):
        u = int(round(cal.m_to_px(xm)))
        cv2.rectangle(img, (u - 6, ry - rh - 28), (u + 6, ry - rh - 16), (255, 220, 120), -1)

    # Pneumatic bumper gate when lowered (wall_m is not None)
    if wall_m is not None:
        uw = int(round(cal.m_to_px(wall_m)))
        if 110 <= uw <= 1170:
            # Gate frame + bright orange impact pad facing -x
            cv2.rectangle(img, (uw, ry - rh + 4), (uw + 18, ry + rh - 4), (66, 140, 255), -1)
            cv2.rectangle(img, (uw + 18, ry - rh - 14), (uw + 28, ry + rh + 14), (92, 112, 128), -1)

    # Workpiece puck (subpixel anti-aliased rendering clipped naturally to track aperture [105, 1175])
    if x_cam_m is not None:
        u_exact = cal.m_to_px(x_cam_m)
        r = cal.puck_radius_px
        if (u_exact + r) > 105.0 and (u_exact - r) < 1175.0:
            pad = int(np.ceil(r)) + 4
            u0 = max(105, int(np.floor(u_exact)) - pad)
            u1 = min(1175, int(np.ceil(u_exact)) + pad + 1)
            v0 = max(0, ry - pad)
            v1 = min(h, ry + pad + 1)
            if u1 > u0 and v1 > v0:
                yy, xx = np.mgrid[v0:v1, u0:u1].astype(np.float64)
                dist = np.hypot(xx - u_exact, yy - float(ry))

                # Smooth anti-aliased alpha for outer ring (radius r) & inner core
                alpha_outer = np.clip(r + 0.5 - dist, 0.0, 1.0)[..., None]
                # IonLime puck body BGR (142, 241, 182) with subtle radial shading
                shade = np.clip(1.0 - 0.14 * (dist / max(r, 1.0)) ** 2, 0.80, 1.0)[..., None]
                puck_col = np.array([142.0, 241.0, 182.0], dtype=np.float64) * shade

                roi = img[v0:v1, u0:u1].astype(np.float64)
                blended = roi * (1.0 - alpha_outer) + puck_col * alpha_outer
                img[v0:v1, u0:u1] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    # Optional robotic arm occlusion across the puck (tests valid=False detection)
    if occluded:
        u_occ = int(round(cal.m_to_px(x_cam_m if x_cam_m is not None else 0.20)))
        cv2.rectangle(img, (u_occ - 38, 120), (u_occ + 38, 560), (96, 108, 118), -1)
        cv2.rectangle(img, (u_occ - 22, 120), (u_occ + 22, 560), (62, 74, 84), -1)

    # Optional realistic camera PSF blur and sensor Gaussian noise
    if blur_sigma > 0.0:
        ksize = max(3, int(round(blur_sigma * 6.0)) | 1)
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=blur_sigma, sigmaY=blur_sigma)

    if img_noise_std > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, img_noise_std, size=img.shape)
        img = np.clip(img.astype(np.float64) + noise, 0.0, 255.0).astype(np.uint8)

    return img
