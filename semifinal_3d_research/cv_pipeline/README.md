# HIDDEN WORLD · Dev 3 CV Visual Localization Pipeline (`interface_v1`)

Implements `contracts.interface_v1.CVFrontend` (`OverheadCVFrontend`) for overhead optical-bench puck localization, bumper-gate detection, occlusion & out-of-FOV rejection, no-contact anti-leakage auditing, `integration/examples.json` CV verification, and CV-vs-Oracle closed-loop evaluation.

## Wide-FOV Calibration & Out-of-View Policy (Aligned with `rev_n0500`)

- **Default Calibration (`DEFAULT_CAL` / `WIDE_CAL`)**: `1280 × 720` overhead frame mapping **`[-0.85 m, +1.20 m]`** to horizontal pixels `[140.0, 1140.0]` (`px_per_m = 487.8049 px/m`, ~`2.05 mm/px`).
  - Covers the team's long reverse probe `rev_n0500` (nominal `-0.50 m`, reaching `-0.69 m` under `P2/P5` shifts) with zero left-edge drop-outs.
  - Legacy narrow range `[-0.45 m, +1.05 m]` is retained explicitly as `LEGACY_CAL` for archival comparison only.
- **No-Clipping Guarantee**: When the puck is occluded, completely outside the track aperture, partially cropped at the left/right ROI edge (`out_of_view_edge_cropped`), or outside calibrated FOV bounds (`out_of_calibrated_fov`), `OverheadCVFrontend.localize()` strictly returns `valid=False, y_hat_m=None` with a non-empty `reason` and **NEVER** clips coordinates to the boundary or zero-fills.

## `sigma_cv_m` Noise & Calibration Specification (For Dev 1 & Dev 2)

| Item | Specification |
|---|---|
| **Calibration Method** | Fixed linear pixel-to-meter mapping anchored by two overhead optical-bench fiducials at `x_min_m = -0.85 m` (`u = 140 px`) and `x_max_m = +1.20 m` (`u = 1140 px`), with intensity-weighted subpixel green-excess centroiding. |
| **Default `base_sigma_m`** | **`0.004 m` (4.0 mm)** — dynamically scaled by Laplacian blur factor and circularity penalty (`min 2.0 mm`). Conservatively upper-bounds both synthetic (`< 0.1 mm`) and Blender 5.3 OPTIX ray-traced (`0.745 mm`) localization MAE. |
| **Does `sigma_cv_m` include upstream physical/camera sensor noise?** | **NO.** `OverheadCVFrontend` outputs **pure visual localization standard deviation** (`~0.004 m`). It does **NOT** include upstream physical/camera sensor noise (Dev 2 training nominal range `0.015–0.075 m`, V1 nominal `0.045 m`). |
| **Variance Combination Rule (No Double-Counting / No Omission)** | When downstream environments (`dev2_environment/observation.py`) or Dev 1 Q6 combine independent upstream sensor noise `sigma_sensor` with CV localization std `obs.sigma_cv_m`, combine in quadrature: `sigma_obs_m = math.hypot(sigma_sensor, obs.sigma_cv_m)` and pass **`cv_includes_sensor_noise=True`** to Dev 1 Q6. Never substitute `confidence` for `sigma_cv_m`. |
| **Adapter Layer Field Note (P1 Clarity)** | `OverheadCVFrontend.localize()` strictly emits **pure visual std** (`~0.004 m`) in `CVObservation.sigma_cv_m`. Note that Dev 2's adapter (`dev2_environment/observation.py`) currently writes the quadrature-combined total std back into `CVObservation.sigma_cv_m` before passing to Q6 (`cv_includes_sensor_noise=True`). Downstream consumers reading raw `OverheadCVFrontend` output receive pure visual std; consumers reading `dev2_environment` receipts receive already-combined total std. |

## Quick Commands (run inside repo `.venv`)

```powershell
$env:PYTHONPATH = "..\;..\contracts"
python -B -X utf8 export_frames.py          # Export 86 wide-FOV 1280x720 overhead frames
python -B -X utf8 check_no_leak.py          # No-contact anti-leakage audit (must PASS)
python -B -X utf8 eval_mae.py               # Wide-FOV MAE, occlusion & out-of-FOV rejection
python -B -X utf8 verify_integration_cv.py  # Verify DEV3.md examples.json (f84/f85/f86 + dedup)
python -B -X utf8 bench_cv_vs_oracle.py     # Paired CV closed-loop vs Oracle upper bound
python -B -X utf8 -m unittest -v test_cv_pipeline.py
```

## Anti-Leakage Guarantee (Invariant #5)

- `overhead_renderer.py` accepts ONLY camera-frame observable geometry (`x_cam_m`, `wall_m`, `occluded`, blur/noise) and NEVER hidden physics (`mu`, `e`, `tilt_deg`, true camera `bias`/`scale`).
- `check_no_leak.py` verifies `max_abs_pixel_diff == 0`, `max_y_hat_diff_m == 0.0`, and chance-level (`50.0%`) no-contact separability across 12 counterfactual twin pairs.
