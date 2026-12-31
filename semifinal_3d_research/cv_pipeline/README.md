# HIDDEN WORLD · Dev 3 CV Visual Localization Pipeline (`interface_v1`)

Implements `contracts.interface_v1.CVFrontend` (`OverheadCVFrontend`) for overhead optical-bench puck localization, bumper-gate detection, occlusion rejection, no-contact anti-leakage auditing, and CV-vs-Oracle closed-loop evaluation.

## Quick Commands (run inside repo `.venv`)

```powershell
$env:PYTHONPATH = "..\;..\contracts"
python -B -X utf8 export_frames.py        # Export 80 deterministic 1280x720 overhead frames
python -B -X utf8 check_no_leak.py        # No-contact anti-leakage audit (must PASS)
python -B -X utf8 eval_mae.py             # Localization MAE, occlusion recall & mock closed-loop smoke
python -B -X utf8 bench_cv_vs_oracle.py   # Paired CV closed-loop vs Oracle coordinate upper bound
python -B -X utf8 -m unittest -v test_cv_pipeline.py
```

## Anti-Leakage Guarantee (Invariant #5)
- `overhead_renderer.py` accepts ONLY camera-frame observable geometry (`x_cam_m`, `wall_m`, `occluded`, blur/noise) and NEVER hidden physics (`mu`, `e`, `tilt_deg`, true camera `bias`/`scale`).
- `check_no_leak.py` verifies `max_abs_pixel_diff == 0`, `max_y_hat_diff_m == 0.0`, and chance-level (`50.0%`) no-contact separability across 12 counterfactual twin pairs.
