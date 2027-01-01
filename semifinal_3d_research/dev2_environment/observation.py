"""Camera-side processing. Takes a noisy camera coordinate, never a World."""
from dataclasses import replace
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from contracts.interface_v1 import CVObservation, validate_cv_observation


def check_cv():
    from cv_pipeline.cv_frontend import OverheadCVFrontend
    from cv_pipeline.overhead_renderer import TrackCalibration
    return OverheadCVFrontend(TrackCalibration(x_min_m=-.85, x_max_m=1.20))


def read(mode, frame, y, sigma, wall, occluded):
    if mode == "sensor":
        return CVObservation(frame.frame_id, y, sigma, True, wall_detected=wall is not None)

    from cv_pipeline.overhead_renderer import render_overhead_frame, save_bgr_image
    frontend = check_cv()
    # Keep the path out of the public receipt and out of deterministic replay.
    with TemporaryDirectory(prefix="hw-frame-") as root:
        png = Path(root) / "frame.png"
        image = render_overhead_frame(x_cam_m=y, wall_m=wall, cal=frontend.cal,
                                      occluded=occluded)
        save_bgr_image(png, image)
        obs = frontend.localize(replace(frame, image_path=str(png)))
    validate_cv_observation(obs)
    if obs.frame_id != frame.frame_id or (not obs.valid and obs.y_hat_m is not None):
        raise ValueError("CV returned an inconsistent observation")
    # Public sigma is total measurement uncertainty. Q6 must not add it again.
    return replace(obs, sigma_cv_m=hypot(sigma, obs.sigma_cv_m))
