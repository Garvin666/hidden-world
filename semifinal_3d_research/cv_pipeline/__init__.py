"""CV visual localization pipeline for HIDDEN WORLD (Dev 3, interface_v1)."""

from .cv_frontend import OverheadCVFrontend, TrackCalibration
from .overhead_renderer import DEFAULT_CAL, render_overhead_frame

__all__ = [
    "DEFAULT_CAL",
    "OverheadCVFrontend",
    "TrackCalibration",
    "render_overhead_frame",
]
