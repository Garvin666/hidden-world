"""Export deterministic 1280x720 overhead camera baseline frames & sanitized manifests.

Generates three isolated subsets under `cv_pipeline/baseline_frames/`:
  1. `clean` (24 frames): noiseless frames spanning [-0.35 m, +0.90 m], wall up/down.
  2. `noisy` (24 frames): realistic camera PSF blur + Gaussian pixel noise.
  3. `occluded` (8 frames): robotic-arm occlusion & missing-puck cases (`valid=False`).
  4. `no_contact_twins` (12 counterfactual pairs = 24 frames): identical pre-contact
     camera position with different hidden (mu, e) to verify ZERO visual leakage.

Separates public `FrameMeta` (`public_frames.json`, zero hidden truth) from evaluator
labels (`eval_labels.json`, read ONLY by `eval_mae.py` and `check_no_leak.py`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
if str(_SEMIFINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_SEMIFINAL_DIR))

from contracts.interface_v1 import FrameMeta, to_json_dict  # noqa: E402
from cv_pipeline.overhead_renderer import (  # noqa: E402
    DEFAULT_CAL,
    render_overhead_frame,
    save_bgr_image,
)

CV_DIR = Path(__file__).resolve().parent
OUT_DIR = CV_DIR / "baseline_frames"


def export_baseline_dataset(out_dir: Path = OUT_DIR, seed: int = 20261231) -> Dict[str, Any]:
    """Generate baseline overhead PNG frames and split public/eval manifests."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    public_frames: List[Dict[str, Any]] = []
    eval_labels: List[Dict[str, Any]] = []

    def _add_sample(
        *,
        frame_id: str,
        subset: str,
        phase: str,
        timestamp_s: float,
        x_cam_m: float | None,
        wall_m: float | None,
        occluded: bool,
        blur_sigma: float,
        img_noise_std: float,
        noise_seed: int,
        twin_pair_id: str | None = None,
        hidden_group_tag: str | None = None,
    ) -> None:
        rel_path = f"images/{frame_id}.png"
        img = render_overhead_frame(
            x_cam_m=x_cam_m,
            wall_m=wall_m,
            occluded=occluded,
            blur_sigma=blur_sigma,
            img_noise_std=img_noise_std,
            seed=noise_seed,
            cal=DEFAULT_CAL,
        )
        save_bgr_image(out_dir / rel_path, img)

        meta = FrameMeta(
            frame_id=frame_id,
            phase=phase,  # type: ignore[arg-type]
            timestamp_s=round(float(timestamp_s), 4),
            camera_id="overhead_0",
            image_path=rel_path,
            width_px=DEFAULT_CAL.width_px,
            height_px=DEFAULT_CAL.height_px,
        )
        public_frames.append(to_json_dict(meta))
        eval_labels.append(
            {
                "frame_id": frame_id,
                "subset": subset,
                "expected_valid": (not occluded) and (x_cam_m is not None),
                "x_cam_true_m": None if x_cam_m is None else round(float(x_cam_m), 6),
                "wall_present": wall_m is not None,
                "twin_pair_id": twin_pair_id,
                "hidden_group_tag": hidden_group_tag,
            }
        )

    # 1. Clean subset (24 frames spanning wide FOV [-0.80 m, +1.12 m], incl. rev_n0500)
    clean_xs = np.linspace(-0.80, 1.12, 24)
    for i, xm in enumerate(clean_xs):
        wall = 0.55 if (i % 3 == 0 and xm < 0.46) else (0.90 if (i % 3 == 1 and xm < 0.80) else None)
        phase = "regular" if wall == 0.55 else ("execute" if wall == 0.90 else "probe")
        _add_sample(
            frame_id=f"clean_{i:03d}",
            subset="clean",
            phase=phase,
            timestamp_s=0.40 + 0.05 * i,
            x_cam_m=float(xm),
            wall_m=wall,
            occluded=False,
            blur_sigma=0.0,
            img_noise_std=0.0,
            noise_seed=1000 + i,
        )

    # 2. Noisy + blurred subset (24 frames spanning wide FOV [-0.78 m, +1.10 m])
    noisy_xs = rng.uniform(-0.78, 1.10, size=24)
    for i, xm in enumerate(noisy_xs):
        wall = 0.55 if (i % 2 == 0 and xm < 0.45) else None
        blur = float(rng.uniform(0.6, 1.4))
        nstd = float(rng.uniform(4.0, 10.0))
        _add_sample(
            frame_id=f"noisy_{i:03d}",
            subset="noisy",
            phase="regular" if wall is not None else "probe",
            timestamp_s=1.00 + 0.05 * i,
            x_cam_m=float(xm),
            wall_m=wall,
            occluded=False,
            blur_sigma=blur,
            img_noise_std=nstd,
            noise_seed=2000 + i,
        )

    # 3. Occluded / missing puck stress subset (8 frames)
    for i in range(8):
        missing = i >= 6
        xm = None if missing else float(rng.uniform(-0.55, 0.75))
        _add_sample(
            frame_id=f"occ_{i:03d}",
            subset="occluded",
            phase="probe",
            timestamp_s=2.00 + 0.05 * i,
            x_cam_m=xm,
            wall_m=0.55 if i % 2 == 0 else None,
            occluded=not missing,
            blur_sigma=0.8,
            img_noise_std=5.0,
            noise_seed=3000 + i,
        )

    # 4. Out-of-view & edge-cropped stress subset (8 frames, incl. tight 3 mm OOV; must return valid=False)
    oov_xs = (-1.05, -0.95, -0.89, -0.853, 1.203, 1.25, 1.31, 1.42)
    for i, xm in enumerate(oov_xs):
        _add_sample(
            frame_id=f"oov_{i:03d}",
            subset="out_of_view",
            phase="probe",
            timestamp_s=2.50 + 0.05 * i,
            x_cam_m=float(xm),
            wall_m=None,
            occluded=False,
            blur_sigma=0.7,
            img_noise_std=4.5,
            noise_seed=3500 + i,
        )
        # Override expected_valid because puck is outside calibrated FOV [-0.85, +1.20] m
        eval_labels[-1]["expected_valid"] = False

    # 5. No-contact counterfactual twin pairs (12 pairs = 24 frames)
    # World A (e=0.52, mu=0.25) vs World B (e=0.82, mu=0.35) BEFORE contact/motion
    twin_xs = np.linspace(-0.65, 0.65, 12)
    for i, xm in enumerate(twin_xs):
        pair_id = f"pair_{i:02d}"
        shared_noise_seed = 4000 + i
        for side, hidden_tag in (("a", "world_A_hidden"), ("b", "world_B_hidden")):
            _add_sample(
                frame_id=f"twin_{i:02d}_{side}",
                subset="no_contact_twins",
                phase="probe",
                timestamp_s=0.10,
                x_cam_m=float(xm),
                wall_m=0.55 if (i % 2 == 0 and xm < 0.45) else None,
                occluded=False,
                blur_sigma=0.7,
                img_noise_std=4.0,
                noise_seed=shared_noise_seed,
                twin_pair_id=pair_id,
                hidden_group_tag=hidden_tag,
            )

    summary = {
        "schema_version": "latent-interface-v1.0",
        "seed": seed,
        "total_frames": len(public_frames),
        "counts": {
            "clean": 24,
            "noisy": 24,
            "occluded": 8,
            "out_of_view": 8,
            "no_contact_twins": 24,
        },
        "calibration": {
            "width_px": DEFAULT_CAL.width_px,
            "height_px": DEFAULT_CAL.height_px,
            "x_min_m": DEFAULT_CAL.x_min_m,
            "x_max_m": DEFAULT_CAL.x_max_m,
            "u_left_px": DEFAULT_CAL.u_left_px,
            "u_right_px": DEFAULT_CAL.u_right_px,
            "px_per_m": round(DEFAULT_CAL.px_per_m, 4),
        },
    }

    (out_dir / "public_frames.json").write_text(
        json.dumps({"summary": summary, "frames": public_frames}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "eval_labels.json").write_text(
        json.dumps({"summary": summary, "labels": eval_labels}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    info = export_baseline_dataset()
    print(json.dumps(info, indent=2, ensure_ascii=False))
