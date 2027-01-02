"""Verify Dev 3 CV contract against `integration/examples.json` (`DEV3.md`).

Covers:
  - `f84`: valid observation at +0.112 m (wall lowered), adds 1 HistoryStep.
  - `f85`: occluded observation -> `valid=False, y_hat_m=None`, zero false accepts,
           NO zero-fill, NO auto-retry, history delta = 0, executed probe still charges budget.
  - `f86`: valid negative coordinate at -0.260 m -> passed through faithfully; CV never self-locks.
  - `rev_n0500` & left-edge wide-FOV check (-0.50 m, -0.68 m) + out-of-FOV rejection (-0.95 m).
  - Duplicate frame / duplicate `event_id` delivery: history length and budget remain unchanged.

Writes `cv_pipeline/integration_cv_report.json` as part of Dev 3's handoff evidence pack.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
for _p in (str(_SEMIFINAL_DIR), str(_SEMIFINAL_DIR / "contracts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts.interface_v1 import (  # noqa: E402
    CVObservation,
    FrameMeta,
    HistoryStep,
    to_json_dict,
    validate_cv_observation,
)
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.overhead_renderer import (  # noqa: E402
    DEFAULT_CAL,
    render_overhead_frame,
    save_bgr_image,
)

CV_DIR = Path(__file__).resolve().parent
EXAMPLES_PATH = _SEMIFINAL_DIR / "integration" / "examples.json"
REPORT_PATH = CV_DIR / "integration_cv_report.json"


class MinimalEventLedger:
    """Minimal idempotent receipt/history ledger matching DEV3.md / integration/README.md."""

    def __init__(self, *, sigma_sensor_m: float = 0.018) -> None:
        self.sigma_sensor_m = float(sigma_sensor_m)
        self.seen_events: set[str] = set()
        self.seen_frames: set[str] = set()
        self.history: List[HistoryStep] = []
        self.budget_used: int = 0

    def ingest(
        self,
        *,
        event_id: str,
        frame: FrameMeta,
        obs: CVObservation,
        impulse_ns: float,
        wall_m: Optional[float],
    ) -> Tuple[bool, str]:
        validate_cv_observation(obs)
        if event_id in self.seen_events or frame.frame_id in self.seen_frames:
            return False, "duplicate_ignored"

        self.seen_events.add(event_id)
        self.seen_frames.add(frame.frame_id)

        # Executed probe action charges budget even if CV localization failed (occlusion/OOV)
        if frame.phase == "probe":
            self.budget_used += 1

        if not obs.valid or obs.y_hat_m is None:
            return True, f"invalid_no_history:{obs.reason}"

        sigma_total = round(math.hypot(self.sigma_sensor_m, obs.sigma_cv_m), 6)
        self.history.append(
            HistoryStep(
                step_idx=len(self.history),
                phase="probe" if frame.phase == "probe" else "regular",
                impulse_ns=float(impulse_ns),
                wall_m=wall_m,
                y_obs_m=float(obs.y_hat_m),
                sigma_obs_m=sigma_total,
            )
        )
        return True, "appended"


def verify_integration_cv(examples_path: Path = EXAMPLES_PATH) -> Dict[str, Any]:
    """Run real OverheadCVFrontend on rendered frames matching `integration/examples.json`."""
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    cv_cases = examples["cv_cases"]

    case_results: List[Dict[str, Any]] = []
    occluded_false_accepts = 0
    valid_abs_errs_mm: List[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cv = OverheadCVFrontend(cal=DEFAULT_CAL, base_dir=tmp_dir)

        for item in cv_cases:
            ev_id = item["event_id"]
            f_spec = item["frame"]
            expected_obs = item["observation"]
            fid = f_spec["frame_id"]

            is_valid_case = bool(expected_obs["valid"])
            x_true = expected_obs["y_hat_m"]
            wall_m = 0.55 if expected_obs["wall_detected"] else None

            fname = f"{fid}.png"
            img = render_overhead_frame(
                x_cam_m=0.112 if not is_valid_case else float(x_true),
                wall_m=wall_m,
                occluded=not is_valid_case,
                blur_sigma=0.7,
                img_noise_std=4.0,
                seed=20270102,
                cal=DEFAULT_CAL,
            )
            save_bgr_image(tmp_dir / fname, img)

            frame_meta = FrameMeta(
                frame_id=fid,
                phase=f_spec["phase"],
                timestamp_s=float(f_spec["timestamp_s"]),
                camera_id="overhead_0",
                image_path=fname,
                width_px=DEFAULT_CAL.width_px,
                height_px=DEFAULT_CAL.height_px,
            )
            obs = cv.localize(frame_meta)
            validate_cv_observation(obs)

            if not is_valid_case:
                if obs.valid or obs.y_hat_m is not None:
                    occluded_false_accepts += 1
            else:
                assert obs.valid and obs.y_hat_m is not None
                valid_abs_errs_mm.append(abs(obs.y_hat_m - float(x_true)) * 1000.0)

            # Test independent ledger + duplicate delivery on this case
            ledger = MinimalEventLedger(sigma_sensor_m=0.018)
            _, status1 = ledger.ingest(
                event_id=ev_id,
                frame=frame_meta,
                obs=obs,
                impulse_ns=3.3,
                wall_m=wall_m,
            )
            hist_len_after_1 = len(ledger.history)
            budget_after_1 = ledger.budget_used

            # Re-send exact same frame & same event_id
            _, status_dup_same = ledger.ingest(
                event_id=ev_id,
                frame=frame_meta,
                obs=obs,
                impulse_ns=3.3,
                wall_m=wall_m,
            )
            # Re-send a different frame_id sharing the SAME event_id
            alt_frame = FrameMeta(
                frame_id=f"{fid}_dup2",
                phase=frame_meta.phase,
                timestamp_s=frame_meta.timestamp_s + 0.02,
                camera_id=frame_meta.camera_id,
                image_path=fname,
                width_px=frame_meta.width_px,
                height_px=frame_meta.height_px,
            )
            alt_obs = cv.localize(alt_frame)
            _, status_dup_event = ledger.ingest(
                event_id=ev_id,
                frame=alt_frame,
                obs=alt_obs,
                impulse_ns=3.3,
                wall_m=wall_m,
            )

            case_results.append(
                {
                    "event_id": ev_id,
                    "frame_meta": to_json_dict(frame_meta),
                    "expected_valid": is_valid_case,
                    "expected_y_hat_m": x_true,
                    "cv_observation": to_json_dict(obs),
                    "abs_err_mm": None
                    if (not is_valid_case or obs.y_hat_m is None)
                    else round(abs(obs.y_hat_m - float(x_true)) * 1000.0, 4),
                    "history_len_after_first": hist_len_after_1,
                    "history_len_after_duplicate": len(ledger.history),
                    "budget_after_first": budget_after_1,
                    "budget_after_duplicate": ledger.budget_used,
                    "statuses": [status1, status_dup_same, status_dup_event],
                }
            )

        # Extra probe-budget test: occluded probe still charges budget once, duplicate does NOT
        occ_probe_fname = "f_occ_probe.png"
        save_bgr_image(
            tmp_dir / occ_probe_fname,
            render_overhead_frame(x_cam_m=-0.50, wall_m=None, occluded=True, cal=DEFAULT_CAL),
        )
        occ_probe_meta = FrameMeta("f_occ_probe", "probe", 2.0, image_path=occ_probe_fname)
        occ_probe_obs = cv.localize(occ_probe_meta)
        probe_ledger = MinimalEventLedger(sigma_sensor_m=0.045)
        probe_ledger.ingest(
            event_id="p_ev_1", frame=occ_probe_meta, obs=occ_probe_obs, impulse_ns=-1.566, wall_m=None
        )
        b_after_occ_probe = probe_ledger.budget_used
        h_after_occ_probe = len(probe_ledger.history)
        probe_ledger.ingest(
            event_id="p_ev_1", frame=occ_probe_meta, obs=occ_probe_obs, impulse_ns=-1.566, wall_m=None
        )

        # Extra wide-FOV reverse probe (-0.50 m, -0.68 m) and out-of-view (-0.95 m) checks
        wide_checks: List[Dict[str, Any]] = []
        for fid, x_true, exp_valid in (
            ("rev_n0500_nominal", -0.500, True),
            ("rev_n0500_shifted_p2", -0.680, True),
            ("rev_out_of_view_left", -0.950, False),
            ("fwd_out_of_view_right", 1.320, False),
        ):
            fn = f"{fid}.png"
            save_bgr_image(
                tmp_dir / fn,
                render_overhead_frame(x_cam_m=x_true, wall_m=None, blur_sigma=0.7, img_noise_std=4.0, seed=99, cal=DEFAULT_CAL),
            )
            obs = cv.localize(FrameMeta(fid, "probe", 2.5, image_path=fn))
            wide_checks.append(
                {
                    "frame_id": fid,
                    "x_true_m": x_true,
                    "expected_valid": exp_valid,
                    "actual_valid": obs.valid,
                    "y_hat_m": obs.y_hat_m,
                    "reason": obs.reason,
                    "abs_err_mm": None if obs.y_hat_m is None else round(abs(obs.y_hat_m - x_true) * 1000.0, 4),
                }
            )

    checks = {
        "f84_valid_and_accurate": (
            case_results[0]["cv_observation"]["valid"] is True
            and case_results[0]["abs_err_mm"] is not None
            and case_results[0]["abs_err_mm"] < 1.0
            and case_results[0]["history_len_after_first"] == 1
        ),
        "f85_occluded_null_no_zero_fill": (
            case_results[1]["cv_observation"]["valid"] is False
            and case_results[1]["cv_observation"]["y_hat_m"] is None
            and occluded_false_accepts == 0
            and case_results[1]["history_len_after_first"] == 0
        ),
        "f86_negative_passthrough_no_self_lock": (
            case_results[2]["cv_observation"]["valid"] is True
            and case_results[2]["cv_observation"]["y_hat_m"] < 0.0
            and case_results[2]["abs_err_mm"] is not None
            and case_results[2]["abs_err_mm"] < 1.0
            and case_results[2]["history_len_after_first"] == 1
        ),
        "duplicate_frame_idempotent": all(
            r["history_len_after_first"] == r["history_len_after_duplicate"]
            and r["budget_after_first"] == r["budget_after_duplicate"]
            for r in case_results
        ),
        "occluded_probe_charges_budget_once": (
            b_after_occ_probe == 1
            and h_after_occ_probe == 0
            and probe_ledger.budget_used == 1
            and len(probe_ledger.history) == 0
        ),
        "wide_fov_rev_and_oov_pass": all(
            w["actual_valid"] == w["expected_valid"]
            and (w["expected_valid"] or w["y_hat_m"] is None)
            for w in wide_checks
        ),
    }

    report = {
        "schema_version": "latent-interface-v1.0",
        "component": "real OverheadCVFrontend (wide FOV [-0.85, +1.20] m)",
        "ledger_component": "local MinimalEventLedger (unit idempotency check; real Dev1 Q6 SessionLedger is verified in bench_cv_vs_oracle.py --real-e2e)",
        "calibration_fov_m": [DEFAULT_CAL.x_min_m, DEFAULT_CAL.x_max_m],
        "sigma_cv_semantics": "pure_visual_localization_std_excluding_upstream_sensor_noise",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "occluded_false_accepts": occluded_false_accepts,
        "valid_cases_mae_mm": round(sum(valid_abs_errs_mm) / max(len(valid_abs_errs_mm), 1), 4),
        "checks": checks,
        "cv_cases": case_results,
        "occluded_probe_budget_check": {
            "budget_after_first": b_after_occ_probe,
            "budget_after_duplicate": probe_ledger.budget_used,
            "history_len_after_first": h_after_occ_probe,
            "history_len_after_duplicate": len(probe_ledger.history),
            "cv_observation": to_json_dict(occ_probe_obs),
        },
        "wide_fov_checks": wide_checks,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = verify_integration_cv()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep["status"] != "PASS":
        sys.exit(1)
