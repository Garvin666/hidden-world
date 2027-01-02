"""Automated unit & audit tests for Dev 3 CV localization pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from contracts.interface_v1 import FrameMeta
from cv_pipeline.check_no_leak import run_no_leak_audit
from cv_pipeline.cv_frontend import OverheadCVFrontend
from cv_pipeline.eval_mae import evaluate_cv_pipeline
from cv_pipeline.export_frames import export_baseline_dataset
from cv_pipeline.overhead_renderer import DEFAULT_CAL, render_overhead_frame, save_bgr_image
from cv_pipeline.verify_integration_cv import verify_integration_cv


class TestCVPipeline(unittest.TestCase):
    def test_wide_fov_calibration_bounds(self) -> None:
        self.assertAlmostEqual(DEFAULT_CAL.x_min_m, -0.85)
        self.assertAlmostEqual(DEFAULT_CAL.x_max_m, 1.20)

    def test_export_no_leak_and_mae_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "baseline_frames"
            summary = export_baseline_dataset(out_dir=data_dir, seed=20261231)
            self.assertEqual(summary["total_frames"], 88)

            audit = run_no_leak_audit(data_dir=data_dir)
            self.assertEqual(audit["audit_status"], "PASS")
            self.assertEqual(audit["max_abs_pixel_diff"], 0)
            self.assertEqual(audit["max_y_hat_diff_m"], 0.0)

            mae = evaluate_cv_pipeline(data_dir=data_dir)
            self.assertEqual(mae["valid_detection_rate"], 1.0)
            self.assertEqual(mae["occlusion_rejection_rate"], 1.0)
            self.assertEqual(mae["out_of_view_rejection_rate"], 1.0)
            self.assertEqual(mae["false_accept_invalid_count"], 0)
            self.assertEqual(mae["wall_detection_accuracy_valid"], 1.0)
            self.assertGreaterEqual(mae["wall_detection_accuracy_all"], 0.95)
            # Clean MAE < 1.0 mm, noisy MAE < 3.0 mm, left negative rev < 2.0 mm
            self.assertLess(mae["subsets"]["clean"]["mae_mm"], 1.0)
            self.assertLess(mae["subsets"]["noisy"]["mae_mm"], 3.0)
            self.assertLess(mae["subsets"]["left_negative_rev"]["mae_mm"], 2.0)

            # Closed-loop smoke decisions match expected 3-state semantics
            decisions = {r["episode_id"]: r["decision_type"] for r in mae["closed_loop_smoke"]}
            self.assertEqual(decisions["ep_cv_p0"], "execute")
            self.assertEqual(decisions["ep_cv_p7"], "probe")
            self.assertEqual(decisions["ep_cv_ood"], "abstain")

    def test_out_of_view_never_clips_to_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cv = OverheadCVFrontend(base_dir=tmp_dir)
            # Tight outside boundary (-0.853, +1.203) and far OOV must all be strictly rejected
            for idx, x_oov in enumerate((-1.05, -0.92, -0.89, -0.853, 1.203, 1.26, 1.35)):
                fn = f"oov_{idx}.png"
                save_bgr_image(tmp_dir / fn, render_overhead_frame(x_cam_m=x_oov, wall_m=None))
                obs = cv.localize(FrameMeta(f"oov_{idx}", "probe", 1.0, image_path=fn))
                self.assertFalse(obs.valid, f"x={x_oov} must be rejected, got {obs}")
                self.assertIsNone(obs.y_hat_m)
            # Just inside calibrated boundary (-0.845, +1.195) must be accepted cleanly
            for idx, x_in in enumerate((-0.845, 1.195)):
                fn = f"in_{idx}.png"
                save_bgr_image(tmp_dir / fn, render_overhead_frame(x_cam_m=x_in, wall_m=None))
                obs = cv.localize(FrameMeta(f"in_{idx}", "probe", 1.0, image_path=fn))
                self.assertTrue(obs.valid, f"x={x_in} should be valid, got {obs}")
                self.assertIsNotNone(obs.y_hat_m)
                self.assertLess(abs(float(obs.y_hat_m) - x_in), 0.002)

    def test_integration_examples_f84_f85_f86_and_dedup(self) -> None:
        rep = verify_integration_cv()
        self.assertEqual(rep["status"], "PASS", rep)
        self.assertEqual(rep["occluded_false_accepts"], 0)

    def test_missing_file_returns_valid_false(self) -> None:
        cv = OverheadCVFrontend()
        obs = cv.localize(FrameMeta("missing_01", "probe", 0.5, image_path="nonexistent_999.png"))
        self.assertFalse(obs.valid)
        self.assertIsNone(obs.y_hat_m)
        self.assertEqual(obs.reason, "missing_image_file")


if __name__ == "__main__":
    unittest.main()
