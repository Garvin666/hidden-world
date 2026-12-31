"""Automated unit & audit tests for Dev 3 CV localization pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cv_pipeline.check_no_leak import run_no_leak_audit
from cv_pipeline.cv_frontend import OverheadCVFrontend
from cv_pipeline.eval_mae import evaluate_cv_pipeline
from cv_pipeline.export_frames import export_baseline_dataset


class TestCVPipeline(unittest.TestCase):
    def test_export_no_leak_and_mae_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "baseline_frames"
            summary = export_baseline_dataset(out_dir=data_dir, seed=20261231)
            self.assertEqual(summary["total_frames"], 80)

            audit = run_no_leak_audit(data_dir=data_dir)
            self.assertEqual(audit["audit_status"], "PASS")
            self.assertEqual(audit["max_abs_pixel_diff"], 0)
            self.assertEqual(audit["max_y_hat_diff_m"], 0.0)

            mae = evaluate_cv_pipeline(data_dir=data_dir)
            self.assertEqual(mae["valid_detection_rate"], 1.0)
            self.assertEqual(mae["occlusion_rejection_rate"], 1.0)
            self.assertEqual(mae["wall_detection_accuracy_valid"], 1.0)
            self.assertGreaterEqual(mae["wall_detection_accuracy_all"], 0.95)
            # Clean MAE < 1.0 mm, noisy MAE < 3.0 mm
            self.assertLess(mae["subsets"]["clean"]["mae_mm"], 1.0)
            self.assertLess(mae["subsets"]["noisy"]["mae_mm"], 3.0)

            # Closed-loop smoke decisions match expected 3-state semantics
            decisions = {r["episode_id"]: r["decision_type"] for r in mae["closed_loop_smoke"]}
            self.assertEqual(decisions["ep_cv_p0"], "execute")
            self.assertEqual(decisions["ep_cv_p7"], "probe")
            self.assertEqual(decisions["ep_cv_ood"], "abstain")

    def test_missing_file_returns_valid_false(self) -> None:
        cv = OverheadCVFrontend()
        from contracts.interface_v1 import FrameMeta

        obs = cv.localize(FrameMeta("missing_01", "probe", 0.5, image_path="nonexistent_999.png"))
        self.assertFalse(obs.valid)
        self.assertIsNone(obs.y_hat_m)
        self.assertEqual(obs.reason, "missing_image_file")


if __name__ == "__main__":
    unittest.main()
