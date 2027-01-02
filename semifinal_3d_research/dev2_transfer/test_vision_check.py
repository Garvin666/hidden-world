"""Interface checks. Only the synthetic PNG tests need OpenCV."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from contracts.interface_v1 import CVObservation, FrameMeta
from dev2_model.model import encode
from dev2_model.simulation import PROBES, r1, r3, split_worlds
from .vision_check import FIELDS, History, Receipt, image_read, noise_at_reverse, stats


class ReceiptChecks(unittest.TestCase):
    def test_invalid_and_repeated_actions(self):
        history = History()
        command = Receipt("x", 0, "probe", -1.56, None)
        invalid = CVObservation("a", None, .025, False, reason="puck_occluded")
        frame = FrameMeta("a", "probe", 2.5)
        history.consume(command, frame, invalid)
        history.consume(command, frame, invalid)
        history.consume(command, replace(frame, frame_id="b"), replace(invalid, frame_id="b"))
        self.assertEqual(history.paid, 1)
        self.assertEqual(history.valid, [])
        valid = CVObservation("c", 0., .004, True)
        stationary = Receipt("z", 1, "probe", 0., None)
        history.consume(stationary, replace(frame, frame_id="c"), valid)
        self.assertEqual(history.paid, 2)
        self.assertEqual(encode(history.valid)[10:15], [1., 0., 0., 0., .004])
        with self.assertRaises(ValueError):
            history.consume(replace(command, event="q"), frame, invalid)
        with self.assertRaises(ValueError):
            history.consume(command, frame, replace(invalid, y_hat_m=0.))
        with self.assertRaises(ValueError):
            history.consume(command, frame, valid)

    def test_remove_only_sensor_noise(self):
        worlds = split_worlds(seed=1616, train=36, test=6)["train"]
        for w in worlds:
            rng = np.random.default_rng([w.seed, 2])
            for j, wall in ((3.3, .55), (3.3, .55), (PROBES[1].impulse_ns, None)):
                x = r3.simulate_slide_signed_240hz(w.params, r3.M0, w.params["mu"], j,
                                                 wall, 2.5, rng)[0]
                observed = r1.observe(x, w.params, rng)
            self.assertAlmostEqual(observed-noise_at_reverse(w),
                                   x*w.params["scale"]+w.params["bias"], places=12)


@unittest.skipUnless(find_spec("cv2"), "OpenCV is optional for the synthetic frame check")
class VisionChecks(unittest.TestCase):
    def test_lossless_png_visibility_and_rejection(self):
        from cv_pipeline import OverheadCVFrontend, TrackCalibration
        root = Path(__file__).resolve().parents[3]/"dev2-cross"
        with TemporaryDirectory(prefix="vision_test_", dir=root if root.is_dir() else None) as tmp:
            png = Path(tmp)/"frame.png"
            for field, (lo, hi) in FIELDS.items():
                cal = TrackCalibration(x_min_m=lo, x_max_m=hi)
                cv = OverheadCVFrontend(cal, base_dir=tmp)
                _, negative = image_read(cv, png, -.70, "probe", None, "f1")
                self.assertEqual(negative.valid, field == "wide")
                _, regular = image_read(cv, png, .11, "regular", .55, "f2")
                self.assertTrue(regular.valid and regular.wall_detected)
                self.assertAlmostEqual(.11, regular.y_hat_m, places=3)
                _, hidden = image_read(cv, png, .11, "probe", None, "f3", occluded=True)
                self.assertFalse(hidden.valid)
                self.assertIsNone(hidden.y_hat_m)
                summary = stats([(.11, regular), (.11, hidden)], cal)
                self.assertEqual(summary["valid_rate"], .5)
                self.assertAlmostEqual(summary["mae_mm"], 1000*abs(regular.y_hat_m-.11))
                self.assertIsNone(stats([(.11, hidden)], cal)["mae_mm"])


if __name__ == "__main__":
    unittest.main()
