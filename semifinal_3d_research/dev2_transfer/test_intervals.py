from dataclasses import replace
import unittest

import numpy as np
from contracts.interface_v1 import HistoryStep, TaskSpec
from .adapter import OutsideSupport
from .intervals import margin, outside, use_case
from .rollout_model import J_PROBE, encode, observed
from .t5_metrics import measure


class Intervals(unittest.TestCase):
    def test_required_order_and_sigma(self):
        t = TaskSpec("x", 1.05, .24, .46, .085, 1.4, .9)
        h = [HistoryStep(i, "regular", 3.3, .55, y, .045) for i, y in enumerate([.1, .2])]
        h.extend([HistoryStep(2, "probe", J_PROBE[1], None, -.48, .045),
                  HistoryStep(3, "probe", J_PROBE[4], None, .53, .045)])
        self.assertEqual(use_case(t, h), "wall")
        with self.assertRaises(OutsideSupport):
            use_case(t, h[:-1])
        with self.assertRaises(OutsideSupport):
            use_case(t, [replace(h[0], sigma_obs_m=.02)]+h[1:])
        rev = h[:2]+[replace(h[3], step_idx=2), replace(h[2], step_idx=3)]
        np.testing.assert_allclose(encode(*observed(h)), encode(*observed(rev)))
        with self.assertRaises(OutsideSupport):
            use_case(t, rev)
        with self.assertRaises(ValueError):
            observed([*h[:3], replace(h[2], step_idx=3)])

    def test_finite_rank(self):
        self.assertEqual(margin(range(384)), dict(count=384, rank=347, extra_m=346.))
        self.assertEqual(margin(range(383)), dict(count=383, rank=346, extra_m=345.))
        for v in ([], [float("nan")]*30, [1.]*7, [-.1]*20):
            with self.assertRaises(ValueError):
                margin(v)

    def test_joint_and_inclusive(self):
        data = np.array([[0., 1.25], [0., .5], [0., 1.5]])
        interval = np.array([[0., 0.], [1., 1.]])
        got = measure(data, interval, .25)
        self.assertEqual(got["raw"], 1/3)
        self.assertEqual(got["adjusted"], 2/3)
        self.assertEqual(got["first_raw"], 0)
        self.assertEqual(got["first_adjusted"], 1)
        self.assertEqual(measure(data, interval, .249999)["first_adjusted"], 0)
        self.assertEqual(got["width_adjusted"], 1.5)
        self.assertEqual(float(outside(.8, .2, .7)), .8-.7)


if __name__ == "__main__":
    unittest.main()
