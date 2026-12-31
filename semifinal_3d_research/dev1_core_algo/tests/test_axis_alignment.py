"""Q6/01: team-wide 121-point action-axis alignment test.

The whole team (dev1/dev2/dev3) must share np.linspace(0.6, 5.5, 121):
  * dev1 ACTION_IMPULSES: length 121, min 0.6, max 5.5;
  * pointwise max abs diff vs dev2_model.simulation.AXIS < 1e-12;
  * examples/near_far.json records the action_grid string.

Run: python -B -X utf8 -m pytest tests/test_axis_alignment.py -v
"""
import json
import sys
import unittest
from pathlib import Path

R_DIR = Path(__file__).resolve().parents[1]
if str(R_DIR) not in sys.path:
    sys.path.insert(0, str(R_DIR))

import numpy as np  # noqa: E402

try:
    from paired import physics as PH  # noqa: E402
    HAVE_PHYSICS = True
except ImportError:
    HAVE_PHYSICS = False

_VENDOR_READY = ((R_DIR / 'vendor' / 'dev2' / 'dev2_model').exists()
                 and (R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research' / 'contracts').exists())
if _VENDOR_READY:
    sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research'))
    sys.path.insert(0, str(R_DIR / 'vendor' / 'dev2'))
    from dev2_model.simulation import AXIS as DEV2_AXIS  # noqa: E402
else:
    DEV2_AXIS = None


@unittest.skipUnless(HAVE_PHYSICS, 'paired.physics not present yet (copy B lane)')
@unittest.skipUnless(DEV2_AXIS is not None, 'dev2 vendor snapshot not present in public repo')
class TestAxisAlignment(unittest.TestCase):
    def test_grid_shape(self):
        g = PH.ACTION_IMPULSES
        self.assertEqual(len(g), 121)
        self.assertAlmostEqual(float(np.min(g)), 0.6, places=12)
        self.assertAlmostEqual(float(np.max(g)), 5.5, places=12)
        step = np.diff(np.asarray(g, dtype=float))
        self.assertLess(float(np.max(np.abs(step - step.mean()))), 1e-9)  # uniform linspace

    def test_pointwise_matches_dev2_axis(self):
        g = np.asarray(PH.ACTION_IMPULSES, dtype=float)
        d2 = np.asarray(DEV2_AXIS, dtype=float)
        self.assertEqual(g.shape, d2.shape)
        self.assertLess(float(np.max(np.abs(g - d2))), 1e-12)

    def test_near_far_records_action_grid(self):
        ex = R_DIR / 'examples' / 'near_far.json'
        if not ex.exists():
            self.skipTest('examples/near_far.json not generated yet (copy B lane)')
        d = json.loads(ex.read_text(encoding='utf-8'))
        self.assertIn('action_grid', d)
        self.assertIn('121', str(d['action_grid']))
        self.assertIn('0.6', str(d['action_grid']))
        self.assertIn('5.5', str(d['action_grid']))


@unittest.skipUnless(DEV2_AXIS is not None, 'dev2 vendor snapshot not present in public repo')
class TestDev2AxisReference(unittest.TestCase):
    def test_dev2_axis_is_121_linspace(self):
        d2 = np.asarray(DEV2_AXIS, dtype=float)
        self.assertEqual(len(d2), 121)
        self.assertAlmostEqual(float(d2[0]), 0.6, places=12)
        self.assertAlmostEqual(float(d2[-1]), 5.5, places=12)


if __name__ == '__main__':
    unittest.main()
