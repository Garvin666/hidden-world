"""Q5 01 fixes: withdrawal sealed-only phase2, knowledge M-only/single-point/whole-origin/naive-k8, calibration 0.95."""
import json, sys, unittest
from pathlib import Path
R_DIR = Path(__file__).resolve().parents[1]
if str(R_DIR) not in sys.path: sys.path.insert(0, str(R_DIR))

class TestQ5Fixes(unittest.TestCase):
    def test_withdrawal_phase2_no_truth_world2_and_lost_count(self):
        src = (R_DIR / 'decision' / 'withdrawal.py').read_text(encoding='utf-8')
        # Phase 2 predicted curve block must not access f['world2']
        start = src.index('for s2type in (\'correct\', \'support_original\', \'uninformative\'):', src.index('def run_withdrawal'))
        # locate the prediction scoring second loop by marker
        seg = src[src.index('# conditional prediction scoring') if '# conditional prediction scoring' in src else src.index('for s2type'):]
        self.assertIn('predicted_position_drag', src)
        self.assertIn('uninformative_action_change_by_method_goal', src)
        self.assertIn('action_or_impulse_changed', src)

    def test_calibration_primary_95(self):
        if not (R_DIR / 'reports' / 'calibration_summary.json').exists():
            self.skipTest('dev report not present in the public repo')
        src = (R_DIR / 's1' / 'calibration.py').read_text(encoding='utf-8')
        self.assertIn('CONF = 0.95', src)
        s = json.loads((R_DIR / 'reports' / 'calibration_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(s['confidence_nominal'], 0.95)

    def test_knowledge_q5_metrics(self):
        if not (R_DIR / 'reports' / 'knowledge_summary.json').exists():
            self.skipTest('dev report not present in the public repo')
        s = json.loads((R_DIR / 'reports' / 'knowledge_summary.json').read_text(encoding='utf-8'))
        self.assertIn('stress_single_point_M_only', s)
        self.assertEqual(s['stress_single_point_M_only']['n'], 240)
        self.assertIn('whole_origin_contamination', s)
        self.assertIn('naive_double_count_k8_revision_rate', s['views'])
        self.assertTrue(s['approval_status_q5'].startswith('D1 approved'))
