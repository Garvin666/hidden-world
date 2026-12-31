"""Q5/03 dev2 integration tests (adapted to copy-B's bridge.dev2_integration API).

Covers: vendor manifest hashes, contract checks, window adapter, weights status,
and a grid-aligned cross-scoring roundtrip through the UNMODIFIED dev2 scoring.audit
(in-process), plus the domain-partition rule used by cross_scoring_paired.

Run: python -B -X utf8 -m pytest tests/test_dev2_integration.py -v
"""
import json
import sys
import unittest
from pathlib import Path

R_DIR = Path(__file__).resolve().parents[1]
if str(R_DIR) not in sys.path:
    sys.path.insert(0, str(R_DIR))

import pytest

_VENDOR_READY = ((R_DIR / 'vendor' / 'dev2' / 'dev2_model').exists()
                 and (R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research' / 'contracts').exists())
pytestmark = pytest.mark.skipif(not _VENDOR_READY,
                                reason='dev2/dev3 vendor snapshots not vendored in the public repo')

if _VENDOR_READY:
    from bridge import dev2_integration as D2I  # noqa: E402  (sets vendor sys.path)
    from dev2_model import scoring as dev2_scoring  # noqa: E402


class TestVendorManifest(unittest.TestCase):
    def test_dev2_manifest_hashes(self):
        man = json.loads((D2I.VENDOR / 'vendor_manifest.json').read_text(encoding='utf-8'))
        checked = 0
        for rel, want in man['files'].items():
            p = (D2I.VENDOR / 'dev2_model' / rel).resolve()
            self.assertTrue(p.exists(), rel)
            self.assertEqual(D2I.sha256_file(p), want, rel)
            checked += 1
        self.assertGreaterEqual(checked, 16)

    def test_dev3_manifest_hashes(self):
        man = json.loads((R_DIR / 'vendor' / 'dev3' / 'vendor_manifest.json')
                         .read_text(encoding='utf-8'))
        root = R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research'
        for rel, want in man['files'].items():
            p = root / rel
            self.assertTrue(p.exists(), rel)
            self.assertEqual(D2I.sha256_file(p), want, rel)

    def test_no_nested_vendor_dir(self):
        self.assertFalse((D2I.VENDOR / 'vendor').exists(),
                         'P1-E regression: vendor/vendor nesting is forbidden')


class TestContractChecks(unittest.TestCase):
    def test_contract_checks_pass(self):
        cc = D2I.contract_checks()
        self.assertTrue(cc['three_method_contract'])
        self.assertTrue(cc['reversed_candidate_aligned'])
        self.assertTrue(cc['prob_vector_valid'])
        self.assertTrue(cc['predict_observation_ok'])
        self.assertTrue(cc['predict_task_outcome_ok'])
        adapter = cc['window_2reg_2probe_adapter']
        self.assertTrue(adapter['ok'])
        self.assertTrue(adapter['overflow_rejected'])
        self.assertIn(cc['tabicl_status'], ('ready', 'awaiting_dev2_ckpt_dropoff'))


class TestCrossScoringRoundtrip(unittest.TestCase):
    """Synthetic grid-aligned episodes through the UNMODIFIED dev2 scoring.audit."""

    def _audit(self, logs, truths, cand, ref=None):
        from dev2_model import scoring as dev2_scoring
        return dev2_scoring.audit(logs, truths, cand, ref)

    def test_audit_roundtrip_zero_violations(self):
        j = 3.05                      # on both grids
        goal, tol, x_hit, x_miss = 3.05, 0.05, 3.05, 3.20
        episodes = (('ep0', 'w0', 'engine', 'execute', x_hit),
                    ('ep0', 'w0', 'baseline', 'execute', x_miss),
                    ('ep1', 'w1', 'engine', 'abstain', None),
                    ('ep1', 'w1', 'baseline', 'abstain', None))
        logs, truths = [], []
        for eid, world, pol, action, x_end in episodes:
            executed = action == 'execute'
            step = {'remaining': 1, 'locked': False, 'overlap': False,
                    'decision_type': action, 'max_feas_prob': 0.9 if executed else 0.2}
            if executed:
                step['final_impulse_ns'] = j
            logs.append({'episode_id': f'{eid}-{pol}', 'policy_id': pol,
                         'model_id': 'dev1-frozen-engine', 'budget': 1, 'steps': [step]})
            truths.append({'episode_id': f'{eid}-{pol}', 'world_id': world,
                           'case_id': f'{world}:B', 'group': 'g0', 'goal_m': goal,
                           'tol_m': tol, 'wall_m': None,
                           'final_impulse_ns': j if executed else None,
                           'x_end_m': x_end if executed else None})
        result = self._audit(logs, truths, 'engine', 'baseline')
        self.assertEqual(result['protocol_violations'], 0)
        m = result['metrics']
        self.assertEqual(m['engine']['n_episodes'], 2)
        self.assertEqual(m['engine']['hit_rate'], 0.5)
        self.assertEqual(m['baseline']['wrong_exec_rate'], 0.5)
        self.assertAlmostEqual(m['engine']['u_net_mean'], 0.5, places=9)  # hit(+1)+abstain(0)
        pr = result['candidate_minus_reference']
        self.assertAlmostEqual(pr['delta_u'], 1.0, places=9)

    def test_out_of_domain_hard_rejected(self):
        """dev2 contract domain is [0.6,5.5]; impulse 0.2 must raise (cross_scoring_paired
        partitions on this rule instead of silently dropping)."""
        logs = [{'episode_id': 'e', 'policy_id': 'p', 'model_id': 'm', 'budget': 1,
                 'steps': [{'remaining': 1, 'locked': False, 'overlap': False,
                            'decision_type': 'execute', 'max_feas_prob': 0.9,
                            'final_impulse_ns': 0.2}]}]
        truths = [{'episode_id': 'e', 'world_id': 'w', 'case_id': 'c', 'group': 'g',
                   'goal_m': 0.2, 'tol_m': 0.05, 'wall_m': None,
                   'final_impulse_ns': 0.2, 'x_end_m': 0.2}]
        with self.assertRaises(ValueError):
            self._audit(logs, truths, 'p')

    def test_off_grid_reported_not_hidden(self):
        logs = [{'episode_id': 'e', 'policy_id': 'p', 'model_id': 'm', 'budget': 1,
                 'steps': [{'remaining': 1, 'locked': False, 'overlap': False,
                            'decision_type': 'execute', 'max_feas_prob': 0.9,
                            'final_impulse_ns': 2.65}]}]
        truths = [{'episode_id': 'e', 'world_id': 'w', 'case_id': 'c', 'group': 'g',
                   'goal_m': 2.65, 'tol_m': 0.05, 'wall_m': None,
                   'final_impulse_ns': 2.65, 'x_end_m': 2.65}]
        result = self._audit(logs, truths, 'p')
        self.assertEqual(result['protocol_violations'], 1)
        self.assertTrue(result['rows']['e']['violations'])


if __name__ == '__main__':
    unittest.main()
