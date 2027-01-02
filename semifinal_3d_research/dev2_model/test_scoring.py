import json
from pathlib import Path
import tempfile
import unittest

from dev2_model.scoring import SAMPLE, EpisodeRecord, audit, check_sample, summarize


def episode(eid="a", policy="learn", *, world="w", group="g", case="c", probes=0, run=True):
    steps = [dict(remaining=2-i, decision_type="probe", impulse_ns=0,
                  locked=False, overlap=False) for i in range(probes)]
    steps.append(dict(remaining=2-probes, decision_type="execute" if run else "abstain",
                      max_feas_prob=0.8, final_impulse_ns=3.05 if run else None,
                      locked=not run, overlap=False))
    return (dict(episode_id=eid, policy_id=policy, model_id="model-1", steps=steps, budget=2),
            dict(episode_id=eid, world_id=world, group=group, case_id=case, goal_m=0.46,
                 tol_m=0.085, wall_m=0.9, final_impulse_ns=3.05 if run else None,
                 x_end_m=0.45 if run else None, contact=run))


class ScoringTests(unittest.TestCase):
    def test_example(self):
        scores = check_sample()["metrics"]
        self.assertAlmostEqual(scores["u_net_mean"], -0.2875)
        self.assertEqual(scores["wrong_given_execution"], 2 / 3)
        self.assertEqual(scores["hc_err_rate"], 0.25)
        self.assertEqual(scores["zero_probe_hit_rate"], 0.25)
        self.assertEqual(scores["zero_probe_abstain_rate"], 0.25)

    def test_tampered_flag(self):
        data = json.loads(SAMPLE.read_text(encoding="utf-8"))
        data["rows"][1]["record"]["hc_err"] = False
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.json"
            file.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "p98"):
                check_sample(file)

    def test_contact(self):
        log, truth = episode()
        truth.pop("contact")
        with self.assertRaisesRegex(ValueError, "contact evidence"):
            audit([log], [truth], "learn")
        truth["contact"] = False
        row = audit([log], [truth], "learn")["rows"]["a"]
        self.assertTrue(row["hc_err"])
        truth["wall_m"] = None
        self.assertTrue(audit([log], [truth], "learn")["rows"]["a"]["hit"])
        truth["x_end_m"] = 0.2
        self.assertFalse(audit([log], [truth], "learn")["rows"]["a"]["hit"])

    def test_lock_after_legal_probe(self):
        log, truth = episode(probes=1, run=False)
        result = audit([log], [truth], "learn")
        self.assertEqual(result["predecision"]["learn"]["locked"]["rate"], 0)
        self.assertIsNone(result["metrics"]["learn"]["wrong_given_execution"])
        self.assertIsNone(result["candidate_minus_reference"])
        self.assertEqual(result["rows"]["a"]["u_net"], -0.05)
        self.assertEqual(result["protocol_violations"], 0)

    def test_lock_and_budget_violations(self):
        log, truth = episode(probes=2, run=False)
        log["budget"] = 1
        for step in log["steps"]:
            step["remaining"] -= 1
        log["steps"][1].update(locked=True, overlap=True)
        result = audit([log], [truth], "learn")
        self.assertEqual(len(result["rows"]["a"]["violations"]), 2)
        self.assertEqual(result["predecision"]["learn"]["locked"]["probes"], 1)
        self.assertEqual(result["predecision"]["learn"]["overlap"]["rate"], 1)
        self.assertEqual(result["rows"]["a"]["u_net"], -0.1)

    def test_malformed_and_missing(self):
        log, truth = episode()
        with self.assertRaisesRegex(ValueError, "unmatched"):
            audit([log], [], "learn")
        with self.assertRaisesRegex(ValueError, "duplicate episode"):
            audit([log, log], [truth], "learn")
        with self.assertRaisesRegex(ValueError, "incomplete pair"):
            audit([log], [truth], "learn", "base")
        with self.assertRaisesRegex(ValueError, "duplicate policy"):
            audit([log, dict(log, episode_id="b")], [truth, dict(truth, episode_id="b")], "learn")
        log["steps"][-1]["max_feas_prob"] = float("nan")
        with self.assertRaisesRegex(ValueError, "max_feas_prob"):
            audit([log], [truth], "learn")

    def test_stratified_cluster_pairing(self):
        # Group A contains one world with two cases (+1 and -1), B one with one (+1).
        # No within-group world variation, hence CI is degenerate at 0.5.
        pairs = []
        for i, (group, run) in enumerate([("A", True), ("A", False), ("B", True)]):
            for key, execute in (("learn", run), ("base", not run)):
                pairs.append(episode(f"{key}{i}", key, world=group, group=group,
                                     case=str(i), run=execute))
        logs, truths = map(list, zip(*pairs))
        result = audit(logs, truths[::-1], "learn", "base", draws=100)
        pair = result["candidate_minus_reference"]
        self.assertEqual(pair["ci95"], [0.5, 0.5])
        self.assertEqual(pair["delta_u"], 0.5)
        truths[0]["goal_m"] = 0.2
        with self.assertRaisesRegex(ValueError, "paired tasks differ"):
            audit(logs, truths, "learn", "base")

    def test_zero_lower_bound(self):
        record = EpisodeRecord("x", "g", "p", False, False, False, 0, False, False)
        result = summarize([record], dp=0, fixed=0)
        self.assertEqual(result["excess_probes"], 0)
        self.assertIsNone(result["competitive_ratio_rho"])
        self.assertIsNone(result["probe_saving_rate"])

    def test_off_menu_actions_are_audited(self):
        log, truth = episode(probes=1)
        log["steps"][0]["impulse_ns"] = .123
        log["steps"][1]["final_impulse_ns"] = truth["final_impulse_ns"] = 3.2
        result = audit([log], [truth], "learn")
        self.assertEqual(len(result["rows"]["a"]["violations"]), 2)


if __name__ == "__main__":
    unittest.main()
