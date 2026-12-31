from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np
from contracts.interface_v1 import HistoryStep
from dev2_model.context import build_tables
from dev2_model.experiment import summarize
from dev2_model.model import Features, LearnedModel, encode
from dev2_model.simulation import PROBES, split_worlds


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.splits = split_worlds(train=12)
        self.world = self.splits["train"][0]
        self.h = self.world.readings(PROBES[:1])

    def test_split(self):
        ids = [w.key for worlds in self.splits.values() for w in worlds]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(self.splits, split_worlds(train=12))
        self.assertFalse(any(w.group == "P0_stable" for w in self.splits["train"]))

    def test_masks_and_identifiers(self):
        f = Features(True)
        t, _ = self.world.task(True)
        self.assertNotEqual(encode(self.h), encode(self.h[:2]))
        self.assertEqual(f.task(self.h, t, [3.2])[0],
                         f.task(self.h, replace(t, task_id="secret"), [3.2])[0])
        p = PROBES[1]
        self.assertEqual(f.probe(self.h, p), f.probe(self.h, replace(p, probe_id="secret")))
        with self.assertRaises(ValueError):
            encode([HistoryStep(0, "probe", 0, None, np.nan, .01)])
        with self.assertRaises(ValueError):
            f.task(self.h, t, [np.inf])

    def test_labels_and_offsets(self):
        plain = build_tables(self.splits["train"], False)
        residual = build_tables(self.splits["train"], True)
        for key in ("probe", "position"):
            x, y = residual[key]
            width = plain[key][0].shape[1]
            np.testing.assert_allclose(x[:, :width], plain[key][0])
            np.testing.assert_allclose(x[:, width]+y, plain[key][1], atol=1e-10)
        for key in ("wall", "free"):
            np.testing.assert_array_equal(plain[key][1], residual[key][1])

    def test_distribution_and_joint_events(self):
        model = LearnedModel.__new__(LearnedModel)
        model.features, model.errors = Features(True), {}
        model.heads = {k: Mock() for k in ("wall", "free", "position")}
        model.heads["wall"].predict_proba.return_value = np.array([[.2, .3, .5]])
        model.heads["free"].predict_proba.return_value = np.array([[.6, .4]])
        model.heads["position"].predict.return_value = dict(
            mean=[.1], variance=[.04], quantiles=[[-.1, .3]])
        for wall in (True, False):
            task, _ = self.world.task(wall)
            p, _ = model.predict_task_outcome(self.h, task, 3.2)
            base = model.features.task(self.h, task, [3.2])[1][0]
            self.assertAlmostEqual(p.mean_m, base+.1)
            self.assertAlmostEqual(p.std_m, .2)
            self.assertAlmostEqual(p.p05_m, base-.1)
            self.assertAlmostEqual(p.p95_m, base+.3)
            self.assertAlmostEqual(p.hit_wall_prob, .8 if wall else 0)
            self.assertEqual(model.feasible_action_probs(self.h, task, [3.2]*2),
                             ([.5] if wall else [.4])*2)

    def test_duplicate_probe_weight(self):
        pred = dict(mean_m=0, p05_m=-1, p95_m=1, hit_wall_prob=0)
        row = dict(world_index=0, probe=pred, position=pred, x=0, contact=False,
                   probabilities=[0], labels=[0], p=0, hit=False, hc_error=False,
                   u_net=-1, ms=1, y=1)
        result = summarize([row, row, dict(row, world_index=1, y=0)])
        self.assertEqual(result["probe"]["mae"], .5)
        self.assertEqual(result["position"]["n"], 3)
