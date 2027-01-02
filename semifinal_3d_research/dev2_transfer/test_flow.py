"""Small, clearly synthetic end-to-end plumbing check. No model scores reported."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dev2_model.physics import AnalyticModel
from .audit import audit
from .diagnostics import analyze
from .cases import create
from .execute import execute
from .metrics import summarize
from .predict import predict


class Flow(unittest.TestCase):
    def test_synthetic_handoff(self):
        # The IDs are placeholders solely for checking coverage, joins and accounting.
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)/"fixture"
            from concurrent.futures import ThreadPoolExecutor
            with patch("dev2_transfer.cases.ProcessPoolExecutor", ThreadPoolExecutor):
                create(path, seed=702379, size=6, workers=1)
            fixed = {"wall": {"idx": 64}, "free": {"idx": 28}}
            with patch("dev2_transfer.predict.make_model", return_value=AnalyticModel()), \
                    patch("dev2_transfer.predict.fixed_actions", return_value=fixed):
                predict(path, ["analytic", "smooth", "direct", "residual", "fixed"],
                        weights="not-used", threads=1)
            execute(path, workers=1)
            execute(path, workers=1, sensitivity=True)
            summarize(path)
            self.assertIn("156 fields", audit(path))
            analyze(path)
            self.assertTrue((path/"diagnostics.json").exists())
            with (path/"trials.jsonl").open("a") as stream:
                stream.write(" ")
            with self.assertRaises(ValueError):
                audit(path)
