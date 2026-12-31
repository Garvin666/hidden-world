"""Execute the frozen T5 actions, recording the complete common-clock anchor paths."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from . import intervals, t5_predict, t4_trials
from .cases import KINDS, digest, load_design, new_worlds, read_rows, save, save_rows
from .engine import calibration
from .intervals import MODES
from .t4_predict import load


def forecasts(root):
    folder, source = root/"T5", root/"T5-worlds"
    d = load_design(source)
    items = load(folder/"margins.json")
    if load(folder/"forecast-seal.json") != dict(source=digest(source/"inputs.json"),
            margins=digest(folder/"margins.json"), forecasts=digest(folder/"forecasts.jsonl")):
        raise ValueError("Modified T5 forecasts")
    base = Path(__file__).parent
    for name, path in (("model", root/"T4/model.npz"), ("fitting", Path(t5_predict.__file__)),
                       ("plan", base/"T5.md"), ("methods", Path(intervals.__file__)),
                       ("scores", folder/"fit-scores.jsonl"), ("calibration", root/"T4/trials-seal.json")):
        if digest(path) != items[name]:
            raise ValueError(f"Change in T5 setup: {name}")
    for name in ("engine.py", "cases.py", "execute.py", "t4_trials.py"):
        if d["files"]["dev2_transfer/"+name] != digest(base/name):
            raise ValueError("T5 physical source mismatch")
    samples = new_worlds(621907, 384)
    if [w.key for w in samples] != d["worlds"]:
        raise ValueError("T5 worlds changed")
    lookup = defaultdict(dict)
    for r in read_rows(folder/"forecasts.jsonl"):
        key, m = (r["i"], r["kind"]), r["mode"]
        bounds = np.asarray(r["path"])
        if (m in lookup[key] or r["idx"] not in range(121) or type(r["supported"]) is not bool or
                not 0 <= r["p"] <= 1 or bounds.shape != (2, 28) or not np.isfinite(bounds).all() or
                np.any(bounds[0] > bounds[1]) or any(
                len(r[k]) != 2 or not np.isfinite(r[k]).all() or r[k][0] > r[k][1]
                for k in ("anchor", "selected"))):
            raise ValueError("Invalid T5 decision")
        lookup[key][m] = r
    if (set(lookup) != {(i, k) for i in range(384) for k in KINDS} or
            any(set(v) != set(MODES) or len({t["supported"] for t in v.values()}) != 1
                for v in lookup.values())):
        raise ValueError("Incomplete T5 coverage")
    return samples, lookup, items["margins"]


def execute(root, workers):
    folder = root/"T5"
    samples, rows, _ = forecasts(root)
    jobs = [(i, samples[i], "mujoco", k, sorted(set(r["idx"] for r in v.values())))
            for (i, k), v in rows.items() if all(t["supported"] for t in v.values())]
    calibration()
    def physical():
        with ThreadPoolExecutor(workers) as pool:
            for i, trial in enumerate(pool.map(t4_trials.trial, jobs), 1):
                if i % 64 == 0:
                    print("T5 physical", i, "/", len(jobs), flush=True)
                yield trial
    save_rows(folder/"trials.jsonl", physical())
    save(folder/"trials-seal.json", dict(code=digest(Path(__file__)),
        predictions=digest(folder/"forecast-seal.json"), trials=digest(folder/"trials.jsonl")))
    print("T5 complete", len(jobs), "supported tasks")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    execute(a.root, a.workers)
