"""Compare targeting to random allocation at the same mean probe cost."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .cases import ENGINES, read_rows, save
from .metrics import bootstrap_indices

COSTS = {"reverse": 1, "zero": 1, "fixed2": 2, "random2": 2, "entropy2": 2}


def paired_mixture(active, count, none, fixed, cap, samples):
    if count.mean() > cap:
        return None
    avg = count.mean()
    probability = avg/cap
    baseline = none.mean()+probability*(fixed-none).mean()
    # Each bootstrap draw matches its own mean. Invalid draws preclude a valid interval.
    chance = count[samples].mean(axis=1)/cap
    effect = (active-none)[samples].mean(axis=1)-chance*(fixed-none)[samples].mean(axis=1)
    return dict(mean_probes=float(avg), use_probability=float(probability),
                active_hit=float(active.mean()), expected_hit=float(baseline),
                delta=float(active.mean()-baseline), ci95=(np.quantile(effect, [.025, .975]).tolist()
                                                        if np.max(chance) <= 1 else None))


def compare(folder):
    rows = {(r["engine"], r["mode"], r["i"], r["kind"]): r
            for r in read_rows(folder/"scored.jsonl")}
    size = json.loads((folder/"summary.json").read_text())["size"]
    tags = np.array([rows["mujoco", "voi2", i, "wall"]["group"] for i in range(size)])
    samples = bootstrap_indices(tags)
    results = []
    for engine in ENGINES:
        def vector(method, field="hit"):
            return np.asarray([[rows[engine, method, i, k][field] for k in ("wall", "free")]
                               for i in range(size)]).mean(axis=1)
        for policy, cost in COSTS.items():
            if not np.all(vector(policy, "n") == cost):
                raise ValueError("Expected a constant-cost rule")
            result = paired_mixture(vector("voi2"), vector("voi2", "n"), vector("regular"),
                                    vector(policy), cost, samples)
            results.append(dict(engine=engine, baseline=policy, cost=cost, estimate=result))
    save(folder/"matched.json", results)
    print("Expected-budget comparisons", len(results))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    compare(ap.parse_args().folder)
