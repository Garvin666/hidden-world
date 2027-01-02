"""Construct labeled examples only from designated development worlds."""
import numpy as np
from .model import Features, LearnedModel
from .simulation import AXIS, PROBES


def build_tables(worlds, residual):
    f = Features(residual)
    tables = {k: ([], []) for k in ("probe", "position", "wall", "free")}

    def add(key, row, label):
        x, y = tables[key]
        x.append(row)
        y.append(label)

    for w in worlds:
        rng = np.random.default_rng([w.seed, 3])
        probes = [PROBES[i] for i in rng.choice(len(PROBES), 3, replace=False)]
        steps = w.readings(probes)
        n = int(rng.integers(3))
        history = steps[:2+n]
        if rng.random() < .2:
            history = history[1:]  # single valid regular reading
        row, offset = f.probe(history, probes[n])
        add("probe", row, steps[2+n].y_obs_m-offset)
        for wall in (True, False):
            # Mix the full axis with a fixed focus range to cover rare hits.
            task, goal = w.task(wall, rng.uniform(-.08, .08))
            low, high = (2.6, 4.2) if wall else (1.2, 2.1)
            j = float(rng.choice(AXIS if rng.random() < .5 else [v for v in AXIS if low <= v <= high]))
            rows, offsets = f.task(history, task, [j])
            x, contact, hit = w.execute(task, goal, j)
            add("position", rows[0], x-offsets[0])
            add("wall" if wall else "free", rows[0], int(contact) + int(hit))
    return {k: (np.asarray(x), np.asarray(y)) for k, (x, y) in tables.items()}


def make_model(splits, mode="residual", **options):
    if mode == "analytic":
        from .physics import AnalyticModel
        return AnalyticModel()
    tables = build_tables(splits["train"], mode == "residual")
    calibration = build_tables(splits["calibration"], False) if mode == "mlp" else None
    return LearnedModel(mode, tables, calibration=calibration, **options)
