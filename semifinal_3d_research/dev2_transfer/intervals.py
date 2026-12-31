"""T5 empirical margins for a narrow two-probe MuJoCo experiment."""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .adapter import PublicWorldModel, OutsideSupport
from .rollout_model import AXIS, observed

MODES = ("neural", "likelihood")
ANCHORS = dict(wall=3.2, free=1.7)
VERSION = "t5-mujoco-2khz-fixed-history"


def margin(values):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Invalid calibration scores")
    rank = math.ceil(.9*(len(v)+1))
    if rank > len(v):
        raise ValueError("Too few reference worlds")
    return dict(count=len(v), rank=rank, extra_m=float(np.partition(v, rank-1)[rank-1]))


def outside(x, low, high):
    if np.any(np.asarray(low) > np.asarray(high)):
        raise ValueError("Reversed bounds")
    return np.maximum(0., np.maximum(np.asarray(low)-x, np.asarray(x)-high))


def frame_bounds(rollout):
    x = np.asarray(rollout.x_mean_m)[3::3]
    d = np.asarray(rollout.x_std_m)[3::3]*1.645
    if x.shape != (28,) or d.shape != (28,):
        raise ValueError("Expected 28 positive 20 Hz timestamps")
    return x-d, x+d


def use_case(task, history):
    """The empirical extension must not be applied to arbitrary CV histories."""
    regular, probes = observed(history)
    kind = "free" if task.wall_m is None else "wall"
    if (len(regular) != 2 or tuple(probes) != (1, 4) or len(history) != 4 or
            any(abs(h.sigma_obs_m-.045) > 1e-9 for h in history)
            or task.tol_m != (.06 if kind == "free" else .085)):
        raise OutsideSupport("outside_two_probe_calibration")
    return kind


class IntervalModel:
    """Optional companion to PublicWorldModel; never changes probability or impulse."""
    def __init__(self, model_path, table_path, *, method):
        d = json.loads(Path(table_path).read_text(encoding="utf-8"))
        if d["version"] != VERSION or d["model"] != sha256(Path(model_path).read_bytes()).hexdigest():
            raise ValueError("A matching T4 model and T5 calibration table are required")
        self.model = PublicWorldModel(model_path, method=method)
        self.offsets = d["margins"][method]

    def forecast(self, history, task, *, use):
        h = tuple(history)
        kind = use_case(task, h)
        if use == "selected":
            scores = self.model.feasible_action_probs(h, task, AXIS)
            j = AXIS[int(np.argmax(scores))]
        elif use == "anchor":
            j = ANCHORS[kind]
        else:
            raise OutsideSupport("unsupported_impulse_selection")
        dist, path = self.model.predict_task_outcome(h, task, j)
        extra = self.offsets[kind][use]["extra_m"]
        result = dict(model_id=self.model.model_id, calibration=VERSION, use=use, j=j,
                      raw_m=[dist.p05_m, dist.p95_m],
                      interval_m=[dist.p05_m-extra, dist.p95_m+extra])
        if use == "anchor":
            low, high = frame_bounds(path)
            delta = self.offsets[kind]["path"]["extra_m"]
            result.update(times_s=path.times_s[3::3], low_m=(low-delta).tolist(),
                          high_m=(high+delta).tolist())
        return result
