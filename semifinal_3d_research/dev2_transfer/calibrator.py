"""Sidecar for the frozen V1 residual action. Only depends on paid public inputs.

The horizon predictions describe executing the action that V1 would pick after
the predetermined probe sequence. The classifier's 121 scores remain untouched.
"""
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import numpy as np
from contracts.interface_v1 import PredictionDist, validate_prediction
from dev2_model.simulation import AXIS, PROBES

ORDER = (PROBES[1], PROBES[4])
COST = .05
VERSION = "residual-risk-t3-v1"


@dataclass(frozen=True)
class ActionEstimate:
    probs: tuple[float, ...]
    fixed_position: PredictionDist

    def __post_init__(self):
        if len(self.probs) != len(AXIS) or not all(0 <= p <= 1 for p in self.probs):
            raise ValueError("Expected one probability per official action")
        validate_prediction(self.fixed_position)

    @property
    def index(self):
        return int(np.argmax(self.probs))

    @property
    def p(self):
        return max(self.probs)


def features(task, history, estimates):
    """Prefix-only design. Do not provide the future public stream to this function."""
    n = len(history)-2
    if n not in range(3) or len(estimates) != n+1:
        raise ValueError("Only the current and earlier action estimates are allowed")
    has_wall = task.wall_m is not None
    if (task.mass_kg, task.mu_base, task.deadline_s, task.wall_m, task.tol_m) != (
            1.05, .24, 1.4, .9 if has_wall else None, .085 if has_wall else .06):
        raise ValueError("Outside the T3 task family")
    for idx, h in enumerate(history):
        phase, j, wall = (("regular", 3.3, .55) if idx < 2 else
                          ("probe", ORDER[idx-2].impulse_ns, None))
        if (h.phase != phase or h.wall_m != wall or abs(h.impulse_ns-j) > 1e-6 or
                not np.isfinite([h.impulse_ns, h.y_obs_m, h.sigma_obs_m]).all()
                or h.sigma_obs_m <= 0 or (idx and h.step_idx <= history[idx-1].step_idx)):
            raise ValueError("Different probe order or invalid history")
    y = [h.y_obs_m for h in history]
    avg = (y[0]+y[1])*.5
    gap = abs(y[0]-y[1])/hypot(history[0].sigma_obs_m, history[1].sigma_obs_m)
    goal = task.goal_cam_m
    delta = goal-(.46 if has_wall else .60)
    row = [float(has_wall), goal, delta, abs(delta), avg, gap, avg-delta]
    if n >= 1:
        row.extend([y[2], y[2]-avg, y[2]-delta])
    if n == 2:
        row.extend([y[3], y[3]-avg, y[3]-delta, y[3]-y[2], y[3]+y[2]])
    for q in estimates:
        p = np.asarray(q.probs)
        i = q.index
        ref = q.fixed_position
        row.extend([q.p, AXIS[i], p.sum(), (p >= .5).sum(), (p >= q.p*.9).sum(),
                    p[max(i-2, 0)], p[min(i+2, 120)],
                    ref.mean_m, ref.std_m, ref.p95_m-ref.p05_m, ref.hit_wall_prob])
    if n:
        row.extend([abs(estimates[-1].index-estimates[0].index), estimates[-1].p-estimates[0].p])
    if not np.isfinite(row).all():
        raise ValueError("Non-finite public features")
    return np.asarray(row, dtype=float)


def policy_step(forecast, cap, n, allow_abstain=True):
    """Re-evaluate after the next observation. No access to later predictions."""
    f = np.asarray(forecast, float)
    if (not 0 <= n <= cap <= 2 or f.shape != (3-n,) or
            not np.isfinite(f).all() or np.any((f < 0) | (f > 1))):
        raise ValueError("Invalid probability or horizon")
    values = 2*f[:cap-n+1]-1-COST*np.arange(cap-n+1)
    best = int(values.argmax())
    if allow_abstain and values[best] < 0:
        return "abstain"
    return "probe" if best else "execute"


def _pack_forest(forest):
    """Round-trip only numeric arrays. No Python object deserialisation."""
    trees = [e.tree_ for e in forest.estimators_]
    offsets = np.cumsum([0]+[t.node_count for t in trees[:-1]])
    def concat(key):
        return np.concatenate([getattr(t, key) for t in trees])
    out = dict(roots=offsets, feature=concat("feature"), threshold=concat("threshold"),
               value=concat("value")[:, :, 0], dimension=np.asarray(forest.n_features_in_))
    for attr in ("children_left", "children_right"):
        out[attr] = np.concatenate([getattr(t, attr)+k for t, k in zip(trees, offsets)])
    return out


def _forest_predict(tree, X):
    X = np.asarray(X, np.float32)
    if X.ndim != 2 or X.shape[1] != int(tree["dimension"]) or not np.isfinite(X).all():
        raise ValueError("Feature count mismatch or non-finite value")
    nodes = np.broadcast_to(tree["roots"], (len(X), len(tree["roots"]))).copy()
    for _ in range(len(tree["feature"])+1):
        f = tree["feature"][nodes]
        ii, jj = np.nonzero(f >= 0)
        if not len(ii):
            return tree["value"][nodes].mean(axis=1)
        curr = nodes[ii, jj]
        left = X[ii, f[ii, jj]] <= tree["threshold"][curr]
        nodes[ii, jj] = np.where(left, tree["children_left"][curr], tree["children_right"][curr])
    raise ValueError("Cycle in forest")


class Reliability:
    """Pure NumPy at inference. All models are conditional on the fixed V1 selector."""
    def __init__(self, tables):
        self.tables = tables

    @classmethod
    def train(cls, records):
        from sklearn.ensemble import ExtraTreesRegressor
        result = {}
        for n in range(3):
            records_n = records[n]
            y = np.asarray([r["target"] for r in records_n], float)
            if y.shape != (len(records_n), 3-n) or not np.all((y >= 0) & (y <= 1)):
                raise ValueError("Bad calibration targets")
            for mode in ("full", "scalar"):
                x = np.asarray([r[mode] for r in records_n], float)
                estimate = ExtraTreesRegressor(n_estimators=256, min_samples_leaf=12,
                                               max_features=.8, random_state=74370+n,
                                               n_jobs=1).fit(x, y[:, 0] if n == 2 else y)
                table = _pack_forest(estimate)
                pred = _forest_predict(table, x)
                np.testing.assert_allclose(pred, estimate.predict(x).reshape(y.shape),
                                           atol=1e-12, rtol=0)
                result[f"{mode}{n}"] = table
        return cls(result)

    def save(self, path):
        arrays = {name+"_"+k: arr for name, table in self.tables.items() for k, arr in table.items()}
        with Path(path).open("xb") as f:
            np.savez_compressed(f, version=VERSION, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if str(f["version"]) != VERSION:
                raise ValueError("Expected T3 V1 residual calibrator")
            tables = {s+str(n): {} for s in ("full", "scalar") for n in range(3)}
            for k in f.files:
                if k != "version":
                    label, key = k.split("_", 1)
                    tables[label][key] = f[k]
        return cls(tables)

    def predict(self, n, X, mode="full"):
        return _forest_predict(self.tables[f"{mode}{n}"], X)

    def advise(self, task, history, estimates, cap=2, allow_abstain=True):
        """Optional sidecar. No request is sent and no real-world action is executed."""
        x = features(task, history, estimates)
        n = len(history)-2
        forecast = self.predict(n, [x])[0]
        decision = policy_step(forecast, cap, n, allow_abstain)
        return dict(model=VERSION, raw_p=estimates[-1].p, calibrated_p=float(forecast[0]),
                    horizon=forecast[:cap-n+1].tolist(), decision=decision,
                    next_probe_ns=ORDER[n].impulse_ns if decision == "probe" else None,
                    impulse_ns=AXIS[estimates[-1].index] if decision == "execute" else None)
