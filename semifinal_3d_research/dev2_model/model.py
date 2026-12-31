"""Public-input adapters. Scoring labels and generator state never enter inference."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from contracts.interface_v1 import PredictionDist, validate_feasible_probs, validate_prediction
from .physics import AnalyticModel

HASHES = {
    "classifier": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    "regressor": "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
}


def weights_path(folder, kind):
    path = Path(folder) / f"tabicl-{kind}-v2-20260212.ckpt"
    if sha256(path.read_bytes()).hexdigest() != HASHES[kind]:
        raise ValueError(f"Unexpected checkpoint: {path}")
    return path


def encode(history):
    """Two regular readings and up to two valid probes. Explicit presence masks."""
    slots = {"regular": [], "probe": []}
    previous = -1
    for s in history:
        if (s.phase not in slots or s.step_idx <= previous or s.sigma_obs_m <= 0
                or (s.wall_m is not None and not 0 < s.wall_m <= 1.25)
                or not np.isfinite([s.impulse_ns, s.y_obs_m, s.sigma_obs_m]).all()):
            raise ValueError("Invalid or unordered observation")
        previous = s.step_idx
        slots[s.phase].append([1., s.impulse_ns, s.wall_m or 0., s.y_obs_m, s.sigma_obs_m])
    row = []
    for steps in slots.values():
        if len(steps) > 2:
            raise ValueError("Only two regular readings and two probes supported")
        for step in steps:
            row.extend(step)
        row.extend([0.] * (5 * (2 - len(steps))))
    return row


class Features:
    def __init__(self, residual):
        self.phys = AnalyticModel() if residual else None

    def probe(self, history, probe):
        if probe.wall_m is not None or not np.isfinite([probe.impulse_ns, probe.target_x_m]).all():
            raise ValueError("Only finite free probes supported")
        row = encode(history) + [probe.impulse_ns, probe.target_x_m]
        if not self.phys:
            return row, 0.
        p = self.phys.predict_observation(history, probe)
        return row + [p.mean_m, p.std_m], p.mean_m

    def task(self, history, task, js):
        if (not np.isfinite(js).all() or not np.isfinite(task.goal_cam_m)
                or (task.wall_m is not None and not 0 < task.wall_m <= 1.25)
                or not all(np.isfinite(v) and v > 0 for v in
                           (task.mass_kg, task.mu_base, task.deadline_s, task.tol_m))):
            raise ValueError("Invalid task or action")
        base = encode(history) + [task.mass_kg, task.mu_base, task.deadline_s, task.goal_cam_m,
                                  task.tol_m, float(task.wall_m is not None), task.wall_m or 0.]
        rows = [base + [j] for j in js]
        if not self.phys:
            return rows, np.zeros(len(js))
        preds, probs = self.phys.task_batch(history, task, js)
        for row, p, prob in zip(rows, preds, probs):
            row.extend([p.mean_m, p.std_m, p.hit_wall_prob, prob, p.mean_m-task.goal_cam_m])
        return rows, np.array([p.mean_m for p in preds])


def fit_estimator(kind, table, weights, estimators, device):
    from tabicl import TabICLClassifier, TabICLRegressor
    cls = TabICLClassifier if kind == "classifier" else TabICLRegressor
    model = cls(model_path=weights_path(weights, kind), allow_auto_download=False,
                n_estimators=estimators, kv_cache=True, device=device, random_state=42)
    x, y = table
    return model.fit(np.asarray(x, dtype=float), np.asarray(y))


def fit_mlp(classification, table):
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cls = MLPClassifier if classification else MLPRegressor
    model = make_pipeline(StandardScaler(), cls(hidden_layer_sizes=(64, 64), max_iter=1600,
                                                random_state=42))
    return model.fit(*table)


class LearnedModel:
    def __init__(self, mode, tables, weights=None, estimators=1, device="cpu", calibration=None):
        if mode not in ("mlp", "direct", "residual"):
            raise ValueError(mode)
        self.features = Features(mode == "residual")
        self.model_id = "mlp-v1" if mode == "mlp" else f"tabicl-v2-{mode}-e{estimators}-v1"
        self.heads = {}
        self.errors = {}
        for key in ("probe", "position", "wall", "free"):
            classify = key in ("wall", "free")
            if classify and set(tables[key][1]) != set(range(3 if key == "wall" else 2)):
                raise ValueError(f"Missing event classes in {key}. Increase train worlds.")
            if mode == "mlp":
                head = fit_mlp(classify, tables[key])
                if not classify:
                    x, y = calibration[key]
                    errors = y - head.predict(x)
                    self.errors[key] = (np.std(errors), *np.quantile(errors, [.05, .95]))
            else:
                head = fit_estimator("classifier" if classify else "regressor", tables[key],
                                     weights, estimators, device)
            self.heads[key] = head

    def _dist(self, key, row, offset, contact):
        head = self.heads[key]
        x = np.asarray([row], dtype=float)
        if key in self.errors:
            mean = head.predict(x)[0]
            std, lo, hi = self.errors[key]
            lo, hi = mean + lo, mean + hi
        else:
            out = head.predict(x, output_type=["mean", "variance", "quantiles"], alphas=[.05, .95])
            mean = out["mean"][0]
            std = np.sqrt(out["variance"][0])
            lo, hi = out["quantiles"][0]
        p = PredictionDist(float(mean)+offset, float(std), float(lo)+offset, float(hi)+offset,
                           float(contact))
        validate_prediction(p)
        return p

    def predict_observation(self, history, probe):
        row, offset = self.features.probe(history, probe)
        return self._dist("probe", row, offset, 0.)

    def _events(self, task, rows):
        wall = task.wall_m is not None
        head = self.heads["wall" if wall else "free"]
        # Wall: 0 no contact, 1 contact and miss, 2 contact and hit.
        # Free: 0 miss, 1 hit. Never multiply two marginal probabilities.
        probs = head.predict_proba(np.asarray(rows, dtype=float))
        hit = probs[:, -1].astype(float)
        contact = np.minimum(1., probs[:, 1:].sum(axis=1)) if wall else np.zeros(len(rows))
        validate_feasible_probs(hit.tolist(), len(rows))
        validate_feasible_probs(contact.tolist(), len(rows))
        return hit, contact

    def predict_task_outcome(self, history, task, impulse_ns):
        rows, offsets = self.features.task(history, task, [impulse_ns])
        _, contact = self._events(task, rows)
        return self._dist("position", rows[0], float(offsets[0]), contact[0]), None

    def feasible_action_probs(self, history, task, candidate_impulses_ns):
        if not len(candidate_impulses_ns):
            return []
        js, inverse = np.unique(candidate_impulses_ns, return_inverse=True)
        rows, _ = self.features.task(history, task, js)
        return self._events(task, rows)[0][inverse].tolist()
