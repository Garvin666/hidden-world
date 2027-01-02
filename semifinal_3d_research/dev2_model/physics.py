"""History-conditioned R3 grid baseline for the three public prediction calls.

Each N/W/S/F/T family gets 1/5 prior mass. This is a predictive mixture,
independent of R3's normal/abnormal gate and OOD decision policy. Only W
transfers restitution, S transfers camera calibration and T transfers tilt.
The execution puck always has its own public friction and mass.
"""
import math

import numpy as np

from contracts.interface_v1 import PredictionDist, validate_prediction
from world3d_02.semifinal_bench_r3 import benchmark_r3 as r3


_K = r3.K
_SIZE = len(r3.NWSFT_REG)
_LOG_PRIOR = np.r_[math.log(0.2), r3.LOG_PRIOR_WSFT + math.log(0.8)]
_MU = np.full(_SIZE, r3.MU0)
_MU[1 + 2 * _K:1 + 3 * _K] = r3.R1.GRID_MU
_MU[-r3.KT:] = np.asarray(r3.T_GRID)[:, 0]
_THETA = np.zeros(_SIZE)
_THETA[-r3.KT:] = np.radians(np.asarray(r3.T_GRID)[:, 1])
_E = np.full(_SIZE, r3.E0)
_E[1:1 + _K] = r3.R1.W_E
_BIAS = np.zeros(_SIZE)
_SCALE = np.ones(_SIZE)
_BIAS[1 + _K:1 + 2 * _K] = r3.R1.S_A
_SCALE[1 + _K:1 + 2 * _K] = r3.R1.S_SCALE


def _forward(impulses, mass, mu, wall, deadline):
    """Signed vectorized forward_tilted_1d, rows = actions, columns = worlds."""
    v = np.asarray(impulses, dtype=float)[:, None] / mass
    if not np.isfinite(v).all() or (wall is not None and not (0 < wall <= 1.25)):
        raise ValueError("invalid impulse or wall outside track")
    friction = r3.G * mu * np.cos(_THETA)
    downhill = r3.G * np.sin(_THETA)
    plus = np.maximum(0.05, friction - downhill)
    minus = np.maximum(0.05, friction + downhill)
    decel = np.where(v < 0, minus, plus)
    dt = np.minimum(deadline, np.abs(v) / decel)
    x = np.sign(v) * dt * (np.abs(v) - 0.5 * decel * dt)
    contact = np.zeros(x.shape, dtype=bool)
    if wall is not None:
        u2 = v**2 - 2 * plus * wall
        u = np.sqrt(np.maximum(0, u2))
        when = 2 * wall / np.maximum(v + u, 1e-15)
        contact = (v > 0) & (u2 > 0) & (when <= deadline)
        rebound = _E * u
        dt = np.minimum(np.maximum(deadline - when, 0), rebound / minus)
        x = np.where(contact, wall - dt * (rebound - 0.5 * minus * dt), x)
    return np.clip(x, -0.55, 1.25), contact


def _measurement(action):
    x, contact = _forward([action.impulse_ns], r3.M0, _MU, action.wall_m, 2.5)
    return _BIAS + _SCALE * x[0], contact[0]


def _posterior(history):
    logp = _LOG_PRIOR.copy()
    for step in history:
        if not (step.y_obs_m is not None and step.sigma_obs_m is not None
                and math.isfinite(step.y_obs_m) and math.isfinite(step.sigma_obs_m)
                and step.sigma_obs_m > 0):
            raise ValueError("history requires valid readings and positive total sigma")
        means, _ = _measurement(step)
        logp -= 0.5 * ((step.y_obs_m - means) / step.sigma_obs_m) ** 2
    weights = np.exp(logp - logp.max())
    return weights / weights.sum()


def _noisy_quantiles(means, weights):
    """Invert the Gaussian mixture CDF, preserving multimodal predictions."""
    low, high = means.min() - 9 * r3.SIG_MODEL, means.max() + 9 * r3.SIG_MODEL
    scale = math.sqrt(2) * r3.SIG_MODEL
    quantiles = []
    for q in (0.05, 0.95):
        lo, hi = low, high
        for _ in range(34):
            mid = (lo + hi) / 2
            cdf = 0.5 * np.dot(weights, list(map(math.erfc, (means - mid) / scale)))
            if cdf < q:
                lo = mid
            else:
                hi = mid
        quantiles.append(float((lo + hi) / 2))
    return quantiles


def _prob(events, weights):
    return np.clip(np.sum(events * weights, axis=-1), 0, 1)


class AnalyticModel:
    model_id = "analytic-nwsft-v1"

    def predict_observation(self, history, probe):
        """Camera reading including one independent nominal measurement error."""
        w = _posterior(history)
        means, contact = _measurement(probe)
        mean = np.dot(w, means)
        sigma = math.sqrt(np.dot(w, (means - mean)**2) + r3.SIG_MODEL**2)
        pred = PredictionDist(float(mean), sigma, *_noisy_quantiles(means, w),
                              float(_prob(contact, w)))
        validate_prediction(pred)
        return pred

    def task_batch(self, history, task, impulses) -> tuple[list[PredictionDist], list[float]]:
        """Physical x at deadline; success includes required contact in the same world."""
        if (not all(math.isfinite(z) and z > 0 for z in
                    (task.mass_kg, task.mu_base, task.deadline_s, task.tol_m))
                or not math.isfinite(task.goal_cam_m)):
            raise ValueError("invalid task")
        w = _posterior(history)
        x, contact = _forward(impulses, task.mass_kg, task.mu_base, task.wall_m, task.deadline_s)
        goal = (task.goal_cam_m - _BIAS) / _SCALE
        succeeds = np.abs(x - goal) <= task.tol_m
        if task.wall_m is not None:
            succeeds &= contact

        mean = np.sum(x * w, axis=1)
        sigma = np.sqrt(np.sum((x - mean[:, None]) ** 2 * w, axis=1))
        order = np.argsort(x, axis=1)
        cdf = np.cumsum(w[order], axis=1)
        rows = np.arange(len(x))
        lo, hi = (x[rows, order[rows, (cdf >= q).argmax(axis=1)]] for q in (0.05, 0.95))
        predictions = [PredictionDist(*map(float, vals))
                       for vals in zip(mean, sigma, lo, hi, _prob(contact, w))]
        for pred in predictions:
            validate_prediction(pred)
        return predictions, _prob(succeeds, w).tolist()

    def predict_task_outcome(self, history, task, impulse_ns):
        predictions, _ = self.task_batch(history, task, [impulse_ns])
        return predictions[0], None

    def feasible_action_probs(self, history, task, candidate_impulses_ns):
        return self.task_batch(history, task, candidate_impulses_ns)[1]
