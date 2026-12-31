"""T4 reference-particle world model. Runtime: NumPy, SciPy and interface_v1 only."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import ndtr, expit, softmax
from contracts.interface_v1 import (PredictionDist, RolloutResult, validate_feasible_probs,
                                    validate_prediction)

VERSION = "t4-slide-1"
AXIS = tuple(map(float, np.linspace(.6, 5.5, 121)))
MENU = (0., -.50, .35, .55, .75)
J_PROBE = tuple(math.copysign(math.sqrt(2*.25*9.81*abs(x)), x) for x in MENU)
TIMES = tuple(i/60 for i in range(85))
BASE_SIGMA = .045
METHODS = ("neural", "likelihood", "target")


def probe_index(j):
    if not math.isfinite(j):
        raise ValueError("Invalid probe")
    i = min(range(5), key=lambda k: abs(J_PROBE[k]-j))
    if abs(j-J_PROBE[i]) > 1e-6:
        raise ValueError("Use one of the five v1 probe impulses")
    return i


def observed(history):
    regular = []
    probes = {}
    previous = -1
    for h in history:
        if (h.step_idx <= previous or not np.isfinite([h.y_obs_m, h.sigma_obs_m, h.impulse_ns]).all()
                or h.sigma_obs_m <= 0):
            raise ValueError("Finite ordered public readings with positive sigma required")
        previous = h.step_idx
        if h.phase == "regular" and h.wall_m == .55 and abs(h.impulse_ns-3.3) <= 1e-6:
            if probes:
                raise ValueError("Regular observations must precede probes")
            regular.append((h.y_obs_m, h.sigma_obs_m))
        elif h.phase == "probe" and h.wall_m is None:
            index = probe_index(h.impulse_ns)
            if index in probes:
                raise ValueError("Repeated probes not trained")
            probes[index] = h.y_obs_m, h.sigma_obs_m
        else:
            raise ValueError("Unsupported observation action")
    if not 1 <= len(regular) <= 2 or len(probes) > 2:
        raise ValueError("Expected 1-2 valid regular observations and 0-2 distinct probes")
    return regular, probes


def encode_batch(y, sigma, mask):
    """Columns are regular A, regular B and the five menu slots, independent of order."""
    count = mask[:, :2].sum(axis=1)
    average = (y[:, :2]*mask[:, :2]).sum(axis=1)/count
    gap = np.abs(y[:, 0]-y[:, 1])*mask[:, 1]
    avg_sigma = (sigma[:, :2]*mask[:, :2]).sum(axis=1)/count
    features = [average/.25, gap/.10, count-1., avg_sigma/.045-1.]
    for i, base in enumerate(MENU, 2):
        features.extend([mask[:, i], (y[:, i]-base)*mask[:, i]/.20,
                         (sigma[:, i]/.045-1.)*mask[:, i]])
    return np.stack(features, axis=1).astype(np.float32)


def encode(regular, probes):
    slot = np.zeros((1, 7, 3))
    for k, (y, s) in [*enumerate(regular), *((i+2, v) for i, v in probes.items())]:
        slot[0, k] = y, s, 1.
    return encode_batch(*(slot[:, :, i] for i in range(3)))[0]


def normalized(log_weights):
    if not np.isfinite(log_weights).any() or np.isnan(log_weights).any():
        raise ValueError("No supported reference hypothesis")
    return softmax(log_weights)


def _gauss_int(z):
    return z*ndtr(z)+np.exp(-.5*z*z)/math.sqrt(2*math.pi)


def _measurement(mu, sigma, bad, y, cdf):
    """Gaussian with an optional symmetric signed uniform outlier."""
    z = (y-mu)/sigma
    val = (ndtr(z) if cdf else np.exp(-.5*z*z)/(math.sqrt(2*math.pi)*sigma))*(1-bad)
    chosen = bad[:, 0] > 0
    if np.any(chosen):
        u, s = y-mu[chosen], sigma[chosen]
        fn = _gauss_int if cdf else ndtr
        tail = sum(fn((u-l)/s)-fn((u-h)/s) for l, h in [(-.32, -.18), (.18, .32)])
        val[chosen] += (s if cdf else 1.)*bad[chosen]*np.maximum(tail, 0.)/.28
    return val


def _quantile(x, weight, q):
    order = np.argsort(x.ravel())
    cdf = np.cumsum(weight.ravel()[order])
    i = min(len(order)-1, int(np.searchsorted(cdf, q, side="left")))
    return float(x.ravel()[order[i]])


def _dynamics(a, wall, impulse):
    """Vectorised R3 dynamics. Re-use one trajectory for zero-jitter quantiles."""
    if not math.isfinite(impulse) or not .6 <= impulse <= 5.5:
        raise ValueError("Use a task impulse on [0.6, 5.5] N s")
    mass = 1.05
    n, nq = a["factor"].shape
    index, q = np.where((a["jitter"][:, None] > 0) | (np.arange(nq) == 0))
    back = np.cumsum(np.where(a["jitter"] > 0, nq, 1))-1
    gather = np.where(a["jitter"][:, None] > 0,
                      back[:, None]+np.arange(nq)-nq+1, back[:, None])
    speed = np.maximum(.2, impulse*a["factor"][index, q])/mass
    vx, vy = speed*a["cos_yaw"][index], speed*a["sin_yaw"][index]
    acc = 9.81*a["sin_tilt"][index]+a["wind"][index]/mass
    friction = .24*(9.81*a["cos_tilt"][index])
    bounce = a["bounce"][index]
    x, y = np.zeros_like(speed), np.zeros_like(speed)
    touch = np.zeros(len(speed), bool)
    xs = np.zeros((85, len(speed)), float)
    dt = 1/240
    for step in range(1, 337):
        v = np.hypot(vx, vy)
        rest = (v < 1e-4) & (np.abs(acc) < friction)
        inv = np.divide(1., v, out=np.zeros_like(v), where=v > 1e-4)
        vx += (-friction*vx*inv + acc)*dt
        vy += (-friction*vy*inv)*dt
        vx[rest] = 0.
        vy[rest] = 0.
        x += vx*dt
        y += vy*dt
        side = np.abs(y) > .105
        y[side] = np.sign(y[side])*.105
        vy[side] *= -.35
        if wall is not None:
            coll = (x >= wall) & (vx > 0)
            x[coll] = wall
            vx[coll] *= -bounce[coll]
            vy[coll] *= .85
            touch |= coll
        end = (x < -.55) | (x > 1.25)
        x[end] = np.clip(x[end], -.55, 1.25)
        vx[end] = 0.
        if step % 4 == 0:
            xs[step//4] = x
    return xs[:, gather], touch[gather]


@dataclass(frozen=True)
class WorldBelief:
    weights: np.ndarray
    goals: np.ndarray
    fallback: bool


class TrajectoryModel:
    """Candidate v1 WorldModel. No generation, simulator, device or test file dependency."""
    def __init__(self, path, method="neural"):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.model_id = VERSION+"-"+method
        with np.load(path, allow_pickle=False) as data:
            if str(data["version"]) != VERSION:
                raise ValueError("T4 bundle required")
            self.a = {k: data[k] for k in data.files}
        if (self.a["x"].shape != (512, 2, 121, 9) or self.a["camera"].shape != (512, 6, 9)
                or np.any(self.a["scale"] <= 0)):
            raise ValueError("Invalid T4 reference bank")
        # Bound each instance's cache. There is no retained user's history.
        self._paths = lru_cache(maxsize=6)(lambda wall, j: _dynamics(self.a, wall, j))

    def _log_posterior(self, history):
        regular, probes = observed(history)
        a = self.a
        if self.method == "target":
            return np.zeros(len(a["bias"]))
        if self.method == "neural":
            z = encode(regular, probes)
            for k in range(4):
                z = a[f"w{k}"]@z+a[f"b{k}"]
                if k < 3:
                    z = z*expit(z)
            return z.astype(float)
        logp = np.zeros(len(a["bias"]))
        inputs = [(0, y, s) for y, s in regular]+[(i+1, y, s) for i, (y, s) in probes.items()]
        for col, y, sig in inputs:
            sigma = np.sqrt(np.maximum(0., a["sigma"]**2-BASE_SIGMA**2)+sig**2)
            den = _measurement(a["camera"][:, col], sigma[:, None], a["bad"][:, None], y, False)
            logp += np.log(np.maximum(den.mean(axis=1), 1e-300))
        return logp

    def belief(self, history, task):
        if ((task.mass_kg, task.mu_base, task.deadline_s) != (1.05, .24, 1.40) or
                task.wall_m not in (None, .9) or
                not np.isfinite([task.goal_cam_m, task.tol_m]).all() or task.tol_m <= 0):
            raise ValueError("Unsupported T4 task")
        logp = self._log_posterior(history)
        a = self.a
        goals = (task.goal_cam_m-a["bias"])/a["scale"]
        d = goals-(.60 if task.wall_m is None else .46)
        mask = np.abs(d) <= .08
        fallback = not mask.any()
        if fallback:
            from scipy.special import log_ndtr
            upper = (.08-np.abs(d))/.01
            lower = (-.08-np.abs(d))/.01
            log_prior = log_ndtr(upper)+np.log1p(-np.exp(log_ndtr(lower)-log_ndtr(upper)))
        else:
            log_prior = np.where(mask, 0., -np.inf)
        w = normalized(logp+log_prior-np.log(a["scale"]))
        return WorldBelief(w, goals, fallback)

    def predict_observation(self, history, probe):
        i = probe_index(probe.impulse_ns)
        if probe.wall_m is not None or not math.isclose(probe.target_x_m, MENU[i], abs_tol=1e-6):
            raise ValueError("Inconsistent probe geometry")
        a = self.a
        w = normalized(self._log_posterior(history))
        mu = a["camera"][:, i+1]
        mean = float(w@mu.mean(axis=1))
        extra = a["bad"]*(.18**2+.18*.32+.32**2)/3
        var = float(w@(((mu-mean)**2).mean(axis=1)+a["sigma"]**2+extra))
        def quantile(q):
            lo, hi = float(mu.min()-1.2), float(mu.max()+1.2)
            for _ in range(34):
                mid = (lo+hi)/2
                v = _measurement(mu, a["sigma"][:, None], a["bad"][:, None], mid, True)
                if w@v.mean(axis=1) < q:
                    lo = mid
                else:
                    hi = mid
            return (lo+hi)/2
        pred = PredictionDist(mean, math.sqrt(var), quantile(.05), quantile(.95), 0.)
        validate_prediction(pred)
        return pred

    def predict_task_outcome(self, history, task, impulse_ns):
        b = self.belief(history, task)
        xs, touch = self._paths(task.wall_m, float(impulse_ns))
        wt = np.broadcast_to(b.weights[:, None]/xs.shape[2], xs.shape[1:])
        avg = np.einsum("tmn,mn->t", xs, wt)
        variance = np.maximum(0., np.einsum("tmn,mn->t", xs*xs, wt)-avg**2)
        std = np.sqrt(variance)
        contact = float(np.clip(np.sum(touch*wt), 0., 1.))
        pred = PredictionDist(float(avg[-1]), float(std[-1]), _quantile(xs[-1], wt, .05),
                              _quantile(xs[-1], wt, .95), contact)
        validate_prediction(pred)
        return pred, RolloutResult(TIMES, tuple(map(float, avg)), tuple(map(float, std)), contact)

    def feasible_action_probs(self, history, task, candidate_impulses_ns):
        b = self.belief(history, task)
        js, inverse = np.unique(np.asarray(candidate_impulses_ns, dtype=float), return_inverse=True)
        if js.ndim != 1 or not np.isfinite(js).all() or np.any((js < .6) | (js > 5.5)):
            raise ValueError("Invalid task impulses")
        if not js.size:
            return []
        wall = task.wall_m
        kind = int(wall is None)
        grid = np.asarray(AXIS)
        ids = np.rint((js-.6)*120/4.9).astype(int)
        ok = np.abs(grid[ids]-js) < 1e-10
        scores = np.zeros(len(js))
        if ok.any():
            selected = ids[ok]
            xs = self.a["x"][:, kind][:, selected, :]
            good = np.abs(xs-b.goals[:, None, None]) <= task.tol_m
            if wall is not None:
                good &= self.a["touch"][:, kind][:, selected, :]
            scores[ok] = b.weights @ good.mean(axis=2)
        for i in np.flatnonzero(~ok):
            xs, touch = self._paths(wall, float(js[i]))
            good = np.abs(xs[-1]-b.goals[:, None]) <= task.tol_m
            if wall is not None:
                good &= touch
            scores[i] = b.weights @ good.mean(axis=1)
        result = np.clip(scores[inverse], 0., 1.).tolist()
        validate_feasible_probs(result, len(candidate_impulses_ns))
        return result
