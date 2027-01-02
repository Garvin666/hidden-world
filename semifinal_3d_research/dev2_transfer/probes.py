"""Exploratory T2a policy. The test environment can only return a purchased reading."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr, xlogy

from dev2_model.simulation import AXIS, PROBES

COST = .05
POLICIES = ("target", "regular", "reverse", "zero", "fixed2", "random2", "entropy2",
            "fixed_stop", "voi1", "voi2")
# Index 0 is a static reading. Indices 1 and 4 are the original two probes.
PLAN = dict(target=(), regular=(), reverse=(1,), zero=(0,), fixed2=(1, 4), fixed_stop=(1, 4))
BINS = np.arange(-1.2, 1.701, .025)


def _cdf_primitive(z):
    return z*ndtr(z)+np.exp(-.5*z*z)/np.sqrt(2*np.pi)


def measurement(ref, col, values, cdf=False):
    """Mixture over impulse quantiles and signed Uniform(.18,.32) bad readings."""
    y = np.asarray(values)[None, None, :]
    s = ref.sigma[:, None, None]
    bad = ref.bad[:, None, None]
    error = y-ref.camera[:, col, :, None]
    z = error/s
    normal = ndtr(z) if cdf else np.exp(-.5*z*z)/(s*np.sqrt(2*np.pi))
    # Convolve Gaussian noise with the two uniform tails.
    out = normal*(1-bad)
    mask = ref.bad > 0
    if mask.any():
        u, sigma = error[mask], s[mask]
        fn = _cdf_primitive if cdf else ndtr
        tails = sum(fn((u-lo)/sigma)-fn((u-hi)/sigma) for lo, hi in [(-.32, -.18), (.18, .32)])
        out[mask] += (sigma if cdf else 1.) * np.maximum(tails, 0.) * bad[mask]/.28
    return out.mean(axis=1)


def likelihood(ref, col, y):
    return measurement(ref, col, [y])[:, 0]


def normalize(weights):
    total = np.sum(weights)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("No reference can explain these observations")
    return weights/total


def goal_weights(ref, task):
    """Condition on the published target. Keep the T2 hard-support failure visible."""
    centre = .46 if task.wall_m is not None else .60
    goals = (task.goal_cam_m-ref.bias)/ref.scale
    weights = (np.abs(goals-centre) <= .08)/ref.scale
    fallback = not weights.any()
    if fallback:
        weights = (ndtr((goals-centre+.08)/.01)-ndtr((goals-centre-.08)/.01))/ref.scale
    return normalize(weights), goals, fallback


def value_gain(weights, payoff, observation):
    """Expected post-test optimum minus current optimum in success-probability units."""
    joint = observation.T @ (weights[:, None]*payoff)
    return float(joint.max(axis=1).sum()-(weights@payoff).max())


def information_gain(weights, observation):
    """Mutual information between reference-world identity and a binned reading, nats."""
    marginal = weights @ observation
    return float(weights @ xlogy(observation, observation).sum(axis=1)
                 - xlogy(marginal, marginal).sum())


@dataclass
class Belief:
    prior: np.ndarray
    regular: np.ndarray
    payoff: np.ndarray
    fallback: bool


class Planner:
    def __init__(self, ref):
        self.ref = ref
        self.channels = []
        for col in range(1, 1+len(PROBES)):
            cdf = measurement(ref, col, BINS, cdf=True)
            probs = np.maximum(np.diff(cdf, axis=1, prepend=0., append=1.), 0.)
            self.channels.append(probs/probs.sum(axis=1, keepdims=True))

    def condition(self, regular, task):
        if (task.mass_kg, task.mu_base, task.wall_m, task.deadline_s) not in (
                (1.05, .24, .9, 1.4), (1.05, .24, None, 1.4)):
            raise ValueError("Unsupported T2 task")
        prior, goals, fallback = goal_weights(self.ref, task)
        posterior = prior
        if len(regular) != 2:
            raise ValueError("T2 requires two regular observations")
        for h in regular:
            if (h.phase, h.impulse_ns, h.wall_m) != ("regular", 3.3, .55):
                raise ValueError("Wrong regular history")
            posterior = normalize(posterior*likelihood(self.ref, 0, h.y_obs_m))
        k = int(task.wall_m is None)
        success = np.abs(self.ref.x[:, k]-goals[:, None, None]) <= task.tol_m
        if k == 0:
            success &= self.ref.touch[:, k]
        return Belief(prior, posterior, success.mean(axis=2), fallback)

    def decide(self, belief, policy, observe, random_menu=()):
        if policy not in POLICIES:
            raise ValueError("Unknown policy")
        posterior = belief.prior if policy == "target" else belief.regular
        remaining = list(range(len(self.channels)))
        plan = random_menu if policy == "random2" else PLAN.get(policy)
        if policy == "random2" and (len(plan) != 2 or len(set(plan)) != 2):
            raise ValueError("Supply two distinct random probe indices")
        cap = len(plan) if plan is not None else (1 if policy == "voi1" else 2)
        history = []
        declined = None
        for slot in range(cap):
            gain = None
            if policy in ("voi1", "voi2", "fixed_stop"):
                candidates = [plan[slot]] if plan is not None else remaining
                # Discard impossible columns only in the lookahead matrix product.
                possible = belief.payoff[:, np.any(belief.payoff, axis=0)]
                if possible.shape[1] == 0:
                    declined = -COST
                    break
                scores = [2*value_gain(posterior, possible, self.channels[i])-COST
                          for i in candidates]
                gain = float(max(scores))
                if gain <= 0:
                    declined = gain
                    break
                choice = candidates[int(np.argmax(scores))]
            elif policy == "entropy2":
                scores = [information_gain(posterior, self.channels[i]) for i in remaining]
                choice = remaining[int(np.argmax(scores))]
            else:
                choice = plan[slot]
            remaining.remove(choice)
            y = float(observe(slot, choice))
            posterior = normalize(posterior*likelihood(self.ref, choice+1, y))
            history.append(dict(probe=int(choice), y=y, net_gain=gain))
        scores = np.clip(posterior @ belief.payoff, 0., 1.)
        idx = int(np.argmax(scores))
        return dict(idx=idx, j=AXIS[idx], p=float(scores[idx]), n=len(history), steps=history,
                    declined_gain=declined, fallback=belief.fallback)
