"""Public-only v1 adapter for team integration. No implicit backend switch."""
from dataclasses import dataclass
import math

import numpy as np
from .rollout_model import TrajectoryModel, observed


class OutsideSupport(ValueError):
    """A numerical extrapolation is possible but unsupported for the demo."""


@dataclass(frozen=True)
class Diagnostics:
    model_id: str
    goal_supported: bool
    effective_worlds: float
    unequal_regular_sigma: bool
    sigma_in_training_range: bool
    warnings: tuple[str, ...]


class PublicWorldModel:
    """Choose the neural or explicit-likelihood variant once, outside the episode.

    The extra inspect() method is optional. It never chooses a probe or an action.
    Explicitly catch OutsideSupport on the caller side and keep a failure receipt.
    """
    def __init__(self, bundle, *, method):
        if method not in ("neural", "likelihood"):
            raise ValueError("Choose neural or likelihood explicitly")
        self.backend = TrajectoryModel(bundle, method)
        self.model_id = self.backend.model_id+"-public-v1"

    def inspect(self, history, task):
        regular, _ = observed(history)
        unequal = len(regular) == 2 and not math.isclose(regular[0][1], regular[1][1], abs_tol=1e-9)
        trained = all(.015 <= h.sigma_obs_m <= .075 for h in history)
        b = self.backend.belief(history, task)
        warnings = []
        if b.fallback:
            warnings.append("goal_outside_reference_support")
        if unequal and self.backend.method == "neural":
            warnings.append("neural_uses_mean_regular_sigma")
        if not trained:
            warnings.append("sigma_outside_synthetic_training_range")
        return Diagnostics(self.model_id, not b.fallback, float(1/(b.weights@b.weights)),
                           unequal, trained, tuple(warnings))

    def _check(self, history, task):
        status = self.inspect(history, task)
        if not status.goal_supported:
            raise OutsideSupport("goal_outside_reference_support")

    def predict_observation(self, history, probe):
        return self.backend.predict_observation(tuple(history), probe)

    def predict_task_outcome(self, history, task, impulse_ns):
        history = tuple(history)
        self._check(history, task)
        if isinstance(impulse_ns, (bool, np.bool_)) or not np.isscalar(impulse_ns):
            raise ValueError("A scalar impulse is required")
        return self.backend.predict_task_outcome(history, task, impulse_ns)

    def feasible_action_probs(self, history, task, candidate_impulses_ns):
        history = tuple(history)
        self._check(history, task)
        js = np.asarray(candidate_impulses_ns)
        if js.ndim != 1 or js.dtype.kind not in "fiu":
            raise ValueError("Pass a one-dimensional sequence of real impulses")
        return self.backend.feasible_action_probs(history, task, js)
