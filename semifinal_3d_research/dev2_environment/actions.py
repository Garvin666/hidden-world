"""Public, immutable wire types. No references to engines, seeds or hidden state."""
from dataclasses import dataclass
import math
from numbers import Real

from contracts.interface_v1 import CVObservation, FrameMeta, HistoryStep, ProbeAction, TaskSpec


@dataclass(frozen=True)
class Receipt:
    event_id: str
    frame: FrameMeta
    observation: CVObservation
    impulse_ns: float
    wall_m: float | None
    probe_id: str | None
    step_idx: int
    budget_used: int
    budget_remaining: int
    duplicate: bool = False
    executed: bool = True

    @property
    def history_step(self) -> HistoryStep | None:
        o = self.observation
        if not o.valid:
            return None
        return HistoryStep(self.step_idx, self.frame.phase, self.impulse_ns,
                           self.wall_m, o.y_hat_m, o.sigma_cv_m)


@dataclass(frozen=True)
class Episode:
    episode_token: str
    task: TaskSpec
    initial_observations: tuple[Receipt, ...]
    probe_menu: tuple[ProbeAction, ...]
    candidate_impulses_ns: tuple[float, ...]
    budget_max: int
    budget_used: int = 0


@dataclass(frozen=True)
class Result:
    executed: bool
    hit: bool
    x_end_m: float | None
    goal_true_m: float | None
    error_m: float | None
    tol_m: float
    wall_contact: bool | None
    probes_used: int
    net_utility: float
    final_impulse_ns: float | None
    stop_reason: str
    max_feas_prob: float | None
    hc_err: bool | None
    on_grid: bool | None
    episode_done: bool = True


def identifier(value, name):
    if type(value) is not str or not value.strip() or len(value) > 256:
        raise ValueError(f"Expected a nonempty {name} (at most 256 characters)")
    return value


def number(value, name, low=-math.inf, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Invalid {name}")
    try:
        finite = float(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not math.isfinite(finite) or not low <= finite <= high:
        raise ValueError(f"Invalid {name}")
    return finite


def validate_probe(action, menu):
    if type(action) is not ProbeAction:
        raise ValueError("Use a ProbeAction from episode.probe_menu")
    identifier(action.probe_id, "probe id")
    number(action.impulse_ns, "probe impulse")
    number(action.target_x_m, "probe target")
    number(action.cost, "cost")
    if action.wall_m is not None or type(action.description) is not str or action not in menu:
        raise ValueError("Probe does not match this episode's menu")
    return menu[menu.index(action)]
