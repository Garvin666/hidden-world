"""Private episode state; never passed to policy, model or CV."""
from dataclasses import asdict, dataclass, field, replace
from uuid import NAMESPACE_OID, uuid5

from contracts.interface_v1 import CVObservation, FrameMeta, ProbeAction, TaskSpec
from dev2_model.simulation import AXIS, PROBES, World, r3

from . import observation, physics, scoring
from .actions import Episode, Receipt, Result, identifier, number, validate_probe


@dataclass(frozen=True)
class Config:
    engine: str
    observation: str
    budget: int
    strict_axis: bool
    occluded_steps: tuple[int, ...]


@dataclass
class Session:
    token: str
    config: Config
    kind: str
    world: World
    task: TaskSpec
    goal: float
    regular: tuple[Receipt, ...] = ()
    probes: dict[str, Receipt] = field(default_factory=dict)
    locked: bool = False
    result: Result | None = None

    def start(self):
        self.regular = tuple(self._read(f"regular-{i}", i, None) for i in range(2))
        return Episode(self.token, self.task, self.regular, PROBES, AXIS, self.config.budget)

    def _read(self, event, index, probe: ProbeAction | None):
        j, wall = (r3.J0, r3.L0) if probe is None else (probe.impulse_ns, None)
        phase = "regular" if probe is None else "probe"
        frame_id = uuid5(NAMESPACE_OID, f"{self.token}-{index}").hex
        frame = FrameMeta(frame_id, phase, 2.5 * (index + 1))
        y = physics.measure(self.config.engine, self.world, index, j, wall)
        number(y, "camera position")
        try:
            obs = observation.read(self.config.observation, frame, y, r3.SIG_MODEL,
                                   wall, index in self.config.occluded_steps)
        except Exception as exc:
            if self.config.observation != "cv":
                raise
            # A physical shot already happened. Even a failed image pipeline costs
            # one probe; never substitute the simulator coordinate for lost pixels.
            obs = CVObservation(frame.frame_id, None, r3.SIG_MODEL, False,
                                confidence=0., reason="cv_failure:" + type(exc).__name__)
        used = max(0, index - 1)
        return Receipt(event, frame, obs, j, wall, None if probe is None else probe.probe_id,
                       index, used, self.config.budget - used)

    def _active(self):
        if self.result is not None:
            raise ValueError("Episode closed")
        if self.locked:
            raise ValueError("Alarm locked; abstain only")

    def probe(self, event, action):
        self._active()
        identifier(event, "event id")
        action = validate_probe(action, PROBES)
        if event in self.probes:
            previous = self.probes[event]
            if previous.probe_id != action.probe_id:
                raise ValueError("Event id reused for a different action")
            return replace(previous, duplicate=True)
        if any(event == r.event_id for r in self.regular):
            raise ValueError("Reserved regular event id")
        if len(self.probes) >= self.config.budget:
            raise ValueError("Probe budget exhausted")
        if any(action.probe_id == r.probe_id for r in self.probes.values()):
            raise ValueError("T4 requires distinct probes")
        receipt = self._read(event, 2 + len(self.probes), action)
        self.probes[event] = receipt
        return receipt

    def execute(self, impulse, probability):
        j = number(impulse, "final impulse", AXIS[0], AXIS[-1])
        on_grid = j in AXIS
        if self.config.strict_axis and not on_grid:
            raise ValueError("Use one of the 121 Q6 impulses")
        if probability is not None:
            probability = number(probability, "max_feas_prob", 0., 1.)
        if self.result is not None and self.result.executed and (
                j, probability) == (self.result.final_impulse_ns, self.result.max_feas_prob):
            return self.result
        self._active()
        x, touch = physics.shoot(self.config.engine, self.world, self.task, j)
        self.result = scoring.score(self.task, self.goal, j, x, touch, len(self.probes),
                                    probability, on_grid)
        return self.result

    def end(self, reason):
        identifier(reason, "abstain reason")
        if self.result is not None:
            if self.result.executed or self.result.stop_reason != reason:
                raise ValueError("Episode closed")
            return self.result
        self.result = scoring.abstain(self.task, len(self.probes), reason)
        return self.result

    def archive(self):
        if self.result is None:
            raise ValueError("Cannot reveal a live episode")
        return dict(schema="hidden-world-episode-v1", episode_id=self.token, kind=self.kind,
                    config=asdict(self.config), seed=self.world.seed, group=self.world.group,
                    world_id=self.world.key, task=asdict(self.task), locked=self.locked,
                    receipts=[asdict(r) for r in (*self.regular, *self.probes.values())],
                    result=asdict(self.result))
