"""Local, synchronous episode host. Give policies only the public return values."""
from copy import deepcopy
import json
from pathlib import Path
from secrets import randbits, token_hex
from threading import Lock

import numpy as np

from . import observation, physics
from .actions import Episode, Receipt, Result, identifier
from .episode import Config, Session


class HiddenWorldEnv:
    def __init__(self, *, engine="r3", observation="sensor", seed=None, budget=2,
                 strict_axis=False, occluded_steps=()):
        """seed controls reproducibility for the host; never include it in model inputs."""
        if engine not in ("r3", "mujoco") or observation not in ("sensor", "cv"):
            raise ValueError("Expected r3/mujoco and sensor/cv")
        if type(budget) is not int or budget not in (0, 1, 2):
            raise ValueError("Probe budget must be 0, 1 or 2")
        if type(strict_axis) is not bool:
            raise ValueError("strict_axis must be boolean")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("Expected a nonnegative integer seed")
        occluded = tuple(occluded_steps)
        if (any(type(i) is not int or i not in range(2 + budget) for i in occluded)
                or (occluded and observation != "cv")):
            raise ValueError("Occlusion requires CV and valid frame indices")
        self._config = Config(engine, observation, budget, strict_axis, occluded)
        self._seeds = None if seed is None else np.random.default_rng(seed)
        self._sessions: dict[str, Session] = {}
        self._mutex = Lock()

    def _session(self, token):
        identifier(token, "episode token")
        if token not in self._sessions:
            raise ValueError("Unknown episode token")
        return self._sessions[token]

    def _start(self, kind, token, seed):
        if self._config.observation == "cv":
            observation.check_cv()  # Fail before any shot if OpenCV is unavailable.
        world, task, goal = physics.make_world(seed, kind)
        session = Session(token, self._config, kind, world, task, goal)
        public = session.start()
        self._sessions[token] = session
        return deepcopy(public)

    def start_episode(self, kind="wall") -> Episode:
        """Two free regular measurements in a fresh wall or free task."""
        if kind not in ("wall", "free"):
            raise ValueError("Expected wall or free")
        with self._mutex:
            seed = (randbits(128) if self._seeds is None else
                    int.from_bytes(self._seeds.bytes(16), "big"))
            return self._start(kind, token_hex(16), seed)

    def execute_probe(self, episode_token, event_id, probe_action) -> Receipt:
        """Issue once per event; repeated responses retain the original budget snapshot."""
        with self._mutex:
            return deepcopy(self._session(episode_token).probe(event_id, probe_action))

    def execute_and_score(self, episode_token, final_action, *, max_feas_prob=None) -> Result:
        """Commit one final impulse in N·s. Only an identical retry can read it again."""
        with self._mutex:
            return deepcopy(self._session(episode_token).execute(final_action, max_feas_prob))

    def lock_episode(self, episode_token):
        """Forward a safety alarm from the decision layer. Irreversible within a session."""
        with self._mutex:
            session = self._session(episode_token)
            if session.result is not None:
                raise ValueError("Episode closed")
            session.locked = True

    def end_episode(self, episode_token, reason="abstain") -> Result:
        with self._mutex:
            return deepcopy(self._session(episode_token).end(reason))

    def export_episode(self, episode_token, path):
        """Host only. Export one closed episode to a new private JSON file."""
        with self._mutex:
            data = self._session(episode_token).archive()
        payload = json.dumps(data, allow_nan=False, indent=2)
        with Path(path).open("x", encoding="utf-8") as f:
            f.write(payload + "\n")

    def release_episode(self, episode_token):
        """Drop a closed episode and its retry cache after exporting the log."""
        with self._mutex:
            if self._session(episode_token).result is None:
                raise ValueError("End the episode before release")
            del self._sessions[episode_token]


# Module-level convenience interface. Explicit hosts allow separate configurations.
_default = HiddenWorldEnv()
start_episode = _default.start_episode
execute_probe = _default.execute_probe
execute_and_score = _default.execute_and_score
end_episode = _default.end_episode
export_episode = _default.export_episode
release_episode = _default.release_episode
lock_episode = _default.lock_episode
