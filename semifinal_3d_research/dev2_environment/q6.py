"""Optional live bridge for Dev 1's public Q6 snapshot (92c2454).

Add dev1_core_algo to PYTHONPATH. Only the ledger and three-method wrapper
come from Q6. Its public phase-one policy expects a different evidence schema.
The demo below does not replay or replace any official policy or blind score.
"""
from argparse import ArgumentParser

from dev2_transfer.adapter import OutsideSupport
from dev2_transfer.team import from_ledger, load_model
from . import HiddenWorldEnv


class Q6Session:
    """Single driver, one fresh episode. The environment owns execution.

    Q6 mirrors only accepted receipts. A rejected action must never charge
    Q6, while a purchased action with a missing frame is still charged.
    """

    def __init__(self, env, *, kind="wall", method="neural"):
        from bridge.harness import SessionLedger, ThreeMethodOnlyModel

        self.model = ThreeMethodOnlyModel(load_model(method=method))
        self._env = env
        self.episode = ep = env.start_episode(kind=kind)
        self.ledger = SessionLedger(
            session_id=ep.episode_token, max_probes=ep.budget_max,
            cv_includes_sensor_noise=True, prediction_backend_id=self.model.model_id,
            decision_backend_id="external",
        )
        for row in ep.initial_observations:
            self.ledger.record_regular(action_event_id=row.event_id, frame_id=row.frame.frame_id,
                                       impulse_ns=row.impulse_ns)
            self._consume(row)

    def _consume(self, row):
        self.ledger.consume(action_event_id=row.event_id, step_idx=row.step_idx, frame=row.frame,
                            obs=row.observation, session_id=self.episode.episode_token)
        if not row.duplicate and self.ledger.budget_used != row.budget_used:
            raise RuntimeError("Q6 and environment disagree on probe count")

    @property
    def history(self):
        # Q6 record_regular drops the wall. Restore it only from the actual setup.
        walls = {r.wall_m for r in self.episode.initial_observations}
        if walls != {.55}:
            raise ValueError("Unsupported regular wall for T4")
        return from_ledger(self.ledger.history, regular_wall_m=.55)

    def _check(self):
        if self.ledger.closed:
            raise ValueError("Q6 session closed")
        if self.ledger.lock_alarm:
            self._env.lock_episode(self.episode.episode_token)
            raise ValueError("Q6 alarm locked")

    def probe(self, event_id, action):
        self._check()
        token = self.episode.episode_token
        row = self._env.execute_probe(token, event_id, action)
        self.ledger.issue_probe(action_event_id=row.event_id, frame_id=row.frame.frame_id,
                                impulse_ns=row.impulse_ns, wall_m=row.wall_m,
                                probe_id=row.probe_id, session_id=token)
        self._consume(row)
        return row

    def finish(self, impulse=None, *, probability=None, reason="abstain"):
        if self.ledger.closed:
            raise ValueError("Q6 session closed")
        token = self.episode.episode_token
        if impulse is None:
            if self.ledger.lock_alarm:
                self._env.lock_episode(token)
            result = self._env.end_episode(token, reason=reason)
        else:
            self._check()
            if impulse not in self.episode.candidate_impulses_ns:
                raise ValueError("Q6 requires the team action grid")
            result = self._env.execute_and_score(token, impulse, max_feas_prob=probability)
        # No fabricated execute frame. Terminal truth has no path into history.
        self.ledger.record_score_output(episode_id=token, decision={
            "executed": result.executed, "final_impulse_ns": result.final_impulse_ns,
            "hit": result.hit, "probes_used": result.probes_used,
            "net_utility": result.net_utility, "stop_reason": result.stop_reason,
        })
        self.ledger.close()
        return result


def run_demo(session):
    """Exercise all three T4 methods. Spread is a demo heuristic, not VOI.

    Probe below 0.80 if affordable, then rescore the 121 actions after each
    receipt. Argmax uses the first index to break ties as in Q6 e2e_trace.
    """
    ep, ledger, model = session.episode, session.ledger, session.model
    ledger.decision_backend_id = "demo-t4-spread-argmax"
    if ledger.lock_alarm:
        return session.finish(reason="alarm_locked")
    if not any(r.phase == "regular" for r in ledger.history):
        return session.finish(reason="no_regular_observation")
    while True:
        history = session.history
        try:
            scores = model.feasible_action_probs(history, ep.task, ep.candidate_impulses_ns)
        except OutsideSupport as error:
            return session.finish(reason=str(error))
        best = max(range(len(scores)), key=scores.__getitem__)
        if scores[best] >= .80 or ledger.budget_used == ep.budget_max:
            impulse = ep.candidate_impulses_ns[best]
            model.predict_task_outcome(history, ep.task, impulse)
            return session.finish(impulse, probability=scores[best])
        # Exclude purchases with no observation, too.
        used = {a.probe_id for a in ledger.actions.values() if a.phase == "probe"}
        probe = max((p for p in ep.probe_menu if p.probe_id not in used),
                    key=lambda p: model.predict_observation(history, p).std_m)
        session.probe(f"demo-{ledger.budget_used}", probe)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("r3", "mujoco"), default="r3")
    parser.add_argument("--observation", choices=("sensor", "cv"), default="sensor")
    parser.add_argument("--kind", choices=("wall", "free"), default="wall")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--archive", help="New private post-reveal JSON file")
    args = parser.parse_args()
    env = HiddenWorldEnv(engine=args.engine, observation=args.observation, seed=args.seed,
                         strict_axis=True)
    session = Q6Session(env, kind=args.kind)
    outcome = run_demo(session)
    if args.archive:
        env.export_episode(session.episode.episode_token, args.archive)
    print("Q6 bridge demo", session.model.model_id, args.engine, args.observation, args.kind,
          "history", len(session.ledger.history), "probes", outcome.probes_used,
          "executed", outcome.executed, "hit", outcome.hit, "utility", outcome.net_utility,
          "stop", outcome.stop_reason)
