"""One public smoke run using real simulator readings, with an optional T4 action."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from .api import HiddenWorldEnv


def demo(args):
    env = HiddenWorldEnv(engine=args.engine, observation=args.observation, seed=args.seed,
                         budget=args.budget, strict_axis=True)
    ep = env.start_episode(args.kind)
    token = ep.episode_token
    receipts = list(ep.initial_observations)
    history = [r.history_step for r in receipts if r.observation.valid]
    for index, probe in enumerate((ep.probe_menu[1], ep.probe_menu[4])[:args.budget]):
        if not history:
            break
        event = f"probe-{index}"
        receipt = env.execute_probe(token, event, probe)
        receipts.append(receipt)
        if receipt.observation.valid:
            history.append(receipt.history_step)
    # Fixed probe schedule for exercising the transport, not a learned planner.
    confidence = None
    reason = None if history else "no_valid_regular"
    if not reason and args.t4:
        from dev2_transfer.adapter import OutsideSupport
        from dev2_transfer.team import load_model
        model = load_model(method="neural")
        try:
            probs = model.feasible_action_probs(history, ep.task, ep.candidate_impulses_ns)
            confidence = max(probs)
            j = ep.candidate_impulses_ns[list(probs).index(confidence)]
            end, _ = model.predict_task_outcome(history, ep.task, j)
            print("T4 predicted x (m)", end.mean_m, "p(hit)", confidence)
        except OutsideSupport as error:
            reason = str(error)
    else:
        j = ep.candidate_impulses_ns[64 if args.kind == "wall" else 27]
    for r in receipts:
        print(r.event_id, r.frame.phase, "camera (m)", r.observation.y_hat_m,
              r.observation.reason, "budget used", r.budget_used)
    result = (env.end_episode(token, reason) if reason else
              env.execute_and_score(token, j, max_feas_prob=confidence))
    print(json.dumps(asdict(result), allow_nan=False, indent=2))
    if args.archive:
        env.export_episode(token, args.archive)
    env.release_episode(token)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("r3", "mujoco"), default="r3")
    parser.add_argument("--observation", choices=("sensor", "cv"), default="sensor")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--budget", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--kind", choices=("wall", "free"), default="wall")
    parser.add_argument("--t4", action="store_true", help="Choose final impulse with T4")
    parser.add_argument("--archive", type=Path, help="New private file, post-reveal only")
    demo(parser.parse_args())
