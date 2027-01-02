"""Fixed-history development comparison. No planner or blind evaluation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from contracts.interface_v1 import validate_feasible_probs
from .check import check
from .context import make_model
from .model import HASHES
from .simulation import AXIS, PROBES, manifest, split_worlds


def validation_cases(worlds):
    for i, w in enumerate(worlds):
        # P7 is the same P4 world with a second task, not an independent sample.
        steps = w.readings([PROBES[1], PROBES[4], PROBES[0]])
        for wall in ([True, False] if w.group == "P4_cancel_tilt" else [True]):
            task, goal = w.task(wall)
            js = AXIS
            truth = [w.execute(task, goal, j) for j in js]
            fixed = 3.2 if wall else 1.7
            x, contact, _ = w.execute(task, goal, fixed)
            for n, probe in enumerate((PROBES[1], PROBES[4], PROBES[0])):
                yield i, steps[:2+n], probe, steps[2+n].y_obs_m, task, fixed, x, contact, truth


def evaluate(model, case):
    i, history, probe, y, task, fixed, x, contact, truth = case
    t = perf_counter()
    probs = model.feasible_action_probs(history, task, AXIS)
    ms = (perf_counter()-t)*1000
    validate_feasible_probs(probs, len(AXIS))
    index = int(np.argmax(probs))  # ties: smallest impulse
    obs = model.predict_observation(history, probe)
    pos, _ = model.predict_task_outcome(history, task, fixed)
    n = len(history)-2
    selected_x, selected_contact, hit = truth[index]
    return dict(world_index=i, probes=n, wall=task.wall_m is not None,
                probe=asdict(obs), y=y, position=asdict(pos), x=x, contact=contact,
                action=AXIS[index], p=probs[index], hit=hit, selected_x=selected_x,
                selected_contact=selected_contact, u_net=2*int(hit)-1-.05*n,
                hc_error=not hit and probs[index] >= .8, ms=ms,
                probabilities=probs, labels=[int(label) for _, _, label in truth])


def reliability(p, y):
    p, y = np.asarray(p), np.asarray(y)
    bins = np.minimum(9, (p*10).astype(int))
    return dict(brier=float(np.mean((p-y)**2)), bins=[
        dict(decile=int(k), count=int(sum(bins == k)), p=float(p[bins == k].mean()),
             fraction=float(y[bins == k].mean())) for k in np.unique(bins)])


def summarize(rows):
    def mean(fn):
        return float(np.mean([fn(r) for r in rows]))

    def distribution(key, target):
        samples = list({r["world_index"]: r for r in rows}.values()) if key == "probe" else rows
        errors = [abs(r[key]["mean_m"]-r[target]) for r in samples]
        covered = [r[key]["p05_m"] <= r[target] <= r[key]["p95_m"] for r in samples]
        widths = [r[key]["p95_m"]-r[key]["p05_m"] for r in samples]
        return dict(n=len(samples), mae=float(np.mean(errors)), coverage90=float(np.mean(covered)),
                    width90=float(np.mean(widths)))

    return dict(n=len(rows), probe=distribution("probe", "y"), position=distribution("position", "x"),
                fixed_contact_brier=mean(lambda r: (r["position"]["hit_wall_prob"]-r["contact"])**2),
                actions=reliability(np.concatenate([r["probabilities"] for r in rows]),
                                    np.concatenate([r["labels"] for r in rows])),
                selected=reliability([r["p"] for r in rows], [r["hit"] for r in rows]),
                hit_rate=mean(lambda r: r["hit"]), execution_rate=1.,
                wrong_exec_rate=mean(lambda r: not r["hit"]), hc_err_rate=mean(lambda r: r["hc_error"]),
                u_net=mean(lambda r: r["u_net"]),
                batch_ms_p50_p95=np.percentile([r["ms"] for r in rows], [50, 95]).tolist())


def by_probes(rows):
    groups = {}
    for n in range(3):
        subset = [r for r in rows if r["probes"] == n]
        group = summarize(subset)
        for key, wall in (("wall", True), ("free", False)):
            part = [r for r in subset if r["wall"] == wall]
            group[key] = summarize(part) if part else None
        groups[str(n)] = group
    return groups


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["analytic", "mlp", "residual", "direct"],
                    choices=["analytic", "mlp", "direct", "residual"])
    ap.add_argument("--train", type=int, default=512)
    ap.add_argument("--validation", type=int, default=25)
    ap.add_argument("--seed", type=int, default=31012)
    ap.add_argument("--estimators", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if {"direct", "residual"}.intersection(args.models):
        if not args.weights:
            ap.error("provide local --weights for TabICLv2")
        import torch
        torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    splits = split_worlds(args.seed, args.train, args.validation)
    save(args.out/"manifest.json", manifest(splits))
    cases = list(validation_cases(splits["validation"]))
    for mode in args.models:
        t = perf_counter()
        model = make_model(splits, mode, weights=args.weights, estimators=args.estimators,
                           device=args.device)
        elapsed = perf_counter()-t
        replay = check(model)
        print(model.model_id, "ready", round(elapsed, 2), flush=True)
        rows = [evaluate(model, case) for case in cases]
        groups = by_probes(rows)
        save(args.out/f"{mode}-rows.json", rows)
        save(args.out/f"{mode}.json", dict(protocol="R3-dev-fixed-v1", seed=args.seed,
             train=args.train, validation=args.validation, replay=replay, setup_seconds=elapsed,
             weights=HASHES if mode in ("direct", "residual") else {}, device=args.device,
             by_probes=groups))
        print(mode, [round(g["hit_rate"], 3) for g in groups.values()], flush=True)
        del model


if __name__ == "__main__":
    main()
