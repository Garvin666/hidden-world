"""Calibrate on sealed T4 trajectories, then freeze T5 intervals on new public histories."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from contracts.interface_v1 import HistoryStep, TaskSpec

from . import intervals, rollout_model
from .cases import KINDS, digest, load_design, new_worlds, read_rows, save, save_rows
from .intervals import ANCHORS, MODES, VERSION, margin, outside, frame_bounds, use_case
from .rollout_model import AXIS, TrajectoryModel, _dynamics, _quantile
from .t4_predict import check as check_t4, load

HERE = Path(__file__).parent


def sample(root, batch, models):
    """Produce all public features without any result file. Cache only training particles."""
    cache = {}
    count = 0
    for row in read_rows(root/(batch+"-worlds")/"public.jsonl"):
        if row["i"] != count:
            raise ValueError("Missing T5 history")
        history = tuple(HistoryStep(**h) for h in row["mujoco"])
        for kind in KINDS:
            task = TaskSpec(**row["tasks"][kind])
            if use_case(task, history) != kind:
                raise ValueError("Wrong T5 task")
            for m, model in models.items():
                belief = model.belief(history, task)
                scores = model.feasible_action_probs(history, task, AXIS)
                idx = int(np.argmax(scores))
                anchor, path = model.predict_task_outcome(history, task, ANCHORS[kind])
                if (kind, idx) not in cache:
                    # Both methods share the exact same decoder, only their weights differ.
                    xs, _ = _dynamics(model.a, task.wall_m, AXIS[idx])
                    cache[kind, idx] = xs[-1].copy()
                end = cache[kind, idx]
                w = np.broadcast_to(belief.weights[:, None]/end.shape[1], end.shape)
                low, high = frame_bounds(path)
                yield dict(i=row["i"], kind=kind, mode=m, idx=idx, p=scores[idx],
                           supported=not belief.fallback, anchor=[anchor.p05_m, anchor.p95_m],
                           selected=[_quantile(end, w, q) for q in (.05, .95)],
                           path=[low.tolist(), high.tolist()])
        count += 1
        if count % 64 == 0:
            print("T5 projections", batch, count, flush=True)
    if count != 384:
        raise ValueError("Expected 384 T5 worlds")


def fit(root, models):
    p = root/"T4"
    seal = load(p/"trials-seal.json")
    if (digest(p/"trials.jsonl") != seal["trials"] or
            digest(p/"prediction-seal.json") != seal["predictions"] or
            digest(p/"predictions.jsonl") != load(p/"prediction-seal.json")["records"]):
        raise ValueError("Changed calibration data")
    originals = {(r["i"], k, a["mode"]): a for r in read_rows(p/"predictions.jsonl")
                 if r["engine"] == "mujoco" for k in KINDS for a in r["actions"][k] if a["mode"] in MODES}
    truth = {(r["i"], r["kind"]): r for r in read_rows(p/"trials.jsonl") if r["engine"] == "mujoco"}
    cal = defaultdict(list)
    rows = []
    for pred in sample(root, "T4", models):
        i, k, m = pred["i"], pred["kind"], pred["mode"]
        base = originals.pop((i, k, m))
        if (pred["idx"] != base["idx"] or abs(pred["p"]-base["p"]) > 1e-10 or
                pred["supported"] == base["fallback"] or
                not np.allclose(pred["anchor"], [base["end"][q] for q in ("p05_m", "p95_m")],
                                atol=1e-12, rtol=0)):
            raise ValueError("Changed T4 selector or interval")
        if not pred["supported"]:
            continue
        record = truth[i, k]
        by = {a["idx"]:a for a in record["trials"]}
        x0 = by[-1]["x"][0]
        xs = by[pred["idx"]]["x"][0]
        first = np.asarray(record["trajectories"][0])
        score = dict(anchor=float(outside(x0, *pred["anchor"])),
                     selected=float(outside(xs, *pred["selected"])),
                     path=float(outside(first, *pred["path"]).max()))
        rows.append(dict(**pred, scores=score))
        for use, value in score.items():
            cal[m, k, use].append(value)
    if originals:
        raise ValueError("Missing T4 calibration data")
    terms = {m: {k: {use:margin(cal[m, k, use]) for use in ("anchor", "selected", "path")}
             for k in KINDS} for m in MODES}
    return rows, terms


def build(root):
    p = root/"T5"
    d = check_t4(root/"T4-worlds", root/"T4")
    test = load_design(root/"T5-worlds")
    known = {w.key for seed in range(621903, 621907) for w in new_worlds(seed, 384)}
    if (test["seed"] != 621907 or test["size"] != 384 or test["train"] != d["train"]
            or len(set(test["worlds"]) | known) != 1920):
        raise ValueError("Wrong T5 source or split")
    p.mkdir(exist_ok=False)
    bundle = root/"T4/model.npz"
    models = {m:TrajectoryModel(bundle, m) for m in MODES}
    rows, terms = fit(root, models)
    save_rows(p/"fit-scores.jsonl", rows)
    save(p/"margins.json", dict(version=VERSION, model=digest(bundle),
        plan=digest(HERE/"T5.md"), methods=digest(HERE/"intervals.py"),
        encoding=digest(Path(rollout_model.__file__)), fitting=digest(Path(__file__)),
        calibration=digest(root/"T4/trials-seal.json"), scores=digest(p/"fit-scores.jsonl"),
        margins=terms))
    save_rows(p/"forecasts.jsonl", sample(root, "T5", models))
    save(p/"forecast-seal.json", dict(source=digest(root/"T5-worlds/inputs.json"),
        margins=digest(p/"margins.json"), forecasts=digest(p/"forecasts.jsonl")))
    print("T5 margins (m)", terms)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
