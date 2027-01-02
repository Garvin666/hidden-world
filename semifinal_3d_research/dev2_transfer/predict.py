"""Freeze decisions from public inputs before evaluating any new executions."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from contracts.interface_v1 import HistoryStep, TaskSpec, validate_feasible_probs
from dev2_model.context import make_model
from dev2_model.model import HASHES
from dev2_model.simulation import AXIS, manifest
from .cases import ENGINES, KINDS, METHODS, digest, load_design, read_rows, save, save_rows, train_split


def fixed_actions(worlds):
    """Integrate a uniform goal shift exactly for each training shot."""
    results = {}
    for k in KINDS:
        values = np.zeros(len(AXIS))
        for w in worlds:
            task, goal = w.task(k == "wall")
            for a, j in enumerate(AXIS):
                x, contact, _ = w.execute(task, goal, j)
                if task.wall_m is None or contact:
                    left = max(goal-.08, x-task.tol_m)
                    right = min(goal+.08, x+task.tol_m)
                    values[a] += max(0., right-left)/.16
        results[k] = dict(idx=int(values.argmax()), train=float(values.max()/len(worlds)))
    return results


def smooth(probs):
    js = np.asarray(AXIS)
    weights = np.exp(-.5*((js[:, None]-js[None, :])/(.03*js[:, None]))**2)
    return np.clip((weights @ probs)/weights.sum(axis=1), 0., 1.).tolist()


def choose(model, history, task, mode):
    probs = model.feasible_action_probs(history, task, AXIS)
    validate_feasible_probs(probs, len(AXIS))
    if mode == "smooth":
        probs = smooth(probs)
    idx = int(np.argmax(probs))
    pos = None
    if mode != "smooth":
        pred, _ = model.predict_task_outcome(history, task, 3.2 if task.wall_m else 1.7)
        pos = asdict(pred)
    return dict(idx=idx, p=probs[idx], pos=pos, probs=probs)


def decisions(rows, model, mode):
    for row in rows:
        for engine in ENGINES:
            history = tuple(HistoryStep(**s) for s in row[engine])
            for kind in KINDS:
                task = TaskSpec(**row["tasks"][kind])
                query = dict(i=row["i"], engine=engine, kind=kind)
                if mode == "fixed":
                    yield dict(**query, n=0, idx=model[kind]["idx"], p=None, pos=None, probs=None)
                else:
                    for n in range(3):
                        yield dict(**query, n=n, **choose(model, history[:2+n], task, mode))


def predict(folder, modes, weights=None, threads=4):
    design = load_design(folder)
    splits = train_split()
    if manifest(splits) != design["train"]:
        raise ValueError("Training data or simulator changed")
    rows = list(read_rows(folder/"public.jsonl"))
    if [r["i"] for r in rows] != list(range(design["size"])):
        raise ValueError("Bad observation coverage")
    for mode in modes:
        start = perf_counter()
        path = folder / mode
        path.mkdir(exist_ok=True)
        if (path/"complete.json").exists():
            raise FileExistsError(f"{mode} already finished")
        neural = mode in ("direct", "residual")
        if neural:
            import torch
            torch.set_num_threads(threads)
            if not weights:
                raise ValueError("Provide a local weights directory")
        model = (fixed_actions(splits["train"]) if mode == "fixed" else
                 make_model(splits, "analytic" if mode == "smooth" else mode, weights=weights))
        meta = dict(mode=mode, input_sha=digest(folder/"inputs.json"), code=digest(Path(__file__)),
                    weights=HASHES if neural else {}, threads=threads if neural else None,
                    fixed=model if mode == "fixed" else None)
        if (path/"run.json").exists():
            if meta != json.loads((path/"run.json").read_text(encoding="utf-8")):
                raise ValueError("Refusing to mix prediction settings")
        else:
            save(path/"run.json", meta)
        hashes = {"run.json": digest(path/"run.json")}
        print(mode, "ready", round(perf_counter()-start, 1), flush=True)
        for i in range(0, len(rows), 16):
            part = path/f"{i:05d}.jsonl"
            if not part.exists():
                save_rows(part, decisions(rows[i:i+16], model, mode))
            hashes[part.name] = digest(part)
            print(mode, min(i+16, len(rows)), "/", len(rows), round(perf_counter()-start, 1), flush=True)
        save(path/"complete.json", hashes)
        del model


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--modes", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    predict(a.folder, a.modes, a.weights, a.threads)
