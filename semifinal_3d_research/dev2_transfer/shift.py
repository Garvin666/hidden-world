"""T3: stronger analytic control with independent camera translations."""
from argparse import ArgumentParser
from pathlib import Path
import math

import numpy as np
from contracts.interface_v1 import HistoryStep, TaskSpec, validate_feasible_probs
from dev2_model import physics
from dev2_model.simulation import AXIS
from .cases import ENGINES, KINDS, digest, load_design, read_rows, save, save_rows

SHIFT = np.arange(-50, 51) / 200
CAMERA_BIAS = np.r_[physics._BIAS, SHIFT]
CAMERA_SCALE = np.r_[physics._SCALE, np.ones(len(SHIFT))]
MODES = ("analytic", "translate", "bounded")


def log_posterior(history):
    # Proportional weights for six equally likely families. Normalise after optional
    # target conditioning so unlikely but supported hypotheses are not rounded to zero.
    log_w = np.r_[physics._LOG_PRIOR + math.log(5/6),
                  np.full(len(SHIFT), -math.log(6*len(SHIFT)))]
    for h in history:
        if not np.isfinite([h.y_obs_m, h.sigma_obs_m]).all() or h.sigma_obs_m <= 0:
            raise ValueError("A finite public reading and positive sigma are required")
        base, _ = physics._measurement(h)
        means = np.r_[base, base[0]+SHIFT]
        log_w -= 0.5*((h.y_obs_m-means)/h.sigma_obs_m)**2
    return log_w


def prior_condition(log_w, task, bounded=False):
    if not np.isfinite(task.goal_cam_m):
        raise ValueError("A finite camera goal is required")
    goals = (task.goal_cam_m-CAMERA_BIAS)/CAMERA_SCALE
    center = .60 if task.wall_m is None else .46
    support = np.abs(goals-center) <= .08+1e-12
    fallback = bounded and not support.any()
    if bounded and not fallback:
        log_w = np.where(support, log_w-np.log(CAMERA_SCALE), -np.inf)
    w = np.exp(log_w-log_w.max())
    return w/w.sum(), goals, fallback


def probabilities(history, task, impulses=AXIS):
    """Keep the original baseline intact, add a family, then a goal prior."""
    original = physics.AnalyticModel().feasible_action_probs(history, task, impulses)
    yield "analytic", original, False
    x, contact = physics._forward(impulses, task.mass_kg, task.mu_base,
                                  task.wall_m, task.deadline_s)
    # Each new translated camera shares the nominal physical dynamics (column 0).
    positions = np.concatenate((x, np.repeat(x[:, :1], len(SHIFT), axis=1)), axis=1)
    touch = np.concatenate((contact, np.repeat(contact[:, :1], len(SHIFT), axis=1)), axis=1)
    lw = log_posterior(history)
    for mode in MODES[1:]:
        w, goals, fallback = prior_condition(lw, task, mode == "bounded")
        events = np.abs(positions-goals) <= task.tol_m
        if task.wall_m is not None:
            events &= touch
        scores = physics._prob(events, w).tolist()
        validate_feasible_probs(scores, len(impulses))
        yield mode, scores, fallback


def choose(row, engine, kind):
    history = tuple(HistoryStep(**h) for h in row[engine])
    task = TaskSpec(**row["tasks"][kind])
    if len(history) != 4 or [h.phase for h in history] != ["regular"]*2+["probe"]*2:
        raise ValueError("Expected T3 two-probe public history")
    for mode, probs, fallback in probabilities(history, task):
        idx = int(np.argmax(probs))
        yield dict(i=row["i"], engine=engine, kind=kind, mode=mode, n=2,
                   idx=idx, p=probs[idx], probs=probs, fallback=fallback)


def predict(folder):
    design = load_design(folder)
    root = Path(__file__).parent
    if digest(Path(physics.__file__)) != design["files"]["dev2_model/physics.py"]:
        raise ValueError("V1 analytic model changed")
    def rows():
        count = 0
        for row in read_rows(folder/"public.jsonl"):
            if row["i"] != count:
                raise ValueError("Expected ordered worlds")
            for en in ENGINES:
                for kind in KINDS:
                    yield from choose(row, en, kind)
            count += 1
        if count != design["size"]:
            raise ValueError("Missing observations")
    path = folder/"shift.jsonl"
    save_rows(path, rows())
    save(folder/"shift-seal.json", dict(source=digest(folder/"inputs.json"),
                                        plan=digest(root/"T3_SHIFT.md"), code=digest(Path(__file__)),
                                        choices=digest(path)))
    print("T3 analytic decisions", design["size"]*len(ENGINES)*len(KINDS)*len(MODES))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    predict(parser.parse_args().folder)
