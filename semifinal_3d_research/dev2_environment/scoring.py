"""Terminal-only score. No model estimates are used to decide success."""
from .actions import Result, number


def score(task, goal, j, x, contact, count, confidence, on_grid):
    x = number(x, "terminal position")
    error = abs(x - goal)
    hit = error <= task.tol_m and (task.wall_m is None or contact)
    hc_err = None if confidence is None else not hit and confidence >= .80
    return Result(True, hit, x, goal, error, task.tol_m, contact, count,
                  (1 if hit else -1) - .05 * count, j, "execute", confidence, hc_err, on_grid)


def abstain(task, count, reason):
    return Result(False, False, None, None, None, task.tol_m, None, count,
                  -.05 * count, None, reason, None, False, None)
