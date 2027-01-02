"""Evaluate position interval coverage in a separate held-out MuJoCo batch."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import t5_trials
from .cases import KINDS, digest, read_rows, save, save_rows, tasks
from .execute import action
from .metrics import bootstrap_indices, groups, mean
from .t4_predict import load
from .t5_trials import forecasts


def measure(actual, pair, d):
    """Rows are trials, columns are physical instants. Count a path only when all points fit."""
    low, high = np.asarray(pair, float)
    data = np.asarray(actual, float)
    if (not np.isfinite(data).all() or not np.isfinite(pair).all() or not np.isfinite(d)
            or d < 0 or np.any(high < low) or not len(data) or data.shape[1:] != low.shape):
        raise ValueError("Bad T5 coverage inputs")
    def included(delta):
        inside = (data >= low-delta) & (data <= high+delta)
        return inside.reshape(len(data), -1).all(axis=1)
    before, after = included(0.), included(d)
    return dict(raw=float(before.mean()), adjusted=float(after.mean()),
                first_raw=int(before[0]), first_adjusted=int(after[0]), extra_m=d,
                width_raw=float(np.mean(high-low)), width_adjusted=float(np.mean(high-low+2*d)))


def summary(rows):
    return dict(n=len(rows), **{key: mean([r[key] for r in rows]) for key in
                ("raw", "adjusted", "first_raw", "first_adjusted", "extra_m",
                 "width_raw", "width_adjusted")})


def resample(rows, ids, before, after):
    if len({t["i"] for t in rows}) != len(rows):
        raise ValueError("Count a world only once within a task type")
    count = np.zeros(ids.shape[1])
    diff = np.zeros(ids.shape[1])
    for t in rows:
        count[t["i"]] = 1
        diff[t["i"]] = t[after]-t[before]
    denominator = count[ids].sum(axis=1)
    if not np.all(denominator):
        raise ValueError("No supported cases in draw")
    changes = diff[ids].sum(axis=1)/denominator
    return dict(delta=float(diff.sum()/count.sum()),
                ci95=np.quantile(changes, [.025, .975]).tolist())


def score(root):
    path = root/"T5"
    if load(path/"trials-seal.json") != dict(code=digest(Path(t5_trials.__file__)),
            predictions=digest(path/"forecast-seal.json"), trials=digest(path/"trials.jsonl")):
        raise ValueError("Modified T5 evidence")
    worlds, by, terms = forecasts(root)
    required = {key for key, row in by.items() if row["neural"]["supported"]}
    valid = {k:sum(t == k for _, t in required) for k in KINDS}
    scores, total, repeats = [], 0, 0
    for record in read_rows(path/"trials.jsonl"):
        i, k = key = record["i"], record["kind"]
        if key not in required:
            raise ValueError("Duplicate or unrequested T5 execution")
        required.remove(key)
        w = worlds[i]
        task, goal = tasks(w)[k]
        rows = by[key]
        runs = 32 if w.params["jit"] else 1
        repeats += runs
        results = {r["idx"]:r for r in record["trials"]}
        if (len(results) != len(record["trials"]) or record["engine"] != "mujoco" or
                set(results) != {-1, *(r["idx"] for r in rows.values())} or
                record["goal"] != goal or record["tol"] != task.tol_m or w.group != record["group"]):
            raise ValueError("Bad T5 outcome")
        for a, r in results.items():
            if (r["j"] != action(k, a) or len(r["x"]) != runs or len(r["contact"]) != runs or
                    not np.isfinite(r["x"]).all() or not all(type(v) is bool for v in r["contact"])
                    or (k == "free" and any(r["contact"]))):
                raise ValueError("Bad T5 repeats")
            total += runs
        trace = np.asarray(record["trajectories"])
        if trace.shape != (runs, 28) or not np.array_equal(trace[:, -1], results[-1]["x"]):
            raise ValueError("Anchor trajectory mismatch")
        for mode, r in rows.items():
            for use, actual in (("anchor", results[-1]["x"]), ("selected", results[r["idx"]]["x"]),
                                ("path", trace)):
                d = terms[mode][k][use]["extra_m"]
                scores.append(dict(i=i, kind=k, group=w.group, mode=mode, use=use,
                                   **measure(actual, r[use], d)))
    if required:
        raise ValueError("Missing supported executions")
    ids = bootstrap_indices(np.array([w.group for w in worlds]))
    out = []
    for (m, k, use), rs in groups(scores, "mode", "kind", "use").items():
        out.append(dict(mode=m, kind=k, use=use, **summary(rs),
                        first=resample(rs, ids, "first_raw", "first_adjusted"),
                        change=resample(rs, ids, "raw", "adjusted")))
    result = dict(seed=621907, worlds=len(worlds), supported=valid, unsupported=768-sum(valid.values()),
                  executions=total, paths=repeats, overall=out, groups=[
                      dict(mode=m, kind=k, use=u, group=g, **summary(rs))
                      for (m, k, u, g), rs in groups(scores, "mode", "kind", "use", "group").items()])
    save_rows(path/"scored.jsonl", scores)
    save(path/"summary.json", result)
    print("Eligible", valid, "executions", total)
    for r in out:
        if r["mode"] == "neural":
            print(r)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    score(p.parse_args().root)
