"""Independent T1 audit. Only reads frozen JSON files and uses Python + NumPy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

ENGINES = ("r3", "mujoco")
GROUPS = ("P1_friction", "P2_cam_shift", "P3_compound", "P4_cancel_tilt",
          "P5_wall_wear", "P6_extreme")
TASKS = {"wall": (.46, .085, 3.2), "free": (.60, .060, 1.7)}
MODES = {"fixed": (0,), **{m: (0, 1, 2) for m in ("analytic", "direct", "residual", "smooth")}}
METRICS = ("hit", "net", "hc_error", "hc_coverage", "brier", "mae")


def check(ok, where):
    if not ok:
        raise ValueError(f"T1 audit failed at {where}")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def near(x, y):
    return finite(x) and abs(x-y) <= 1e-10


def evidence(design, trials):
    """Rebuild physical goals from the test RNG stream, never from a camera goal."""
    size = design["size"]
    check(size > 0 and size % 6 == 0 and len(design["worlds"]) == len(set(design["worlds"])) == size,
          "world manifest")
    goals = {}
    for i in range(size):
        s = int(np.random.SeedSequence([design["seed"], 3, i]).generate_state(1, np.uint64)[0])
        shifts = np.random.default_rng([s, 4]).uniform(-.08, .08, 2)
        for k, shift in zip(TASKS, shifts):
            goals[i, k] = TASKS[k][0] + float(shift)

    cases = {}
    for row in trials:
        i, e, k = key = row["i"], row["engine"], row["kind"]
        check(type(i) is int and (i, k) in goals and e in ENGINES and key not in cases,
              ("trial key", key))
        _, tol, ref = TASKS[k]
        goal = goals[i, k]
        check(row["group"] == GROUPS[i % 6] and near(row["goal"], goal) and near(row["tol"], tol),
              ("physical task", key))
        repeats = 32 if i % 6 in (2, 5) else 1
        shots = cases[key] = {}
        for t in row["trials"]:
            a, xs, cs = t["idx"], t["x"], t["contact"]
            check(type(a) is int and -1 <= a <= 120 and a not in shots and
                  near(t["j"], ref if a == -1 else .6 + a*4.9/120), ("action", key, a))
            check(len(xs) == len(cs) == repeats and all(map(finite, xs)) and
                  all(type(c) is bool for c in cs) and (k == "wall" or not any(cs)),
                  ("repeat/contact evidence", key, a))
            hits = [int(abs(x-goal) <= tol and (k == "free" or c)) for x, c in zip(xs, cs)]
            shots[a] = xs, hits
        check(-1 in shots, ("reference action", key))
    check(len(cases) == 4*size, "trial coverage")
    return cases


def recompute(design, trials, decisions):
    cases = evidence(design, trials)
    selected = {(i, k): {-1} for i, _, k in cases}
    fixed = {}
    scores = {(e, m, n): {} for e in ENGINES for m, ns in MODES.items() for n in ns}
    for mode, row in decisions:
        i, e, k, n, a = (row[x] for x in ("i", "engine", "kind", "n", "idx"))
        key = (e, mode, n)
        at = (key, i, k)
        check(all(type(v) is int for v in (i, n, a)) and key in scores and
              (i, k) not in scores[key] and a >= 0 and a in cases.get((i, e, k), {}), at)
        selected[i, k].add(a)
        shots = cases[i, e, k]
        hits = shots[a][1]
        hit = fmean(hits)
        p, ps, pos = row["p"], row["probs"], row["pos"]
        hc_error = hc_coverage = brier = mae = None
        if mode == "fixed":
            check(all(v is None for v in (p, ps, pos)) and fixed.setdefault(k, a) == a, ("fixed", at))
        else:
            check(len(ps) == 121 and all(finite(q) and 0 <= q <= 1 for q in ps) and
                  ps.index(max(ps)) == a and near(p, ps[a]), ("argmax", at))
            hc_coverage = int(p >= .8)
            hc_error = (1-hit)*hc_coverage
            brier = fmean((p-y)**2 for y in hits)
            if mode != "smooth":
                check(finite(pos["mean_m"]), ("position", at))
                mae = fmean(abs(pos["mean_m"]-x) for x in shots[-1][0])
        scores[key][i, k] = hit, 2*hit-1-.05*n, hc_error, hc_coverage, brier, mae

    for (i, e, k), shots in cases.items():
        check(set(shots) == selected[i, k], ("paired action coverage", i, e, k))
    result = {}
    for key, tasks in scores.items():
        # Each world has exactly two tasks. Every task gets one vote, even with 32 executions.
        check(len(tasks) == 2*design["size"], ("decision coverage", key))
        result[key] = {name: None if col[0] is None else fmean(col)
                       for name, col in zip(METRICS, zip(*tasks.values()))}
    return result


def compare(expected, published):
    seen = set()
    for row in published:
        key = (row["engine"], row["mode"], row["n"])
        check(key in expected and key not in seen, ("summary key", key))
        seen.add(key)
        for name, value in expected[key].items():
            got = row[name]
            check(got is None if value is None else near(got, value), (key, name, got, value))
    check(seen == set(expected), "summary coverage")


def audit(folder):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def rows(path):
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def decisions():
        for mode in MODES:
            root = folder/mode
            check(sha(root/"complete.json") == seal["predictions"][mode], ("decision seal", mode))
            hashes = read(root/"complete.json")
            check(set(hashes) == {"run.json"} | {p.name for p in root.glob("*.jsonl")}, mode)
            run = read(root/"run.json")
            check(run["mode"] == mode and run["input_sha"] == sha(folder/"inputs.json"), mode)
            for name in sorted(hashes):
                check(sha(root/name) == hashes[name], (mode, name))
                if name != "run.json":
                    for r in rows(root/name):
                        if mode == "fixed":
                            check(r["idx"] == run["fixed"][r["kind"]]["idx"], "fixed action")
                        yield mode, r

    hashes = read(folder/"inputs.json")
    for name in ("design.json", "public.jsonl"):
        check(sha(folder/name) == hashes[name], name)
    seal = read(folder/"trials-seal.json")
    check(sha(folder/"trials.jsonl") == seal["trials"], "execution seal")
    design = read(folder/"design.json")
    for split, ids in design["train"]["worlds"].items():
        check(set(design["worlds"]).isdisjoint(ids), ("world overlap", split))
    result = recompute(design, rows(folder/"trials.jsonl"), decisions())
    compare(result, read(folder/"summary.json")["overall"])
    return f'OK: {design["size"]} paired worlds, {len(result)} rows, {len(result)*len(METRICS)} fields'


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(audit(parser.parse_args().folder))
