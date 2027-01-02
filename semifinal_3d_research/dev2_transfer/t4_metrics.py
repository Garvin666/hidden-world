"""Score independently timed trajectories, probe measurements and execution choices."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import t4_trials
from .audit import evidence
from .cases import ENGINES, KINDS, digest, read_rows, save, save_rows
from .metrics import bootstrap_indices, contrast, groups, mean
from .t4_trials import read_predictions
from .t4_predict import ALL_METHODS, load


def trajectory_metrics(pred, actual):
    x, s = [np.asarray(pred["trajectory"][key])[3::3] for key in ("x_mean_m", "x_std_m")]
    if actual.ndim != 2 or actual.shape[1] != 28 or x.shape != (28,) or s.shape != (28,):
        raise ValueError("Mismatch in common 20 Hz samples")
    err = np.abs(actual-x)
    pos = pred["end"]
    final = actual[:, -1]
    return dict(path_mae=float(err.mean()), path_cover=float((err <= s+1e-12).mean()),
                path_mean_std=float(s.mean()), mae=float(err[:, -1].mean()),
                interval_cover=float(np.mean((pos["p05_m"] <= final) & (final <= pos["p95_m"]))),
                interval_width=pos["p95_m"]-pos["p05_m"])


def rates(rows):
    return dict(tasks=len(rows), fallback=sum(r["fallback"] for r in rows),
                **{key: mean([r[key] for r in rows]) for key in
                   ("path_mae", "path_cover", "path_mean_std", "mae", "interval_cover",
                    "interval_width", "p", "hit", "brier", "hc_error", "hc_coverage", "net")})


def observations(public, predictions):
    out = []
    for (i, e), row in predictions.items():
        for mode, upcoming in row["upcoming"].items():
            for k, pred in enumerate(upcoming):
                actual = public[i][e][k+2]["y_obs_m"]
                out.append(dict(i=i, engine=e, mode=mode, n=k,
                                mae=abs(pred["mean_m"]-actual),
                                coverage=float(pred["p05_m"] <= actual <= pred["p95_m"]),
                                width=pred["p95_m"]-pred["p05_m"]))
    return [dict(engine=e, mode=m, n=n, observations=len(rs),
                 **{k: mean([r[k] for r in rs]) for k in ("mae", "coverage", "width")})
            for (e, m, n), rs in groups(out, "engine", "mode", "n").items()]


def evaluate(source, folder):
    if load(folder/"trials-seal.json") != dict(predictions=digest(folder/"prediction-seal.json"),
            trials=digest(folder/"trials.jsonl"), code=digest(Path(t4_trials.__file__))):
        raise ValueError("Changed T4 trials")
    pool, predictions = read_predictions(source, folder)
    records = list(read_rows(folder/"trials.jsonl"))
    targets = evidence(load(source/"design.json"), records)
    raw = list(read_rows(source/"public.jsonl"))
    if [r["i"] for r in raw] != list(range(len(pool))):
        raise ValueError("Unordered public history")
    scored, total, traces = [], 0, 0
    for trial in records:
        i, e, k = key = trial["i"], trial["engine"], trial["kind"]
        actual = np.asarray(trial["trajectories"], float)
        choices = predictions[i, e]["actions"][k]
        base = targets[key]
        if (actual.shape != (len(base[-1][0]), 28) or not np.isfinite(actual).all()
                or not np.array_equal(actual[:, -1], base[-1][0])
                or set(base) != {-1, *(t["idx"] for t in choices)}):
            raise ValueError("Mismatched anchor or execution coverage")
        total += sum(len(xs) for xs, hits in base.values())
        traces += len(actual)
        for v in choices:
            q = np.array(base[v["idx"]][1])
            p = v["p"]
            scored.append(dict(i=i, engine=e, kind=k, mode=v["mode"], group=trial["group"],
                idx=v["idx"], p=p, hit=float(q.mean()), brier=float(((p-q)**2).mean()),
                hc_coverage=int(p >= .8), hc_error=(1-float(q.mean()))*(p >= .8),
                net=2*float(q.mean())-1-.10, fallback=v["fallback"], **trajectory_metrics(v, actual)))
    ids = bootstrap_indices(np.array([w.group for w in pool]))
    methods = groups(scored, "engine", "mode")
    pairs = []
    for e in ENGINES:
        for m in ALL_METHODS[1:]:
            x, y = methods[e, "neural"], methods[e, m]
            pairs.append(dict(engine=e, reference=m,
                **{k: contrast(x, y, ids, k) for k in ("path_mae", "mae", "hit", "brier")}))
    summary = dict(worlds=len(pool), choices=len(scored), executions=total, anchors=traces,
        samples=traces*28, clocks_hz=dict(physics_r3=240, physics_mujoco=2000, model=60, comparison=20),
        observations=observations(raw, predictions), pairs=pairs,
        overall=[dict(engine=e, mode=m, **rates(rs)) for (e, m), rs in methods.items()],
        types=[dict(engine=e, mode=m, kind=k, **rates(rs))
               for (e, m, k), rs in groups(scored, "engine", "mode", "kind").items()],
        groups=[dict(engine=e, mode=m, group=g, **rates(rs))
                for (e, m, g), rs in groups(scored, "engine", "mode", "group").items()])
    save_rows(folder/"scored.jsonl", scored)
    save(folder/"summary.json", summary)
    print("Trajectories", traces, "shots", total, "scored", len(scored))
    for r in summary["overall"]:
        if r["engine"] == "mujoco":
            print(r["mode"], "MAE cm", 100*r["path_mae"], "hit", r["hit"], "coverage", r["interval_cover"])
    for r in pairs:
        if r["engine"] == "mujoco":
            print(r["reference"], r["path_mae"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    evaluate(args.source, args.folder)
