"""Read-only T4 audit. Recompute trajectories, outcomes and intervals without the scorer."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

ENGINES = ("r3", "mujoco")
METHODS = ("neural", "likelihood", "target", "analytic")
TASKS = {"wall": (.46, .085, 3.2), "free": (.60, .06, 1.7)}
GROUPS = ("P1_friction", "P2_cam_shift", "P3_compound", "P4_cancel_tilt",
          "P5_wall_wear", "P6_extreme")
KEY = ("i", "engine", "kind", "mode")
FIELDS = ("path_mae", "path_cover", "path_mean_std", "mae", "interval_cover", "interval_width",
          "p", "hit", "brier", "hc_error", "hc_coverage", "net")
CONTRASTS = ("path_mae", "mae", "hit", "brier")
CLOCKS = dict(physics_r3=240, physics_mujoco=2000, model=60, comparison=20)
HERE = Path(__file__).resolve().parent


def require(ok, where):
    if not ok:
        raise ValueError(f"T4 audit failed: {where}")


def near(actual, expected):
    return type(actual) in (int, float) and abs(actual-expected) <= 1e-10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def seal(path, **files):
    expected = {name: digest(file) for name, file in files.items()}
    require(read(path) == expected, path.name)


def check_inputs(source, folder):
    """Reconcile the split manifests and verify the deployed arrays, using no pickle."""
    designs = []
    for seed, path in enumerate((source.parent/"T1-main", source.parent/"holdout-worlds",
                                 source.parent/"T3", source), 621903):
        design = read(path/"design.json")
        inputs = read(path/"inputs.json")
        require(inputs["design.json"] == digest(path/"design.json"), path.name)
        require(design["seed"] == seed and design["size"] == len(design["worlds"]) == 384,
                ("split", path.name))
        for name in ("contracts/interface_v1.py", "dev2_model/physics.py", "dev2_model/simulation.py",
                     "dev2_transfer/cases.py", "dev2_transfer/engine.py"):
            require(design["files"][name] == digest(HERE.parent/name), ("changed source", name))
        designs.append(design)
    d = designs[-1]
    require(all(item["train"] == d["train"] for item in designs), "training split changed")
    training = d["train"]["worlds"]
    require({k: len(v) for k, v in training.items()} ==
            dict(train=512, validation=61, calibration=24, test=24), "V1 sizes")
    keys = [k for subset in training.values() for k in subset]
    keys.extend(k for item in designs for k in item["worlds"])
    require(len(set(keys)) == len(keys), "overlapping worlds")
    seal(source/"inputs.json", **{k: source/k for k in ("design.json", "public.jsonl")})
    for directory, name in (("semifinal_bench", "benchmark_multifactor.py"),
                            ("semifinal_bench_r3", "benchmark_r3.py")):
        require(d["train"]["sources"][name] == digest(HERE.parent/"world3d_02"/directory/name),
                ("training simulator", name))
    for name in ("execute.py", "rollout_model.py", "train_rollout.py"):
        require(d["files"]["dev2_transfer/"+name] == digest(HERE/name), ("changed source", name))
    plan = read(folder/"train-plan.json")
    info = read(folder/"model.json")
    bank = source.parent/"T2"/"reference.npz"
    for k, path in (("plan", HERE/"T4.md"), ("train", HERE/"train_rollout.py"),
                    ("runtime", HERE/"rollout_model.py"), ("ref", bank)):
        require(plan[k] == digest(path), ("training inputs", k))
    require((plan["seed"], plan["epochs"], plan["histories"]) == (82137, 32, 512*256),
            "training settings")
    require(info["model"] == digest(folder/"model.npz") and
            info["plan"] == digest(folder/"train-plan.json"), "model digest")
    with np.load(bank, allow_pickle=False) as ref, np.load(folder/"model.npz", allow_pickle=False) as model:
        require(ref["keys"].tolist() == training["train"], "reference order")
        for k in ("bias", "scale", "sigma", "bad", "camera", "x", "touch"):
            require(np.array_equal(ref[k], model[k]), ("reference array", k))
        require(model["x"].shape == model["touch"].shape == (512, 2, 121, 9) and
                model["camera"].shape == (512, 6, 9), "reference shapes")
        count = 0
        for j, (inp, out) in enumerate(((19, 192), (192, 192), (192, 256), (256, 512))):
            w, b = model[f"w{j}"], model[f"b{j}"]
            require(w.shape == (out, inp) and b.shape == (out,) and
                    np.isfinite(w).all() and np.isfinite(b).all(), ("neural layer", j))
            count += w.size + b.size
        require(count == info["weights"], "weight count")
    return d


def goals_for(seed, i):
    # Independently recover the physical goal, without looking at the camera.
    s = int(np.random.SeedSequence([seed, 3, i]).generate_state(1, dtype=np.uint64)[0])
    offsets = np.random.default_rng([s, 4]).uniform(-.08, .08, 2)
    return {kind: TASKS[kind][0]+float(offset) for kind, offset in zip(TASKS, offsets)}


def check_dist(dist):
    keys = ("p05_m", "mean_m", "p95_m", "std_m", "hit_wall_prob")
    require(all(type(dist[k]) in (int, float) and math.isfinite(dist[k]) for k in keys)
            and dist["p95_m"] >= dist["p05_m"] and dist["std_m"] >= 0
            and 0 <= dist["hit_wall_prob"] <= 1, "invalid distribution")


def match_path(item, traces):
    """Recover the aligned frames by clock time, never by averaging interpolated positions."""
    end, path = item["end"], item["trajectory"]
    check_dist(end)
    times, xs, sd = [np.asarray(path[k], dtype=float) for k in ("times_s", "x_mean_m", "x_std_m")]
    require(times.shape == xs.shape == sd.shape == (85,) and np.isfinite([times, xs, sd]).all()
            and np.allclose(times*60, np.arange(85), atol=1e-12, rtol=0)
            and xs[0] == sd[0] == 0 and min(sd) >= 0, "prediction frames")
    require(near(end["mean_m"], xs[-1]) and near(end["std_m"], sd[-1])
            and near(path["hit_wall_prob"], end["hit_wall_prob"]), "trajectory endpoint")
    indices = np.argmin(abs(times[:, None]-np.arange(1, 29)/20), axis=0)
    require(np.allclose(times[indices]*20, np.arange(1, 29), atol=1e-12, rtol=0),
            "comparison clock")
    errors = abs(traces-xs[indices])
    q = traces[:, -1]
    return dict(path_mae=fmean(np.mean(errors, axis=1)),
                path_cover=float(np.count_nonzero(errors <= sd[indices]+1e-12)/errors.size),
                path_mean_std=fmean(sd[indices]), mae=fmean(abs(q-end["mean_m"])),
                interval_cover=fmean((q >= end["p05_m"]) & (q <= end["p95_m"])),
                interval_width=end["p95_m"]-end["p05_m"])


def score_task(trial, decisions, goal):
    i, k = trial["i"], trial["kind"]
    group = GROUPS[i % len(GROUPS)]
    _, tol, anchor = TASKS[k]
    require(trial["group"] == group and near(trial["goal"], goal) and near(trial["tol"], tol),
            ("physical task", i, k))
    n = 32 if i % 6 in (2, 5) else 1
    paths = np.asarray(trial["trajectories"])
    require(paths.shape == (n, 28) and paths.dtype.kind in "fiu" and np.isfinite(paths).all(),
            ("physical path", i, k))
    shots = {}
    for shot in trial["trials"]:
        a, x, contact = shot["idx"], shot["x"], shot["contact"]
        require(type(a) is int and -1 <= a <= 120 and a not in shots and
                near(shot["j"], anchor if a == -1 else .60 + a*4.9/120), ("impulse", i, k, a))
        require(len(x) == len(contact) == n and
                all(type(v) in (int, float) and math.isfinite(v) for v in x) and
                all(type(t) is bool for t in contact) and (k == "wall" or not any(contact)),
                ("execution", i, k, a))
        if a == -1:
            require(np.array_equal(x, paths[:, -1]), ("actual endpoint", i, k))
        shots[a] = sum(abs(pos-goal) <= tol and (k == "free" or touched)
                       for pos, touched in zip(x, contact))/n
    require(set(shots) == {-1, *(r["idx"] for r in decisions)}, ("action coverage", i, k))
    require(len(decisions) == 4 and {r["mode"] for r in decisions} == set(METHODS), "methods")
    scored = []
    for item in decisions:
        a, p, ps = item["idx"], item["p"], item["probs"]
        require(len(ps) == 121 and all(type(v) in (int, float) and 0 <= v <= 1 for v in ps)
                and type(a) is int and a == ps.index(max(ps)) and p == ps[a]
                and near(item["anchor"], anchor), ("argmax", i, k, item["mode"]))
        require(type(item["fallback"]) is bool and (k == "wall" or item["end"]["hit_wall_prob"] == 0),
                ("fallback or contact", i, k))
        hit = shots[a]
        scored.append(dict(i=i, engine=trial["engine"], kind=k, group=group, mode=item["mode"],
                           fallback=item["fallback"], idx=a, p=p, hit=hit,
                           brier=(p-hit)**2+hit*(1-hit), hc_coverage=int(p >= .8),
                           hc_error=(1-hit)*int(p >= .8), net=hit-(1-hit)-2*.05,
                           **match_path(item, paths)))
    return scored, n*len(shots), n


def rebuild(public, predictions, trials, n, seed):
    data = list(public)
    require([r["i"] for r in data] == list(range(n)), "public order")
    for row in data:
        for k in TASKS:
            task = row["tasks"][k]
            require((task["mass_kg"], task["mu_base"], task["tol_m"], task["deadline_s"],
                     task["wall_m"]) == (1.05, .24, TASKS[k][1], 1.4, .9 if k == "wall" else None)
                    and math.isfinite(task["goal_cam_m"]), ("public task", row["i"], k))
        for e in ENGINES:
            h = row[e]
            require(len(h) == 4 and [s["phase"] for s in h] == ["regular"]*2+["probe"]*2 and
                    [s["wall_m"] for s in h] == [.55, .55, None, None] and
                    [s["step_idx"] for s in h] == list(range(4)) and
                    all(math.isfinite(s["y_obs_m"]) and s["sigma_obs_m"] == .045 for s in h) and
                    all(near(s["impulse_ns"], j) for s, j in zip(h, (3.3, 3.3, -math.sqrt(2.4525),
                                                                      math.sqrt(3.67875)))),
                    ("history", row["i"], e))
    actions, probes = {}, []
    for row in predictions:
        i, e = row["i"], row["engine"]
        require(type(i) is int and 0 <= i < n and e in ENGINES and
                set(row["upcoming"]) == set(METHODS) and set(row["actions"]) == set(TASKS),
                "prediction key")
        for kind in TASKS:
            key = i, e, kind
            require(key not in actions, ("duplicate", key))
            actions[key] = row["actions"][kind]
        for m, distributions in row["upcoming"].items():
            require(len(distributions) == 2, "probe count")
            for j, dist in enumerate(distributions):
                check_dist(dist)
                y = data[i][e][2+j]["y_obs_m"]
                probes.append(dict(engine=e, mode=m, n=j, mae=abs(y-dist["mean_m"]),
                                   width=dist["p95_m"]-dist["p05_m"],
                                   coverage=int(dist["p05_m"] <= y <= dist["p95_m"])))
    require(len(actions) == n*4, "prediction coverage")
    scored = []
    shots = anchors = 0
    goals = [goals_for(seed, i) for i in range(n)]
    for trial in trials:
        i, e, k = key = trial["i"], trial["engine"], trial["kind"]
        require(type(i) is int and key in actions, ("invalid or duplicate evidence", key))
        part, total, paths = score_task(trial, actions.pop(key), goals[i][k])
        scored.extend(part)
        shots += total
        anchors += paths
    require(not actions, "missing trials")
    return scored, probes, shots, anchors


def index(records, keys):
    result = {}
    for r in records:
        key = tuple(r[k] for k in keys)
        require(key not in result, ("duplicate key", key))
        result[key] = r
    return result


def compare_ledger(rebuilt, published):
    expected = index(rebuilt, KEY)
    observed = index(published, KEY)
    require(expected.keys() == observed.keys(), "ledger coverage")
    for k, row in expected.items():
        other = observed[k]
        require(set(other) == set(row), ("ledger fields", k))
        for field, value in row.items():
            require(near(other[field], value) if field in FIELDS else
                    type(other[field]) is type(value) and other[field] == value, (k, field))
    return observed


def compare_table(records, published, keys, sensor=False):
    by = defaultdict(list)
    for r in records:
        by[tuple(r[k] for k in keys)].append(r)
    check = index(published, keys)
    require(by.keys() == check.keys(), ("summary coverage", keys))
    count = 0
    for tag, sample in by.items():
        expected = {"observations" if sensor else "tasks": len(sample)}
        if not sensor:
            expected["fallback"] = sum(row["fallback"] for row in sample)
        for field in (("mae", "coverage", "width") if sensor else FIELDS):
            expected[field] = fmean(row[field] for row in sample)
        for field, value in expected.items():
            require(near(check[tag][field], value), ("summary", tag, field))
            count += 1
    return count


def multiplicities(n, draws=5000):
    """Create world counts instead of evaluating means of resampled row arrays."""
    require(n > 0 and n % 6 == 0, "unequal strata")
    rng = np.random.default_rng(70419)
    count = np.zeros((draws, n))
    for j in range(6):
        picks = rng.integers(n//6, size=(draws, n//6))
        np.add.at(count, (np.arange(draws)[:, None], j+6*picks), 1)
    return count


def compare_intervals(scored, ledger, pairs, size):
    published = index(pairs, ("engine", "reference"))
    expect = {(e, m) for e in ENGINES for m in METHODS[1:]}
    require(published.keys() == expect, "paired comparisons")
    actual = index(scored, KEY)
    counts = multiplicities(size)
    verified = 0
    for (engine, ref), row in published.items():
        def paired(source):
            return np.asarray([[[source[i, engine, kind, "neural"][name]-
                                 source[i, engine, kind, ref][name] for name in CONTRASTS]
                                for kind in TASKS] for i in range(size)]).mean(axis=1)
        diff = paired(actual)
        # Count exact ties using the validated unrounded ledger. Independent reductions
        # of identical rates can otherwise introduce last-bit differences.
        exact = paired(ledger)
        bands = np.percentile((counts @ diff)/size, [2.5, 97.5], axis=0)
        for j, name in enumerate(CONTRASTS):
            result = row[name]
            require(near(result["delta"], diff[:, j].mean()) and result["worlds"] == size and
                    result["improved"] == int(sum(exact[:, j] > 0)) and
                    result["worse"] == int(sum(exact[:, j] < 0)) and
                    len(result["ci95"]) == 2 and
                    all(near(a, b) for a, b in zip(result["ci95"], bands[:, j])),
                    ("paired interval", engine, ref, name))
            verified += 1
    return verified


def verify(source, folder, inputs_only=False):
    d = check_inputs(source, folder)
    if inputs_only:
        return "T4 inputs OK: 1,536 distinct test worlds, V1 disjoint, 512 training references"
    seal(folder/"prediction-seal.json", source=source/"inputs.json", model=folder/"model.json",
         code=HERE/"t4_predict.py", records=folder/"predictions.jsonl")
    seal(folder/"trials-seal.json", predictions=folder/"prediction-seal.json",
         trials=folder/"trials.jsonl", code=HERE/"t4_trials.py")
    n = d["size"]
    scored, probes, total, traces = rebuild(rows(source/"public.jsonl"),
        rows(folder/"predictions.jsonl"), rows(folder/"trials.jsonl"), n, d["seed"])
    ledger = compare_ledger(scored, rows(folder/"scored.jsonl"))
    result = read(folder/"summary.json")
    expected = dict(worlds=n, choices=len(scored), executions=total, anchors=traces,
                    samples=traces*28, clocks_hz=CLOCKS)
    for k, value in expected.items():
        require(result[k] == value, ("population", k))
    fields = compare_table(probes, result["observations"], ("engine", "mode", "n"), sensor=True)
    for key, extra in (("overall", ()), ("groups", ("group",)), ("types", ("kind",))):
        fields += compare_table(scored, result[key], ("engine", "mode")+extra)
    intervals = compare_intervals(scored, ledger, result["pairs"], n)
    return (f"T4 OK: {len(scored)} choices, {total} physical executions, {traces} anchors, "
            f"{traces*28} time points, {fields} summary fields, {intervals} paired intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    print(verify(args.source, args.folder, args.inputs_only))
