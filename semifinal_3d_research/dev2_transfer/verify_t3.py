"""Independent T3 audit. Read-only. Uses NumPy and the existing R3 world sampler.

No imports from the calibrator, decision maker or scoring code under test.
Reroute T1 R3 data into the saved trees to check every leaf against purchased
prefixes and physical labels. Recompute T3 forecasts, policies and paired scores.
Does not re-run the neural model, tree fitting or the physics integrators.
"""
import argparse
from hashlib import sha256
import json
from math import fsum, hypot, sqrt
from pathlib import Path
from statistics import fmean

import numpy as np

from .audit import ENGINES, GROUPS, TASKS, evidence, finite, near

HERE = Path(__file__).parent
N = 384
GRID = np.linspace(.6, 5.5, 121)
METHODS = ("raw", "full", "scalar")
CONTROLS = ("analytic", "translate", "bounded")
FIELDS = ("hit", "coverage", "net", "probes", "zero", "hc_coverage", "hc_error",
          "raw_hc_error", "raw_hc_coverage", "fallback")
CAL_FIELDS = ("brier", "hit", "mean_p", "hc_coverage", "hc_error")


def check(condition, desc):
    if not condition:
        raise ValueError(f"T3 audit failed: {desc}")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def checked_set(folder, name, files):
    manifest = data(folder/name)
    check(set(manifest) == set(files), (name, "file set"))
    for entry in files:
        check(sha(folder/entry) == manifest[entry], (name, entry))


def inputs(folder, seed):
    checked_set(folder, "inputs.json", ("design.json", "public.jsonl"))
    d = data(folder/"design.json")
    check(d["seed"] == seed and d["size"] == N and len(set(d["worlds"])) == N, "split")
    # Use only the fixed R3 parameter sampler, no features or outcomes from a model.
    from dev2_model.simulation import split_worlds
    sample = split_worlds(seed=seed, test=N)["test"]
    check([w.key for w in sample] == d["worlds"], ("physical identities", seed))
    public = list(lines(folder/"public.jsonl"))
    check(len(public) == N, "observation count")
    commands = [3.3, 3.3, -sqrt(2*.25*9.81*.5), sqrt(2*.25*9.81*.75)]
    for i, (record, w) in enumerate(zip(public, sample, strict=True)):
        check(record["i"] == i and set(record) == {"i", "tasks", *ENGINES}
              and set(record["tasks"]) == set(TASKS), "public schema")
        offsets = np.random.default_rng([w.seed, 4]).uniform(-.08, .08, 2)
        for k, offset in zip(TASKS, offsets):
            x, tol, _ = TASKS[k]
            expected = dict(task_id="public", mass_kg=1.05, mu_base=.24, deadline_s=1.4,
                            tol_m=tol, wall_m=.9 if k == "wall" else None,
                            goal_cam_m=w.params["bias"]+w.params["scale"]*(x+offset))
            check(record["tasks"][k] == expected, ("public task", i, k))
        for e in ENGINES:
            check(len(record[e]) == 4, ("history length", i, e))
            for n, (h, j) in enumerate(zip(record[e], commands)):
                y = h["y_obs_m"]
                check(finite(y) and h == dict(step_idx=n, impulse_ns=j, sigma_obs_m=.045,
                      y_obs_m=y, wall_m=.55 if n < 2 else None,
                      phase="regular" if n < 2 else "probe"), ("public reading", i, e, n))
    return d, public


def check_sources(source, folder, holdout):
    from dev2_model.simulation import split_worlds
    d, public = inputs(folder, 621905)
    first, train = inputs(source, 621903)
    second, _ = inputs(holdout, 621904)
    check(d["train"] == first["train"] == second["train"], "frozen training manifest")
    keys = set(first["worlds"]+second["worlds"]+d["worlds"])
    check(len(keys) == 3*N, "overlap between batches")
    for seed, size in ((31012, 25), (31013, 61)):
        splits = split_worlds(seed=seed, validation=size)
        for name, ws in splits.items():
            ids = [w.key for w in ws]
            check(keys.isdisjoint(ids), ("V1 overlap", seed, name))
            if seed == 31013:
                check(d["train"]["worlds"][name] == ids, ("V1 split", name))
    for name in ("dev2_model/model.py", "dev2_model/simulation.py", "dev2_model/physics.py",
                 "dev2_transfer/predict.py", "dev2_transfer/cases.py", "dev2_transfer/engine.py"):
        check(sha(HERE.parent/name) == d["files"][name], ("V1 source", name))
    plan = data(folder/"plan.json")
    check(plan == dict(seed=621905, plan=sha(HERE/"T3.md"), training_inputs=sha(source/"inputs.json"),
                       input=sha(folder/"inputs.json")), "T3 plan")
    fit = data(folder/"fit.json")
    expected = dict(train_engine="r3", worlds=N, per_stage=2*N, model=sha(folder/"reliability.npz"),
                    plan=sha(folder/"plan.json"), fit_code=sha(HERE/"calibrate.py"),
                    calibrator=sha(HERE/"calibrator.py"), predictions=sha(source/"residual/complete.json"),
                    source_trials=sha(source/"trials-seal.json"))
    check(all(fit[k] == v for k, v in expected.items()), "calibration inputs")
    seals = data(source/"trials-seal.json")
    check(seals["trials"] == sha(source/"trials.jsonl") and
          seals["predictions"]["residual"] == fit["predictions"], "calibration trials")
    return d, public, first, train


def action(r):
    p = r["probs"]
    check(len(p) == 121 and all(finite(x) and 0 <= x <= 1 for x in p) and
          type(r["idx"]) is int and r["idx"] == p.index(max(p)) and
          near(r["p"], max(p)), "action or argmax")


def predictions(folder):
    path = folder/"residual"
    files = [f"{i:05d}.jsonl" for i in range(0, N, 16)]
    checked_set(path, "complete.json", files+["run.json"])
    run = data(path/"run.json")
    check(run["mode"] == "residual" and run["input_sha"] == sha(folder/"inputs.json")
          and run["code"] == sha(HERE/"predict.py"), "V1 prediction seal")
    out = {}
    for name in files:
        for r in lines(path/name):
            i, e, k, n = key = tuple(r[x] for x in ("i", "engine", "kind", "n"))
            check(key not in out and type(i) is int and int(name[:5]) <= i < int(name[:5])+16
                  and e in ENGINES and k in TASKS and type(n) is int and 0 <= n <= 2, "V1 key")
            action(r)
            d = r["pos"]
            check(all(map(finite, d.values())) and d["p05_m"] <= d["p95_m"] and
                  0 <= d["hit_wall_prob"] <= int(k == "wall") and d["std_m"] >= 0, "position")
            out[key] = r
    check(len(out) == 12*N, "V1 coverage")
    return out


def controls(folder):
    s = data(folder/"shift-seal.json")
    check(s == dict(source=sha(folder/"inputs.json"), plan=sha(HERE/"T3_SHIFT.md"),
                    code=sha(HERE/"shift.py"), choices=sha(folder/"shift.jsonl")), "shift seal")
    out = {}
    for r in lines(folder/"shift.jsonl"):
        i, e, k, mode = key = tuple(r[x] for x in ("i", "engine", "kind", "mode"))
        check(key not in out and type(i) is int and i in range(N) and e in ENGINES
              and k in TASKS and mode in CONTROLS and r["n"] == 2, "shift key")
        action(r)
        check(type(r["fallback"]) is bool and (not r["fallback"] or mode == "bounded"), "fallback")
        out[key] = r
    check(len(out) == 12*N, "shift coverage")
    return out


def public_x(kind, camera, paid, estimates):
    """Independent reconstruction for one prefix; caller must slice before supplying it."""
    check(len(paid) == len(estimates)+1 and len(estimates) in (1, 2, 3), "prefix length")
    u, v, *probe = [step["y_obs_m"] for step in paid]
    mid, bias = (u+v)/2, camera-TASKS[kind][0]
    z = abs(v-u)/hypot(paid[0]["sigma_obs_m"], paid[1]["sigma_obs_m"])
    x = [kind == "wall", camera, bias, abs(bias), mid, z, mid-bias]
    for y in probe:
        x.extend((y, y-mid, y-bias))
    if len(probe) == 2:
        x.extend((probe[1]-probe[0], sum(probe)))
    for r in estimates:
        p, a, pos = r["probs"], r["idx"], r["pos"]
        best = p[a]
        x.extend((best, GRID[a], fsum(p), sum(v >= .5 for v in p), sum(v >= best*.9 for v in p),
                  p[max(0, a-2)], p[min(120, a+2)], pos["mean_m"], pos["std_m"],
                  pos["p95_m"]-pos["p05_m"], pos["hit_wall_prob"]))
    if probe:
        x.extend((abs(estimates[-1]["idx"]-estimates[0]["idx"]),
                  estimates[-1]["p"]-estimates[0]["p"]))
    return x


def reached_leaves(tree, x):
    """Traverse all roots concurrently. Terminal nodes stay put during deeper splits."""
    f, roots = tree["feature"], tree["roots"]
    s = len(f)
    check(x.ndim == 2 and x.shape[1] == int(tree["dimension"]) and np.isfinite(x).all(),
          "forest features")
    check(roots[0] == 0 and (np.diff(roots) > 0).all() and roots[-1] < s and
          np.isfinite(tree["threshold"]).all() and (f < x.shape[1]).all(), "tree data")
    branch = np.flatnonzero(f >= 0)
    limits = np.r_[roots[1:], s][np.searchsorted(roots, branch, side="right")-1]
    for name in ("children_left", "children_right"):
        dest = tree[name][branch]
        check(((branch < dest) & (dest < limits)).all(), "invalid branch")
    loc = np.tile(roots, (len(x), 1))
    obs = np.arange(len(x))[:, None]
    for _ in range(int(np.diff(np.r_[roots, s]).max())):
        split = f[loc]
        if (split < 0).all():
            return loc
        go = x[obs, np.maximum(split, 0)] > tree["threshold"][loc]
        nxt = np.where(go, tree["children_right"][loc], tree["children_left"][loc])
        loc = np.where(split < 0, loc, nxt)
    raise ValueError("Invalid forest depth")


def evaluate_tree(tree, x, labels, min_leaf=12):
    """Check every leaf against the original R3 calibration targets before forecasting."""
    leaf = reached_leaves(tree, np.asarray(x, dtype=np.float32))
    ids = leaf[:len(labels)].ravel()
    values = tree["value"]
    counts = np.bincount(ids, minlength=len(values))
    ends = tree["feature"] < 0
    check((counts[ends] >= min_leaf).all() and len(values) == len(ends)
          and values.shape[1] == labels.shape[1], "leaf occupancy")
    for j in range(labels.shape[1]):
        y = np.repeat(labels[:, j], leaf.shape[1])
        sums = np.bincount(ids, weights=y, minlength=len(values))
        check(np.allclose(sums[ends]/counts[ends], values[ends, j], rtol=0, atol=1e-12),
              "leaf label mismatch")
    return values[leaf[len(labels):]].mean(axis=1), int(ends.sum())


def forecasts(archive, source, train, first, public=None, raw=None):
    earlier = predictions(source)
    samples = evidence(first, lines(source/"trials.jsonl"))
    ref = [(i, "r3", k) for i in range(N) for k in TASKS]
    query = [(i, e, k) for i in range(N) for e in ENGINES for k in TASKS] if raw else []
    labels = np.array([[fmean(samples[key][earlier[key+(n,)]["idx"]][1]) for n in range(3)]
                       for key in ref])
    counts, estimated = 0, {key: [] for key in query}
    with np.load(archive, allow_pickle=False) as bank:
        check(str(bank["version"]) == "residual-risk-t3-v1", "calibration version")
        for n in range(3):
            x = []
            for keys, table, v1 in ((ref, train, earlier), (query, public, raw)):
                for i, e, k in keys:
                    prefix = [v1[i, e, k, j] for j in range(n+1)]
                    x.append(public_x(k, table[i]["tasks"][k]["goal_cam_m"],
                                      table[i][e][:n+2], prefix))
            full = np.asarray(x)
            scalar = [[v1[key+(n,)]["p"]] for keys, v1 in ((ref, earlier), (query, raw))
                      for key in keys]
            results = {}
            for method, matrix in (("full", full), ("scalar", scalar)):
                tag = f"{method}{n}_"
                tree = {k[len(tag):]: bank[k] for k in bank.files if k.startswith(tag)}
                check(len(tree["roots"]) == 256, "tree count")
                values, leaves = evaluate_tree(tree, matrix, labels[:, n:])
                counts += leaves
                results[method] = values
            for j, key in enumerate(query):
                v = raw[key+(n,)]
                estimated[key].append(dict(idx=v["idx"], p=v["p"],
                                           full=results["full"][j].tolist(),
                                           scalar=results["scalar"][j].tolist()))
    return estimated, counts

def expected_policies(prefix, consistent, kind, controls):
    """Derive stop/execute decisions without peeking at later observed prefixes."""
    out = {}

    def include(mode, n, method="raw", take=True):
        row = prefix[n]
        p = row["p"] if method == "raw" else row[method][0]
        out[mode] = dict(mode=mode, n=n, execute=take, p=p, raw_p=row["p"],
                         idx=row["idx"] if take else None)

    for n in range(3):
        include(f"fixed{n}", n)
    for m in METHODS:
        p = prefix[2]["p"] if m == "raw" else prefix[2][m][0]
        include(m+"_half", 2, m, p >= .5)
        include(m+"_high", 2, m, p >= .8)
        include(m+"_consistent", 2, m, p >= .5 and consistent)
    for cap in (1, 2):
        n = cap if kind == "free" else 0
        include(f"task{cap}", n)
        include(f"task_half{cap}", n, take=prefix[n]["p"] >= .5)
        include(f"task_cal{cap}", n, "full", prefix[n]["full"][0] >= .5)
        early = 0
        while early < cap and prefix[early]["p"] < .8:
            early += 1
        include(f"early{cap}", early)
        for policy in ("timed", "selective"):
            for paid in range(cap+1):
                utility = [p-(1-p)-.05*extra for extra, p in
                           enumerate(prefix[paid]["full"][:cap-paid+1])]
                top = max(utility)
                refuse = policy == "selective" and top < 0
                if refuse or top == utility[0]:
                    include(policy+str(cap), paid, "full", not refuse)
                    break
    for name, r in controls.items():
        out[name] = dict(mode=name, n=2, execute=True, p=r["p"], raw_p=r["p"],
                         idx=r["idx"], fallback=r["fallback"])
    return out


def compare_forecasts(entry, expected, prefix):
    check(len(entry["prefix"]) == 3 and len(entry["policies"]) == len(expected), "entry size")
    for got, want in zip(entry["prefix"], prefix):
        check(got["idx"] == want["idx"] and near(got["p"], want["p"]), "prefix selection")
        for method in ("full", "scalar"):
            check(len(got[method]) == len(want[method]) and
                  all(near(x, y) for x, y in zip(got[method], want[method])), "prefix forecast")
    seen = set()
    for got in entry["policies"]:
        name = got["mode"]
        check(name in expected and name not in seen, ("rule", name))
        one = expected[name]
        check(type(got["n"]) is int and type(got["execute"]) is bool and
              ((got["idx"] is None) if not got["execute"] else type(got["idx"]) is int),
              ("decision types", name))
        for field, value in one.items():
            check(near(got[field], value) if field in ("p", "raw_p") else got[field] == value,
                  ("decision", name, field))
        seen.add(name)


def policy_metrics(r, rate):
    """Miss, abstention and a purchased-but-abandoned probe have distinct costs."""
    e, n = r["execute"], r["n"]
    hit = rate if e else 0.
    wrong = int(e)-hit
    return (hit, int(e), hit-wrong-.05*n, n, int(n == 0), int(e and r["p"] >= .8),
            wrong*int(r["p"] >= .8), wrong*int(r["raw_p"] >= .8),
            int(e and r["raw_p"] >= .8), int(r.get("fallback", False)))


def reconstruct(folder, design, public, estimated, shifts):
    shots = evidence(design, lines(folder/"trials.jsonl"))
    rules, inspected, count = {}, set(), 0
    calibration = {(e, n, m): np.full((N, 2, len(CAL_FIELDS)), np.nan)
                   for e in ENGINES for n in range(3) for m in METHODS}
    for f in lines(folder/"forecasts.jsonl"):
        i, e, k = key = f["i"], f["engine"], f["kind"]
        check(key in estimated and key not in inspected, ("forecast", key))
        inspected.add(key)
        j = int(k == "free")
        a, b = public[i][e][:2]
        consistent = abs(a["y_obs_m"]-b["y_obs_m"]) <= 3*hypot(a["sigma_obs_m"], b["sigma_obs_m"])
        check(f["consistent"] is consistent, "consistency rule")
        prefix = estimated[key]
        ctrls = {m: shifts[key+(m,)] for m in CONTROLS}
        policies = expected_policies(prefix, consistent, k, ctrls)
        compare_forecasts(f, policies, prefix)
        planned = {-1, *(r["idx"] for r in prefix), *(v["idx"] for v in ctrls.values())}
        check(set(shots[key]) == planned, ("shot coverage", key))
        count += sum(len(values[1]) for values in shots[key].values())
        for n, pred in enumerate(prefix):
            hits = shots[key][pred["idx"]][1]
            q = fmean(hits)
            for m in METHODS:
                p = pred["p"] if m == "raw" else pred[m][0]
                brier = fmean((y-p)**2 for y in hits)
                calibration[e, n, m][i, j] = brier, q, p, p >= .8, (1-q)*(p >= .8)
        for m, r in policies.items():
            if (e, m) not in rules:
                rules[e, m] = np.full((N, 2, len(FIELDS)), np.nan)
            rate = fmean(shots[key][r["idx"]][1]) if r["execute"] else 0.
            rules[e, m][i, j] = policy_metrics(r, rate)
    check(inspected == set(estimated), "forecast coverage")
    return rules, calibration, count


def multiplicity(n=N):
    rng = np.random.default_rng(70419)
    result = np.zeros((5000, n))
    for group in range(6):
        columns = np.arange(group, n, 6)
        draw = rng.integers(len(columns), size=(5000, len(columns)))
        for j, col in enumerate(columns):
            result[:, col] = (draw == j).sum(axis=1)
    return result


def compare_pair(report, a, b, weights):
    per_world = np.mean(a-b, axis=1)
    ci = np.quantile(weights @ per_world/len(per_world), [.025, .975])
    check(near(report["delta"], per_world.mean()) and len(report["ci95"]) == 2 and
          all(near(x, y) for x, y in zip(report["ci95"], ci)), "paired contrasts")


def check_logs(folder, rules, calibration):
    for name, table, names in (("scored", rules, FIELDS), ("calibration", calibration, CAL_FIELDS)):
        seen = set()
        for row in lines(folder/(name+".jsonl")):
            i, k = row["i"], row["kind"]
            key = ((row["engine"], row["mode"]) if name == "scored" else
                   (row["engine"], row["n"], row["method"]))
            check(key in table and (key, i, k) not in seen and type(i) is int and
                  i in range(N) and k in TASKS and row["group"] == GROUPS[i % 6], ("log", name))
            seen.add((key, i, k))
            cell = table[key][i, int(k == "free")]
            for field, val in zip(names, cell):
                if field == "zero":
                    continue
                if field == "fallback":
                    check(row.get("fallback", False) == bool(val), (name, field))
                    continue
                field = {"probes": "n", "mean_p": "p"}.get(field, field)
                check(near(row[field], val), ("log", name, key, field))
        check(len(seen) == len(table)*N*2, ("log coverage", name))


def aggregates(x, metrics):
    want = dict(zip(metrics, x.mean(axis=0)))
    want["tasks"] = len(x)
    if metrics == FIELDS:
        want["conditional"] = x[:, 0].sum()/x[:, 1].sum() if x[:, 1].sum() else None
        probes = x[:, FIELDS.index("probes")]
        want["p90"] = sorted(probes)[int(np.ceil(.9*len(x)))-1]
        want["fallback"] = x[:, FIELDS.index("fallback")].sum()
    else:
        subset = x[x[:, 2] >= .8]
        want["high_count"] = len(subset)
        want["high_p"] = subset[:, 2].mean() if len(subset) else None
        want["high_hit"] = subset[:, 1].mean() if len(subset) else None
    return want


def compare_summary(summary, rules, calibration):
    check(summary["size"] == N, "report size")
    fields = intervals = 0
    for name, attrs in (("overall", [None]), ("calibration", [None]), ("types", list(TASKS)),
                        ("strata", GROUPS), ("cal_groups", GROUPS)):
        is_cal = name.startswith("cal")
        values, metrics = (calibration, CAL_FIELDS) if is_cal else (rules, FIELDS)
        seen = set()
        for row in summary[name]:
            k = ((row["engine"], row["n"], row["method"]) if is_cal else
                 (row["engine"], row["mode"]))
            part = row.get("kind", row.get("group"))
            check(k in values and part in attrs and (k, part) not in seen, (name, k, part))
            seen.add((k, part))
            x = values[k]
            if part in GROUPS:
                x = x[GROUPS.index(part)::6]
            elif part in TASKS:
                x = x[:, int(part == "free")]
            x = x.reshape(-1, len(metrics))
            want = aggregates(x, metrics)
            if not is_cal:
                check(row["hist"] == [int(sum(x[:, 3] == n)) for n in range(3)],
                      ("budget histogram", k))
            for field, value in want.items():
                check(row[field] is None if value is None else near(row[field], value), (k, field))
                fields += 1
        check(len(seen) == len(values)*len(attrs), ("missing summaries", name))
    weights = multiplicity(N)
    todo = {(e, n, m) for e in ENGINES for n in range(3) for m in ("raw", "scalar")}
    for row in summary["brier_pairs"]:
        e, n, m = k = row["engine"], row["n"], row["reference"]
        check(k in todo, ("Brier comparison", k))
        todo.remove(k)
        compare_pair(row["brier"], calibration[e, n, "full"][:, :, 0],
                     calibration[k][:, :, 0], weights)
        intervals += 1
    check(not todo, "missing Brier contrasts")
    seen = set()
    for row in summary["pairs"]:
        e, a, b = k = row["engine"], row["a"], row["b"]
        check(k not in seen and (e, a) in rules and (e, b) in rules, ("policy pair", k))
        seen.add(k)
        for name in ("net", "hit", "probes", "coverage", "hc_error"):
            j = FIELDS.index(name)
            compare_pair(row[name], rules[e, a][:, :, j], rules[e, b][:, :, j], weights)
            intervals += 1
    for e in ENGINES:
        for a, b in (("fixed2", "translate"), ("translate", "analytic"), ("full_half", "raw_half")):
            check((e, a, b) in seen, ("missing comparison", e, a, b))
    return fields, intervals


def verify(source, folder, holdout=None, fit_only=False):
    design, public, first, train = check_sources(source, folder, holdout or folder.parent/"holdout-worlds")
    shifts = controls(folder)
    raw = None
    if not fit_only:
        checked_set(folder, "forecast-seal.json",
                    ("fit.json", "inputs.json", "residual/complete.json", "shift-seal.json", "forecasts.jsonl"))
        seal = data(folder/"trials-seal.json")
        check(seal["forecasts"] == sha(folder/"forecast-seal.json") and
              seal["trials"] == sha(folder/"trials.jsonl") and
              seal["code"] == sha(HERE/"t3_score.py"), "T3 execution seal")
        run = data(folder/"residual/run.json")
        check(data(source/"residual/run.json")["weights"] == run["weights"], "changed V1 weights")
        raw = predictions(folder)
    estimated, leaves = forecasts(folder/"reliability.npz", source, train, first, public, raw)
    counts = dict(disjoint_worlds=3*N, calibration_tasks=2*N, controls=len(shifts),
                  trees=256*6, verified_leaves=leaves)
    if not fit_only:
        rules, cal, runs = reconstruct(folder, design, public, estimated, shifts)
        check_logs(folder, rules, cal)
        report = data(folder/"summary.json")
        check(report["shots"] == runs and report["forecast_tasks"] == len(estimated)
              and report["choices"] == len(rules)*2*N, "execution counts")
        fields, intervals = compare_summary(report, rules, cal)
        counts.update(worlds=N, prefixes=3*len(estimated), decisions=len(rules)*2*N,
                      simulations=runs, fields=fields, intervals=intervals)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.folder, args.holdout, args.fit_only)))
