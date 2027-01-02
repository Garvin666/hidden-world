"""T3 execution and scoring. Freeze forecasts and every policy before revealing results."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import calibrator
from .calibrate import check_plan, decide, load, read_shift
from .cases import ENGINES, KINDS, digest, load_design, new_worlds, read_rows, save, save_rows, tasks
from .engine import calibration
from .execute import action, trial_row
from .metrics import bootstrap_indices, contrast, groups, mean
from .shift import MODES as ANALYTIC

PAIRS = (
    ("full_half", "raw_half"), ("full_half", "scalar_half"),
    ("full_half", "fixed2"), ("full_half", "raw_consistent"),
    ("full_high", "raw_high"), ("full_consistent", "full_half"),
    ("raw_consistent", "raw_half"), ("fixed2", "fixed0"), ("fixed2", "fixed1"),
    ("fixed2", "analytic"), ("fixed2", "translate"), ("translate", "analytic"),
    ("fixed2", "bounded"), ("bounded", "translate"),
    ("timed1", "fixed1"), ("timed1", "task1"), ("timed1", "early1"),
    ("selective1", "task_cal1"), ("selective1", "task_half1"),
    ("timed2", "fixed2"), ("timed2", "task2"), ("timed2", "early2"),
    ("selective2", "task_cal2"), ("selective2", "task_half2"),
    ("selective2", "full_half"), ("selective2", "selective1"),
    ("selective2", "timed2"), ("selective2", "raw_consistent"),
)


def sealed(source, folder):
    d = check_plan(source, folder)
    seal = load(folder/"forecast-seal.json")
    if set(seal) != {"fit.json", "inputs.json", "residual/complete.json", "shift-seal.json",
                     "forecasts.jsonl"} or any(digest(folder/k) != v for k, v in seal.items()):
        raise ValueError("Changed T3 forecasts or inputs")
    fm = load(folder/"fit.json")
    if (fm["model"] != digest(folder/"reliability.npz") or
            fm["calibrator"] != digest(Path(calibrator.__file__)) or
            fm["fit_code"] != digest(Path(__file__).with_name("calibrate.py"))):
        raise ValueError("Changed trained model")
    for name in ("engine.py", "cases.py", "execute.py"):
        if d["files"]["dev2_transfer/"+name] != digest(Path(__file__).with_name(name)):
            raise ValueError("Changed simulator")
    controls = read_shift(folder)
    data = {}
    for r in read_rows(folder/"forecasts.jsonl"):
        key = r["i"], r["engine"], r["kind"]
        if (key in data or key not in controls or len(r["prefix"]) != 3 or
                [p for p in r["policies"] if p["mode"] not in ANALYTIC] != list(decide(r))):
            raise ValueError("Mismatched T3 policy or key")
        for n, u in enumerate(r["prefix"]):
            if (not 0 <= u["p"] <= 1 or u["idx"] not in range(121) or
                    any(len(u[k]) != 3-n or not all(0 <= x <= 1 for x in u[k])
                        for k in ("full", "scalar"))):
                raise ValueError("Corrupt forecast")
        by = {p["mode"]: p for p in r["policies"]}
        if len(by) != len(r["policies"]):
            raise ValueError("Duplicated policy")
        for m in ANALYTIC:
            t = controls[key][m]
            if by[m] != dict(mode=m, n=2, p=t["p"], raw_p=t["p"], idx=t["idx"],
                             execute=True, fallback=t["fallback"]):
                raise ValueError("Analytic choice changed")
        data[key] = r
    expected = {(i, e, k) for i in range(d["size"]) for e in ENGINES for k in KINDS}
    if set(data) != expected or set(controls) != expected:
        raise ValueError("T3 coverage mismatch")
    return data


def indices(entry):
    return {-1, *(f["idx"] for f in entry["prefix"]),
            *(p["idx"] for p in entry["policies"] if p["execute"])}


def worlds(folder):
    d = load_design(folder)
    batch = new_worlds(d["seed"], d["size"])
    if [w.key for w in batch] != d["worlds"]:
        raise ValueError("Changed world generator")
    return batch


def execute(source, folder, workers=3):
    data = sealed(source, folder)
    batch = worlds(folder)
    jobs = [(i, batch[i], e, k, sorted(indices(t))) for (i, e, k), t in data.items()]
    calibration()
    def run():
        with ThreadPoolExecutor(workers) as pool:
            for n, record in enumerate(pool.map(trial_row, jobs), 1):
                if n % 128 == 0:
                    print("T3 executions", n, "/", len(jobs), flush=True)
                yield record
    save_rows(folder/"trials.jsonl", run())
    save(folder/"trials-seal.json", dict(forecasts=digest(folder/"forecast-seal.json"),
         trials=digest(folder/"trials.jsonl"), code=digest(Path(__file__))))


def labels(data, folder):
    if load(folder/"trials-seal.json") != dict(forecasts=digest(folder/"forecast-seal.json"),
            trials=digest(folder/"trials.jsonl"), code=digest(Path(__file__))):
        raise ValueError("Changed T3 trials")
    batch = worlds(folder)
    total, result = 0, {}
    for r in read_rows(folder/"trials.jsonl"):
        i, e, k = key = (r["i"], r["engine"], r["kind"])
        w = batch[i]
        task, goal = tasks(w)[k]
        if (key in result or r["group"] != w.group or r["goal"] != goal or
                r["tol"] != task.tol_m or key not in data):
            raise ValueError("Mismatched T3 world")
        m = 32 if w.params["jit"] else 1
        rates = {}
        for shot in r["trials"]:
            a, x, c = shot["idx"], shot["x"], shot["contact"]
            if (a in rates or len(x) != m or len(c) != m or shot["j"] != action(k, a) or
                    not np.isfinite(x).all() or not all(type(v) is bool for v in c)
                    or (k == "free" and any(c))):
                raise ValueError("Invalid T3 evidence")
            total += m
            rates[a] = sum(abs(pos-goal) <= task.tol_m and (k == "free" or touch)
                           for pos, touch in zip(x, c, strict=True))/m
        if set(rates) != indices(data[key]):
            raise ValueError("T3 executed choices differ")
        result[key] = (rates, w.group)
    if set(result) != set(data):
        raise ValueError("Missing T3 trials")
    return result, total


def calibration_row(p, q):
    return dict(p=p, hit=q, brier=q*(1-p)**2+(1-q)*p**2,
                hc_coverage=int(p >= .8), hc_error=(1-q)*(p >= .8))


def decision_row(policy, rates):
    go, idx, p = policy["execute"], policy["idx"], policy["p"]
    if go != (idx is not None):
        raise ValueError("Unexpected execution")
    q = rates[idx] if go else 0.
    net = 2*q-int(go)-.05*policy["n"]
    return dict(**policy, hit=q, net=net, coverage=int(go),
                hc_coverage=int(go and p >= .8), hc_error=(1-q)*(go and p >= .8),
                raw_hc_coverage=int(go and policy["raw_p"] >= .8),
                raw_hc_error=(1-q)*(go and policy["raw_p"] >= .8))


def overall(sample):
    subset = [r for r in sample if r["execute"]]
    cnt = len(sample)
    return dict(tasks=cnt, probes=mean([t["n"] for t in sample]),
                zero=mean([t["n"] == 0 for t in sample]),
                p90=int(np.quantile([t["n"] for t in sample], .9, method="inverted_cdf")),
                hist=[sum(t["n"] == n for t in sample) for n in range(3)],
                conditional=mean([r["hit"] for r in subset]),
                fallback=sum(r.get("fallback", False) for r in sample),
                **{k: mean([r[k] for r in sample]) for k in
                   ("hit", "net", "coverage", "hc_coverage", "hc_error", "raw_hc_coverage",
                    "raw_hc_error")})


def calibrate_metrics(sample):
    high = [r for r in sample if r["p"] >= .8]
    return dict(tasks=len(sample), mean_p=mean([t["p"] for t in sample]), high_count=len(high),
                high_p=mean([t["p"] for t in high]), high_hit=mean([t["hit"] for t in high]),
                **{k: mean([r[k] for r in sample])
                   for k in ("brier", "hit", "hc_coverage", "hc_error")})


def calibration_bins(sample):
    result = []
    for i in range(10):
        selection = [r for r in sample if min(int(r["p"]*10), 9) == i]
        if selection:
            result.append(dict(decile=i, tasks=len(selection), p=mean([r["p"] for r in selection]),
                               hit=mean([r["hit"] for r in selection])))
    return result


def evaluate(source, folder):
    data = sealed(source, folder)
    lookup, shots = labels(data, folder)
    policies, cal = [], []
    tags = {}
    for key, t in data.items():
        i, e, k = key
        rates, g = lookup[key]
        tags[i] = g
        identity = dict(i=i, engine=e, kind=k, group=g)
        for n, u in enumerate(t["prefix"]):
            q = rates[u["idx"]]
            for method, p in (("raw", u["p"]), ("scalar", u["scalar"][0]), ("full", u["full"][0])):
                cal.append(dict(**identity, method=method, n=n, idx=u["idx"],
                                **calibration_row(p, q)))
        for p in t["policies"]:
            policies.append(dict(**identity, **decision_row(p, rates)))
    boot = bootstrap_indices(np.array([tags[i] for i in range(len(tags))]))
    cs = groups(cal, "engine", "n", "method")
    bs = groups(policies, "engine", "mode")
    pairs, probability = [], []
    for en in ENGINES:
        for a, b in PAIRS:
            left, right = bs[en, a], bs[en, b]
            pairs.append(dict(engine=en, a=a, b=b, **{
                k: contrast(left, right, boot, "n" if k == "probes" else k)
                for k in ("hit", "net", "probes", "coverage", "hc_error")}))
        for n in range(3):
            for ref in ("raw", "scalar"):
                probability.append(dict(engine=en, n=n, reference=ref,
                    brier=contrast(cs[en, n, "full"], cs[en, n, ref], boot, "brier")))
    summary = dict(
        size=len(tags), forecast_tasks=len(data), shots=shots, choices=len(policies),
        calibration=[dict(engine=e, n=n, method=m, bins=calibration_bins(rs), **calibrate_metrics(rs))
                     for (e, n, m), rs in cs.items()],
        cal_groups=[dict(engine=e, n=n, method=m, group=g, **calibrate_metrics(rs))
                    for (e, n, m, g), rs in groups(cal, "engine", "n", "method", "group").items()],
        overall=[dict(engine=e, mode=m, **overall(rs)) for (e, m), rs in bs.items()],
        types=[dict(engine=e, mode=m, kind=k, **overall(rs))
               for (e, m, k), rs in groups(policies, "engine", "mode", "kind").items()],
        strata=[dict(engine=e, mode=m, group=g, **overall(rs))
                for (e, m, g), rs in groups(policies, "engine", "mode", "group").items()],
        pairs=pairs, brier_pairs=probability)
    save_rows(folder/"scored.jsonl", policies)
    save_rows(folder/"calibration.jsonl", cal)
    save(folder/"summary.json", summary)
    print("Independent T3 worlds", len(tags), "shots", shots, "choices", len(policies))
    for r in summary["brier_pairs"]:
        if r["n"] == 2 and r["engine"] == "mujoco":
            print(r)
    for r in pairs:
        if r["engine"] == "mujoco" and (r["a"], r["b"]) in (
                ("fixed2", "translate"), ("full_half", "raw_half"), ("selective2", "full_half")):
            print(r["a"], r["b"], r["net"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        execute(args.source, args.folder, args.workers)
    evaluate(args.source, args.folder)
