"""Fit on T1 R3 only and seal the out-of-sample forecasts before T3 evaluation."""
from argparse import ArgumentParser
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from contracts.interface_v1 import HistoryStep, PredictionDist, TaskSpec
from dev2_model.model import HASHES
from . import calibrator, predict, shift
from .calibrator import ActionEstimate, Reliability, features, policy_step
from .cases import ENGINES, KINDS, digest, load_design, new_worlds, read_rows, save, save_rows
from .metrics import read_trials
from .risk import gates

HERE = Path(__file__).parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_plan(source, folder):
    past, d = map(load_design, (source, folder))
    if (past["seed"] != 621903 or d["seed"] != 621905 or past["train"] != d["train"]
            or not past["size"] == d["size"] == 384 or load(folder/"plan.json") != dict(
                seed=d["seed"], training_inputs=digest(source/"inputs.json"),
                plan=digest(HERE/"T3.md"), input=digest(folder/"inputs.json"))):
        raise ValueError("T3 plans or calibration source changed")
    keys = set(past["worlds"])
    keys.update(w.key for w in new_worlds(621904, 384))
    if len(keys) != 768 or keys.intersection(d["worlds"]) or len(set(d["worlds"])) != 384:
        raise ValueError("T3 split overlap")
    return d


def v1_rows(folder, selected=ENGINES):
    """Return V1 scores and public inputs, with predictions checked before use."""
    size = load_design(folder)["size"]
    path = folder/"residual"
    shards = load(path/"complete.json")
    if set(shards) != {f"{i:05d}.jsonl" for i in range(0, size, 16)} | {"run.json"}:
        raise ValueError("Missing V1 predictions")
    if any(digest(path/k) != v for k, v in shards.items()):
        raise ValueError("Altered V1 predictions")
    run = load(path/"run.json")
    if (run["mode"] != "residual" or run["input_sha"] != digest(folder/"inputs.json")
            or run["weights"] != HASHES or run["code"] != digest(Path(predict.__file__))):
        raise ValueError("Different V1 model")
    queries = defaultdict(dict)
    for k in sorted(shards):
        if k.endswith(".jsonl"):
            for r in read_rows(path/k):
                i, en, kind, n = r["i"], r["engine"], r["kind"], r["n"]
                if en not in selected:
                    continue
                group = queries[i, en, kind]
                est = ActionEstimate(tuple(r["probs"]), PredictionDist(**r["pos"]))
                if n in group or n not in range(3) or r["idx"] != est.index or r["p"] != est.p:
                    raise ValueError("Duplicate or inconsistent prediction")
                group[n] = est
    world = 0
    for row in read_rows(folder/"public.jsonl"):
        if row["i"] != world:
            raise ValueError("World order changed")
        for en in selected:
            for kind in KINDS:
                key = (world, en, kind)
                estimates = queries.pop(key)
                if set(estimates) != set(range(3)):
                    raise ValueError("Missing prediction prefix")
                yield (key, TaskSpec(**row["tasks"][kind]),
                       tuple(HistoryStep(**h) for h in row[en]),
                       tuple(estimates[n] for n in range(3)))
        world += 1
    if queries or world != size:
        raise ValueError("Inconsistent coverage")


def train_records(source):
    trials = read_trials(source)
    records = {n: [] for n in range(3)}
    for key, task, history, estimates in v1_rows(source, ("r3",)):
        labels = [trials[key+(r.index,)]["rate"] for r in estimates]
        for n in range(3):
            records[n].append(dict(
                full=features(task, history[:2+n], estimates[:1+n]),
                scalar=[estimates[n].p], target=labels[n:]))
    return records


def fit(source, folder):
    check_plan(source, folder)
    model = Reliability.train(train_records(source))
    path = folder/"reliability.npz"
    model.save(path)
    save(folder/"fit.json", dict(
        train_engine="r3", worlds=384, per_stage=768, version=version("scikit-learn"),
        model=digest(path), plan=digest(folder/"plan.json"), fit_code=digest(Path(__file__)),
        calibrator=digest(Path(calibrator.__file__)), predictions=digest(source/"residual"/"complete.json"),
        source_trials=digest(source/"trials-seal.json")))
    print("T3 calibration fit on T1 R3 only", path.stat().st_size, "bytes")


def generate(model, folder):
    items = list(v1_rows(folder))
    rows = []
    for (i, e, k), _, h, _ in items:
        valid = gates(1., [vars(s) for s in h[:2]])["half_and_consistent"]
        rows.append(dict(i=i, engine=e, kind=k, consistent=valid, prefix=[]))
    for n in range(3):
        full = [features(t, h[:n+2], q[:n+1]) for _, t, h, q in items]
        ps = [[q[n].p] for _, t, h, q in items]
        adjusted = model.predict(n, full)
        scalar = model.predict(n, ps, "scalar")
        for idx, (_, t, h, q) in enumerate(items):
            rows[idx]["prefix"].append(dict(idx=q[n].index, p=q[n].p,
                full=adjusted[idx].tolist(), scalar=scalar[idx].tolist()))
    return rows


def decide(entry):
    """Only consume a prefix after its probe was charged. Later forecasts are for other policies."""
    prefixes = entry["prefix"]
    def result(name, n, execute, field="p"):
        f = prefixes[n]
        p = f[field] if field == "p" else f[field][0]
        return dict(mode=name, n=n, idx=f["idx"] if execute else None, execute=execute, p=p,
                    raw_p=f["p"])
    for n in range(3):
        yield result("fixed"+str(n), n, True)
    for label, key in (("raw", "p"), ("full", "full"), ("scalar", "scalar")):
        f = prefixes[2]
        p = f["p"] if key == "p" else f[key][0]
        yield result(label+"_half", 2, p >= .5, key)
        yield result(label+"_high", 2, p >= .80, key)
        yield result(label+"_consistent", 2, p >= .5 and entry["consistent"], key)
    for cap in (1, 2):
        suffix = str(cap)
        n = 0 if entry["kind"] == "wall" else cap
        yield result("task"+suffix, n, True)
        yield result("task_half"+suffix, n, prefixes[n]["p"] >= .5)
        yield result("task_cal"+suffix, n, prefixes[n]["full"][0] >= .5, "full")
        early = next(n for n in range(cap+1) if n == cap or prefixes[n]["p"] >= .8)
        yield result("early"+suffix, early, True)
        for label, permit in (("timed", False), ("selective", True)):
            for n in range(cap+1):
                choice = policy_step(prefixes[n]["full"], cap, n, permit)
                if choice != "probe":
                    yield result(label+suffix, n, choice == "execute", "full")
                    break


def read_shift(folder):
    seal = load(folder/"shift-seal.json")
    if seal != dict(source=digest(folder/"inputs.json"), plan=digest(HERE/"T3_SHIFT.md"),
                    code=digest(Path(shift.__file__)), choices=digest(folder/"shift.jsonl")):
        raise ValueError("Changed translation control")
    rows = defaultdict(dict)
    for r in read_rows(folder/"shift.jsonl"):
        k = (r["i"], r["engine"], r["kind"])
        p = r["probs"]
        if (r["mode"] not in shift.MODES or r["mode"] in rows[k] or r["n"] != 2 or
                len(p) != 121 or not all(0 <= q <= 1 for q in p)
                or r["idx"] != int(np.argmax(p)) or r["p"] != max(p)):
            raise ValueError("Invalid translation decision")
        rows[k][r["mode"]] = r
    return rows


def forecast(source, folder):
    check_plan(source, folder)
    fit_meta = load(folder/"fit.json")
    if (fit_meta["plan"] != digest(folder/"plan.json") or
            fit_meta["model"] != digest(folder/"reliability.npz") or
            fit_meta["source_trials"] != digest(source/"trials-seal.json") or
            fit_meta["predictions"] != digest(source/"residual"/"complete.json") or
            fit_meta["calibrator"] != digest(Path(calibrator.__file__)) or
            fit_meta["fit_code"] != digest(Path(__file__))):
        raise ValueError("Calibrator or source changed")
    records = generate(Reliability.load(folder/"reliability.npz"), folder)
    controls = read_shift(folder)
    for t in records:
        key = (t["i"], t["engine"], t["kind"])
        t["policies"] = list(decide(t))
        for name in shift.MODES:
            r = controls[key][name]
            t["policies"].append(dict(mode=name, n=2, idx=r["idx"], execute=True, p=r["p"],
                                      raw_p=r["p"], fallback=r["fallback"]))
        del controls[key]
    if controls:
        raise ValueError("Unexpected analytic evaluation tasks")
    save_rows(folder/"forecasts.jsonl", records)
    save(folder/"forecast-seal.json", {name: digest(folder/name) for name in
        ("fit.json", "inputs.json", "residual/complete.json", "shift-seal.json", "forecasts.jsonl")})
    print("T3 locked", len(records), "tasks", sum(len(t["policies"]) for t in records), "choices")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    (fit if args.fit else forecast)(args.source, args.folder)
