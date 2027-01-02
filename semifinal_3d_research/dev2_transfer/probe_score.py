"""T2a counterfactual replay with an independent execution budget per policy."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from dev2_model.simulation import AXIS
from .cases import ENGINES, KINDS, digest, load_design, new_worlds, read_rows, save, save_rows
from .engine import calibration
from .execute import trial_row
from .metrics import bootstrap_indices, contrast, groups, mean
from .probes import COST, PLAN, POLICIES


def read_choices(folder, source):
    design = load_design(source)
    seal = json.loads((folder/"choices-seal.json").read_text())
    if (digest(folder/"choices.jsonl") != seal["decisions"] or
            digest(folder/"private.jsonl") != seal["inputs"]["private"] or
            digest(source/"inputs.json") != seal["inputs"]["source"]):
        raise ValueError("Different decisions or observations")
    values = list(read_rows(folder/"private.jsonl"))
    expected = {(i, e, k, m) for i in range(design["size"]) for e in ENGINES
                for k in KINDS for m in POLICIES}
    for row in read_rows(folder/"choices.jsonl"):
        i, en, kind, m = key = tuple(row[k] for k in ("i", "engine", "kind", "mode"))
        if key not in expected:
            raise ValueError("Missing or duplicate policy")
        expected.remove(key)
        seq = tuple(s["probe"] for s in row["steps"])
        if (len(seq) != len(set(seq)) or row["n"] != len(seq) or len(seq) > 2 or
                not 0 <= row["p"] <= 1 or row["idx"] not in range(len(AXIS)) or
                row["j"] != AXIS[row["idx"]] or
                (m in PLAN and m != "fixed_stop" and seq != PLAN[m]) or
                (m == "fixed_stop" and seq != PLAN[m][:len(seq)]) or
                (m == "voi1" and len(seq) > 1) or (m in ("random2", "entropy2") and len(seq) != 2)):
            raise ValueError("Invalid choice")
        for slot, step in enumerate(row["steps"]):
            a = step["probe"]
            if a not in range(5) or step["y"] != values[i][en][slot][a]:
                raise ValueError("Observation does not match purchased action")
            if m in ("voi1", "voi2", "fixed_stop") and not step["net_gain"] > 0:
                raise ValueError("Unprofitable probe")
        if row["declined_gain"] is not None and row["declined_gain"] > 0:
            raise ValueError("Profitable probe declined at an early stop")
        yield row
    if expected:
        raise ValueError("Incomplete T2a choices")


def execute(folder, source, workers=3):
    d = load_design(source)
    worlds = new_worlds(d["seed"], d["size"])
    if d["worlds"] != [w.key for w in worlds]:
        raise ValueError("Mismatched worlds")
    chosen = defaultdict(set)
    for r in read_choices(folder, source):
        chosen[(r["i"], r["engine"], r["kind"])].add(r["idx"])
    jobs = [(i, worlds[i], e, k, sorted(ids)) for (i, e, k), ids in chosen.items()]
    calibration()

    def recorded():
        with ThreadPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(trial_row, jobs), 1):
                if i % 128 == 0:
                    print("T2a replay", i, "/", len(jobs), flush=True)
                yield row
    save_rows(folder/"trials.jsonl", recorded())
    save(folder/"trials-seal.json", dict(decisions=digest(folder/"choices-seal.json"),
                                         trials=digest(folder/"trials.jsonl")))


def lookup(folder):
    rows = {}
    for r in read_rows(folder/"trials.jsonl"):
        for item in r["trials"]:
            key = (r["i"], r["engine"], r["kind"], item["idx"])
            if (key in rows or AXIS[item["idx"]] != item["j"] or
                    len(item["x"]) != (32 if r["group"].startswith(("P3_", "P6_")) else 1)
                    or not np.isfinite(item["x"]).all() or
                    any(type(c) is not bool for c in item["contact"])):
                raise ValueError("Bad trial")
            hits = [int(abs(x-r["goal"]) <= r["tol"] and (c or r["kind"] == "free"))
                    for x, c in zip(item["x"], item["contact"], strict=True)]
            rows[key] = (mean(hits), r["group"])
    return rows


def summarize(rows):
    count = len(rows)
    high = [r for r in rows if r["p"] >= .80]
    seq = Counter(",".join(str(step["probe"]) for step in r["steps"]) or "-" for r in rows)
    return dict(tasks=count, hit=mean([r["hit"] for r in rows]), net=mean([r["net"] for r in rows]),
                probes=mean([r["n"] for r in rows]), zero=mean([r["n"] == 0 for r in rows]),
                p90=int(np.quantile([r["n"] for r in rows], .90, method="inverted_cdf")),
                hc_coverage=len(high)/count, hc_error=sum(1-r["hit"] for r in high)/count,
                brier=mean([r["hit"]*(1-r["p"])**2+(1-r["hit"])*r["p"]**2 for r in rows]),
                fallback=sum(r["fallback"] for r in rows), paths=seq.most_common())


def evaluate(folder, source):
    seals = json.loads((folder/"trials-seal.json").read_text())
    if (digest(folder/"trials.jsonl") != seals["trials"] or
            digest(folder/"choices-seal.json") != seals["decisions"]):
        raise ValueError("Modified T2a results")
    labels = lookup(folder)
    rows = []
    for d in read_choices(folder, source):
        key = tuple(d[k] for k in ("i", "engine", "kind", "idx"))
        hit, group = labels[key]
        rows.append(dict(**d, hit=hit, group=group, net=2*hit-1-COST*d["n"]))
    tags = {r["i"]: r["group"] for r in rows}
    strata = np.array([tags[i] for i in range(len(tags))])
    indices = bootstrap_indices(strata)
    methods = groups(rows, "engine", "mode")
    overall, comparisons, by_task = [], [], []
    for (e, m), sample in methods.items():
        overall.append(dict(engine=e, mode=m, **summarize(sample)))
        for k in KINDS:
            by_task.append(dict(engine=e, mode=m, kind=k,
                                **summarize([r for r in sample if r["kind"] == k])))
        if m != "voi2":
            a = methods[e, "voi2"]
            supported = [(x, y) for x, y in zip(a, sample, strict=True) if not x["fallback"]]
            comparisons.append(dict(engine=e, reference=m,
                hit=contrast(a, sample, indices), net=contrast(a, sample, indices, "net"),
                probes=contrast(a, sample, indices, "n"),
                supported_tasks=len(supported),
                supported_hit_delta=mean([x["hit"]-y["hit"] for x, y in supported]),
                supported_net_delta=mean([x["net"]-y["net"] for x, y in supported])))
        print(e, m, round(overall[-1]["hit"], 4), round(overall[-1]["probes"], 3), flush=True)
    save_rows(folder/"scored.jsonl", rows)
    save(folder/"summary.json", dict(size=len(tags), decisions=len(rows), overall=overall,
                                     tasks=by_task, voi2_comparisons=comparisons))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if not a.score_only:
        execute(a.folder, a.source, a.workers)
    evaluate(a.folder, a.source)
