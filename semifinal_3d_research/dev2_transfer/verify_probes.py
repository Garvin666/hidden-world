"""Audit paired T2a logs and independently resample the principal comparisons."""
import argparse
from pathlib import Path
import json
import math

import numpy as np
from .audit import check, near, ENGINES, GROUPS, TASKS
from .cases import digest, read_rows

STRATEGIES = ("target", "regular", "reverse", "zero", "fixed2", "random2", "entropy2",
              "fixed_stop", "voi1", "voi2")


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def bootstrap(weights, a, b):
    # Equal-weight worlds, two tasks per world, explicit bootstrap multiplicities.
    delta = np.mean(a-b, axis=1)
    samples = weights @ delta/len(delta)
    return float(delta.mean()), np.quantile(samples, [.025, .975])


def check_probes(source, folder):
    design = load(source/"design.json")
    n = design["size"]
    seal = load(folder/"choices-seal.json")
    trials_seal = load(folder/"trials-seal.json")
    root = Path(__file__).parent
    inputs = load(source/"inputs.json")
    for name in ("design.json", "public.jsonl"):
        check(digest(source/name) == inputs[name], ("changed input", name))
    for name in ("engine.py", "cases.py"):
        check(digest(root/name) == design["files"]["dev2_transfer/"+name], ("environment", name))
    check(digest(folder/"reference.npz") == seal["reference"], "changed training bank")
    library = load(folder/"library.json")
    check(library["sha256"] == seal["reference"] and library["code"] == digest(root/"bank.py")
          and library["design"] == digest(root/"PROBES.md"), "bank metadata")
    with np.load(folder/"reference.npz", allow_pickle=False) as archive:
        keys = archive["keys"].tolist()
        check(keys == design["train"]["worlds"]["train"] and
              set(keys).isdisjoint(design["worlds"]), "training or test overlap")
    for name in ("PROBES-A.md", "probes.py", "probe_decisions.py"):
        check(digest(root/name) == seal["files"][name], ("changed policy", name))
    check(digest(root/"probe_inputs.py") == seal["inputs"]["code"], "probe input code")
    check(load(folder/"probe-inputs.json") == seal["inputs"], "probe input manifest")
    check(seal["inputs"]["source"] == digest(source/"inputs.json"), "source")
    check(seal["inputs"]["private"] == digest(folder/"private.jsonl"), "observations")
    check(seal["decisions"] == digest(folder/"choices.jsonl"), "purchases")
    check(trials_seal["decisions"] == digest(folder/"choices-seal.json"), "seal")
    check(trials_seal["trials"] == digest(folder/"trials.jsonl"), "trials")
    if (folder/"lock.json").exists():
        lock = load(folder/"lock.json")
        check(lock["worlds"] == design["worlds"] and lock["seed"] == design["seed"] and
              lock["plan"] == digest(root/"HOLDOUT.md") and
              lock["files"] == seal["files"] and lock["reference"] == seal["reference"],
              "confirmation lock")
    acquired = list(read_rows(folder/"private.jsonl"))
    public = list(read_rows(source/"public.jsonl"))
    check(len(public) == len(acquired) == n, "number of worlds")
    goals = {}
    for i in range(n):
        check(public[i]["i"] == acquired[i]["i"] == i, "world order")
        seed = int(np.random.SeedSequence([design["seed"], 3, i]).generate_state(1, np.uint64)[0])
        shifts = np.random.default_rng([seed, 4]).uniform(-.08, .08, 2)
        for k, shift in zip(TASKS, shifts):
            goals[i, k] = TASKS[k][0]+shift
        for e in ENGINES:
            for slot, p in enumerate((1, 4)):
                check(near(public[i][e][slot+2]["y_obs_m"], acquired[i][e][slot][p]), "paired sensors")
    hits, shots = {}, 0
    for row in read_rows(folder/"trials.jsonl"):
        i, e, k = row["i"], row["engine"], row["kind"]
        goal, tol = goals[i, k], TASKS[k][1]
        check(row["group"] == GROUPS[i%6] and near(row["goal"], goal) and near(row["tol"], tol),
              "mismatched task")
        for s in row["trials"]:
            key = i, e, k, s["idx"]
            xs, contact = s["x"], s["contact"]
            check(key not in hits and len(xs) == len(contact) == (32 if i%6 in (2, 5) else 1)
                  and near(s["j"], .6+4.9*s["idx"]/120) and (k == "wall" or not any(contact))
                  and all(map(math.isfinite, xs)) and all(type(c) is bool for c in contact), key)
            hits[key] = sum(abs(x-goal) <= tol and (c or k == "free")
                            for x, c in zip(xs, contact))/len(xs)
            shots += len(xs)
    values = {(e, s): np.full((n, 2, 6), np.nan) for e in ENGINES for s in STRATEGIES}
    used = set()
    for row in read_rows(folder/"choices.jsonl"):
        i, e, k, m = row["i"], row["engine"], row["kind"], row["mode"]
        j = int(k == "free")
        cell = values[e, m][i, j]
        check(np.isnan(cell).all(), "duplicate")
        seq = [s["probe"] for s in row["steps"]]
        count = len(seq)
        check(row["n"] == count == len(set(seq)) and count <= 2 and
              near(row["j"], .6+4.9*row["idx"]/120), "budget or command")
        for slot, step in enumerate(row["steps"]):
            check(0 <= step["probe"] < 5 and
                  near(step["y"], acquired[i][e][slot][step["probe"]]), "unpaid observation")
        if m in ("voi1", "voi2", "fixed_stop"):
            check(count <= (1 if m == "voi1" else 2) and all(s["net_gain"] > 0 for s in row["steps"]),
                  "probe did not justify cost")
            if count < (1 if m == "voi1" else 2):
                check(row["declined_gain"] <= 0, "missed profitable probe")
        key = i, e, k, row["idx"]
        used.add(key)
        hit, p = hits[key], row["p"]
        check(0 <= p <= 1, "predicted probability")
        cell[:] = [hit, count, hit-(1-hit)-.05*count, count == 0, p >= .8, (p >= .8)*(1-hit)]
    check(used == set(hits), "unpaired actions")
    report = load(folder/"summary.json")
    metrics = ("hit", "probes", "net", "zero", "hc_coverage", "hc_error")
    seen = set()
    for line in report["overall"]:
        key = line["engine"], line["mode"]
        check(key not in seen, "duplicate summary row")
        seen.add(key)
        for field, value in zip(metrics, values[key].mean(axis=(0, 1))):
            check(near(line[field], value), (key, field))
    check(seen == set(values), "missing rule")
    rng = np.random.default_rng(70419)
    counts = np.zeros((5000, n))
    for group in range(6):
        block = np.arange(group, n, 6)
        selected = rng.integers(len(block), size=(5000, len(block)))
        for offset, idx in enumerate(block):
            counts[:, idx] = (selected == offset).sum(axis=1)
    expected = {(e, m) for e in ENGINES for m in STRATEGIES if m != "voi2"}
    for row in report["voi2_comparisons"]:
        e, baseline = row["engine"], row["reference"]
        expected.remove((e, baseline))
        for j, field in enumerate(metrics[:3]):
            avg, ci = bootstrap(counts, values[e, "voi2"][:, :, j], values[e, baseline][:, :, j])
            check(near(row[field]["delta"], avg) and
                  np.allclose(row[field]["ci95"], ci, atol=1e-10, rtol=0), ("pair", e, baseline, field))
    check(not expected, "missing comparison")
    # Check every derived row used for secondary analyses against the raw shots and choices.
    seen = set()
    for r in read_rows(folder/"scored.jsonl"):
        k = (r["engine"], r["mode"], r["i"], r["kind"])
        cell = values[k[0], k[1]][k[2], int(k[3] == "free")]
        check(k not in seen and k[3] in TASKS and near(r["hit"], cell[0]) and
              near(r["n"], cell[1]) and near(r["net"], cell[2]), ("scored", k))
        seen.add(k)
    check(len(seen) == len(values)*n*2, "scored coverage")
    cost = {"reverse": 1, "zero": 1, "fixed2": 2, "random2": 2, "entropy2": 2}
    expected = {(e, b) for e in ENGINES for b in cost}
    for row in load(folder/"matched.json"):
        e, b = row["engine"], row["baseline"]
        expected.remove((e, b))
        active = values[e, "voi2"].mean(axis=1)
        none = values[e, "regular"][:, :, 0].mean(axis=1)
        alt = values[e, b][:, :, 0].mean(axis=1)
        check(row["cost"] == cost[b] and (values[e, b][:, :, 1] == cost[b]).all(), "cost")
        est = row["estimate"]
        ratio = active[:, 1].mean()/cost[b]
        if ratio > 1:
            check(est is None, "impossible matched budget")
            continue
        baseline = (1-ratio)*none.mean()+ratio*alt.mean()
        check(near(est["active_hit"], active[:, 0].mean()) and near(est["use_probability"], ratio)
              and near(est["expected_hit"], baseline) and
              near(est["delta"], active[:, 0].mean()-baseline), ("matched", e, b))
        fraction = counts @ active[:, 1]/(n*cost[b])
        draws = (counts @ active[:, 0] - (1-fraction)*(counts @ none) - fraction*(counts @ alt))/n
        if np.max(fraction) <= 1:
            check(np.allclose(est["ci95"], np.quantile(draws, [.025, .975]),
                              atol=1e-10, rtol=0), ("matched interval", e, b))
        else:
            check(est["ci95"] is None, "unsupported interval")
    check(not expected, "missing matched contrast")
    return dict(worlds=n, simulations=shots, decisions=n*4*len(STRATEGIES),
                fields=len(values)*len(metrics), intervals=len(report["voi2_comparisons"])*3,
                matched=len(cost)*len(ENGINES),
                reference=seal["reference"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    print(json.dumps(check_probes(args.source, args.folder)))
