"""Compute paired, equal-world estimates from the sealed decisions and shots."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .cases import ENGINES, KINDS, METHODS, digest, load_design, read_rows, save, save_rows
from .execute import action, decisions

DRAWS, BOOT_SEED = 5000, 70419


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def read_trials(folder, name="trials"):
    rows = {}
    seal = json.loads((folder/f"{name}-seal.json").read_text())
    if (digest(folder/f"{name}.jsonl") != seal["trials"] or
            any(digest(folder/m/"complete.json") != seal["predictions"][m] for m in METHODS)):
        raise ValueError("Modified decisions or trials")
    for line in read_rows(folder/f"{name}.jsonl"):
        i, engine, kind = line["i"], line["engine"], line["kind"]
        group = line["group"]
        count = 32 if group.startswith(("P3_", "P6_")) else 1
        for t in line["trials"]:
            key = (i, engine, kind, t["idx"])
            if (key in rows or len(t["x"]) != count or len(t["contact"]) != count or
                    not np.isfinite(t["x"]).all() or any(type(c) is not bool for c in t["contact"])
                    or action(kind, t["idx"]) != t["j"]):
                raise ValueError(f"Invalid trial {key}")
            x = np.asarray(t["x"])
            hit = np.abs(x - line["goal"]) <= line["tol"]
            if kind == "wall":
                hit &= np.asarray(t["contact"])
            elif any(t["contact"]):
                raise ValueError("Impossible contact")
            rows[key] = dict(hit=hit, x=x, rate=float(hit.mean()), group=group,
                             goal=line["goal"], tol=line["tol"])
    return rows


def score(decision, trials):
    i, engine, kind, idx = (decision[k] for k in ("i", "engine", "kind", "idx"))
    shot = trials[i, engine, kind, idx]
    other = trials[i, "mujoco" if engine == "r3" else "r3", kind, idx]
    rate, p = shot["rate"], decision["p"]
    pos = decision["pos"]
    row = dict(**decision, group=shot["group"], goal=shot["goal"], tol=shot["tol"],
               j=action(kind, idx), hit=rate, net=2*rate-1-.05*decision["n"],
               cross_hit=other["rate"], repeat=len(shot["hit"]),
               mean_x=float(shot["x"].mean()), single=float(shot["hit"][0]),
               switched=float(np.mean(shot["hit"] != other["hit"])))
    if p is not None:
        row.update(hc_coverage=int(p >= .8), hc_error=(1-rate)*int(p >= .8),
                   brier=p*p*(1-rate)+(1-p)**2*rate, frequency_mse=(p-rate)**2)
    if pos is not None:
        x = trials[i, engine, kind, -1]["x"]
        row.update(mae=float(np.mean(np.abs(x-pos["mean_m"]))),
                   interval_cover=float(np.mean((pos["p05_m"] <= x) & (x <= pos["p95_m"]))),
                   width=pos["p95_m"]-pos["p05_m"])
    return row


def aggregate(rows):
    values = {k: mean([r[k] for r in rows]) if k in rows[0] else None for k in (
        "hit", "net", "single", "cross_hit", "switched", "hc_coverage", "hc_error",
        "brier", "frequency_mse", "mae", "interval_cover", "width")}
    values["hc_conditional"] = (values["hc_error"]/values["hc_coverage"]
                                if values["hc_coverage"] else None)
    values["mean_p"] = mean([r["p"] for r in rows]) if rows[0]["p"] is not None else None
    return dict(worlds=len({r["i"] for r in rows}), tasks=len(rows),
                executions=sum(r["repeat"] for r in rows), **values)


def groups(rows, *fields):
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in fields)].append(r)
    return buckets


def grouped(rows, *fields):
    return [dict(zip(fields, key), **aggregate(bucket))
            for key, bucket in groups(rows, *fields).items()]


def reliability(rows):
    bins = defaultdict(list)
    for row in rows:
        if row["p"] is not None:
            bins[min(9, int(row["p"]*10))].append(row)
    return [dict(decile=k, count=len(items), p=mean([r["p"] for r in items]),
                 hit=mean([r["hit"] for r in items])) for k, items in sorted(bins.items())]


def bootstrap_indices(strata, draws=DRAWS):
    rng = np.random.default_rng(BOOT_SEED)
    return np.concatenate([rng.choice(np.flatnonzero(strata == k),
                                      (draws, int(np.sum(strata == k))), replace=True)
                           for k in np.unique(strata)], axis=1)


def contrast(a, b, indices, field="hit"):
    def vector(rows):
        return {(r["i"], r["kind"]): r[field] for r in rows}
    left, right = vector(a), vector(b)
    if len(left) != len(a) or len(right) != len(b) or left.keys() != right.keys():
        raise ValueError("Non-unique or unpaired tasks")
    keys = sorted(left)
    size = indices.shape[1]
    if {i for i, _ in keys} != set(range(size)) or len(keys) not in (size, 2*size):
        raise ValueError("Incomplete worlds")
    delta = np.asarray([left[k]-right[k] for k in keys]).reshape(size, -1).mean(axis=1)
    ci = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
    return dict(delta=float(delta.mean()), ci95=ci.tolist(), worlds=size,
                improved=int(sum(delta > 0)), worse=int(sum(delta < 0)))


def comparisons(by, indices):
    pairs = []
    for engine in ENGINES:
        for mode, n in (("analytic", 2), ("smooth", 2), ("direct", 2), ("fixed", 0),
                        ("residual", 0), ("residual", 1)):
            pairs.append(((engine, "residual", 2), (engine, mode, n)))
        pairs.append(((engine, "residual", 1), (engine, "residual", 0)))
        pairs.append(((engine, "smooth", 2), (engine, "analytic", 2)))
    for mode in ("residual", "analytic", "smooth", "direct"):
        for n in range(3):
            pairs.append((("mujoco", mode, n), ("r3", mode, n)))
    result = []
    for a, b in pairs:
        entry = dict(a=a, b=b, hit=contrast(by[a], by[b], indices),
                     net=contrast(by[a], by[b], indices, "net"))
        for kind in KINDS:
            entry[kind] = contrast([r for r in by[a] if r["kind"] == kind],
                                   [r for r in by[b] if r["kind"] == kind], indices)
        result.append(entry)
    return result


def sensitivity(rows, base, fine, indices):
    changed = []
    for r in rows:
        if r["engine"] != "mujoco" or (r["mode"], r["n"]) not in {
                ("residual", 0), ("residual", 2), ("analytic", 2)}:
            continue
        key = r["i"], "mujoco", r["kind"], r["idx"]
        x, y = base[key], fine[key]
        changed.append(dict(**{k: r[k] for k in ("i", "mode", "kind", "n")},
                            hit=y["rate"], original=x["rate"],
                            flip=float(np.mean(x["hit"] != y["hit"])),
                            shift=float(np.mean(np.abs(x["x"]-y["x"])))))
    by = groups(changed, "mode", "n")
    return dict(rates=[dict(mode=m, n=n, **{k: mean([r[k] for r in rs])
                                      for k in ("hit", "original", "flip", "shift")})
                       for (m, n), rs in by.items()],
                vs_analytic=contrast(by["residual", 2], by["analytic", 2], indices),
                vs_zero=contrast(by["residual", 2], by["residual", 0], indices))


def summarize(folder, with_sensitivity=True):
    design = load_design(folder)
    trials = read_trials(folder)
    rows = [score(r, trials) for r in decisions(folder)]
    by = groups(rows, "engine", "mode", "n")
    tags = {r["i"]: r["group"] for r in rows}
    strata = np.asarray([tags[i] for i in range(design["size"])])
    indices = bootstrap_indices(strata)
    summary = dict(size=design["size"], seed=design["seed"], draws=DRAWS, bootstrap_seed=BOOT_SEED,
                   simulated_shots=sum(len(t["x"]) for t in trials.values()),
                   decisions=len(rows), overall=grouped(rows, "engine", "mode", "n"),
                   tasks=grouped(rows, "engine", "mode", "n", "kind"),
                   strata=grouped(rows, "engine", "mode", "n", "group"),
                   bins=[dict(engine=e, mode=m, n=n, bins=reliability(rs))
                         for (e, m, n), rs in by.items()],
                   pairs=comparisons(by, indices))
    if with_sensitivity:
        fine = read_trials(folder, "double_hz")
        summary.update(extra_shots=sum(len(t["x"]) for t in fine.values()),
                       sensitivity=sensitivity(rows, trials, fine, indices))
    save_rows(folder/"scored.jsonl", rows)
    save(folder/"summary.json", summary)
    for entry in summary["overall"]:
        print(entry["engine"], entry["mode"], entry["n"], round(entry["hit"], 4))
    print("Primary comparisons", summary["pairs"][8], summary["pairs"][12])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--skip-sensitivity", action="store_true")
    options = parser.parse_args()
    summarize(options.folder, not options.skip_sensitivity)
