"""Reconstruct calibration ranks and directly check the two execution clocks."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MODES = ("neural", "likelihood")
USES = ("anchor", "selected", "path")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def verify(ok, where):
    if not ok:
        raise ValueError(f"T5 audit failed: {where}")


def ledger(path):
    result = {}
    for t in rows(path):
        if t["engine"] == "mujoco":
            key = t["i"], t["kind"]
            verify(key not in result, key)
            result[key] = t
    verify(set(result) == {(i, k) for i in range(384) for k in ("wall", "free")}, path)
    return result


def physical(row, index, use):
    n = 32 if row["i"] % 6 in (2, 5) else 1
    t = {v["idx"]:v for v in row["trials"]}
    if use == "path":
        x = np.asarray(row["trajectories"])
        verify(x.shape == (n, 28) and np.array_equal(x[:, -1], t[-1]["x"]), "clock")
    else:
        x = np.asarray(t[-1 if use == "anchor" else index]["x"])[:, None]
    verify(len(x) == n and np.isfinite(x).all(), "repetitions")
    return x


def audit(root):
    folder = root/"T5"
    splits = [load(root/f/"design.json") for f in
              ("T1-main", "holdout-worlds", "T3", "T4-worlds", "T5-worlds")]
    verify([d["seed"] for d in splits] == list(range(621903, 621908)), "seeds")
    verify(len(set().union(*(s["worlds"] for s in splits))) == 1920, "split overlap")
    for d in splits:
        verify(all(not set(d["worlds"]).intersection(old) for old in d["train"]["worlds"].values()),
               "V1 overlap")
    table = load(folder/"margins.json")
    verify(table["scores"] == sha(folder/"fit-scores.jsonl") and
           table["plan"] == sha(HERE/"T5.md") and
           table["model"] == sha(root/"T4/model.npz") and
           table["calibration"] == sha(root/"T4/trials-seal.json") and
           table["fitting"] == sha(HERE/"t5_predict.py") and
           table["methods"] == sha(HERE/"intervals.py"), "calibration manifest")
    verify(load(folder/"forecast-seal.json") == dict(source=sha(root/"T5-worlds/inputs.json"),
           margins=sha(folder/"margins.json"), forecasts=sha(folder/"forecasts.jsonl")), "forecasts")
    verify(load(folder/"trials-seal.json") == dict(code=sha(HERE/"t5_trials.py"),
           predictions=sha(folder/"forecast-seal.json"), trials=sha(folder/"trials.jsonl")), "trials")
    verify(load(folder/"double_hz-seal.json") == dict(base=sha(folder/"trials-seal.json"),
           trials=sha(folder/"double_hz.jsonl"), code=sha(HERE/"t5_double.py"),
           plan=sha(HERE/"T5_NUMERICS.md"), hz=4000), "double clock")
    original = ledger(root/"T4/trials.jsonl")
    first, second = [ledger(folder/name) for name in ("trials.jsonl", "double_hz.jsonl")]
    total = 0
    for key, record in first.items():
        fine = second[key]
        verify(all(record[t] == fine[t] for t in ("goal", "tol", "group", "engine")), key)
        for a, b in zip(record["trials"], fine["trials"], strict=True):
            verify(a["idx"] == b["idx"] and a["j"] == b["j"] and
                   len(a["x"]) == len(b["x"]) == len(b["contact"]), key)
            total += len(a["x"])
    train = list(rows(folder/"fit-scores.jsonl"))
    f = list(rows(folder/"forecasts.jsonl"))
    verify(len(f) == 1536 and all(r["supported"] for r in f), "expected supported T5 worlds")
    verify(len({(r["i"],r["kind"],r["mode"]) for r in f}) == len(f), "duplicate forecasts")
    published = {(r["mode"], r["kind"], r["use"]):r for r in load(folder/"summary.json")["overall"]}
    rng = np.random.default_rng(70419)
    draws = np.concatenate([6*rng.integers(64, size=(5000, 64))+k for k in range(6)], axis=1)
    def ci(x):
        return np.quantile(x[draws].mean(axis=1), [.025, .975]).tolist()
    results = []
    for method in MODES:
        for use in USES:
            combined = []
            for k in ("wall", "free"):
                def select(data):
                    return sorted([r for r in data if r["kind"] == k and r["mode"] == method],
                                  key=lambda t:t["i"])
                cal = []
                for t in select(train):
                    x = physical(original[t["i"], k], t["idx"], use)[0]
                    lo, hi = np.asarray(t[use])
                    err = max(0., float(np.max(lo-x)), float(np.max(x-hi)))
                    verify(abs(err-t["scores"][use]) < 1e-14, "calibration error")
                    cal.append(err)
                rank = math.ceil((len(cal)+1)*.9)
                d = sorted(cal)[rank-1]
                verify(table["margins"][method][k][use] ==
                       dict(extra_m=d, count=len(cal), rank=rank), "wrong order statistic")
                values = []
                for t in select(f):
                    key = t["i"], k
                    x, y = [physical(g[key], t["idx"], use) for g in (first, second)]
                    lo, hi = np.asarray(t[use])
                    def fits(z, delta):
                        return np.all((lo-delta <= z) & (z <= hi+delta), axis=1)
                    raw, a, b, tight = fits(x, 0.), fits(x, d), fits(y, d), fits(x, d-1e-6)
                    exact = a[0] and np.any((x[0] == lo-d) | (x[0] == hi+d))
                    values.append([raw[0], a[0], b[0], raw.mean(), a.mean(), b.mean(), exact,
                                   tight[0], np.mean(np.abs(y-x)), np.mean(hi-lo), np.mean(hi-lo+2*d)])
                v = np.asarray(values, float)
                combined.append(v)
                row = published[method, k, use]
                for col, field in ((0,"first_raw"), (1,"first_adjusted"), (3,"raw"), (4,"adjusted"),
                                   (9,"width_raw"), (10,"width_adjusted")):
                    verify(abs(v[:, col].mean()-row[field]) < 1e-12, field)
                for c, field in ((0, "first"), (3,"change")):
                    verify(np.allclose(ci(v[:, c+1]-v[:, c]), row[field]["ci95"], atol=1e-12),
                           "coverage interval")
            for k, a in zip(("wall", "free", "both"), [*combined, np.mean(combined, axis=0)]):
                m = a.mean(axis=0)
                results.append(dict(mode=method, use=use, kind=k, data=dict(zip(
                    ("initial", "base", "fine", "repeat_initial", "repeat_base", "repeat_fine",
                     "boundary_rate", "shrink_micron", "mean_motion_m", "initial_width", "final_width"),
                    m.tolist())), boundary_count=round(m[6]*(768 if k=="both" else 384)),
                    base_ci=ci(a[:,1]-a[:,0]), fine_ci=ci(a[:,2]-a[:,1]),
                    repeat_fine_ci=ci(a[:,5]-a[:,4])))
    return dict(worlds=384, tasks=len(first), extra_executions=total, clocks=[2000, 4000], rows=results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--save", action="store_true")
    a = parser.parse_args()
    stats = audit(a.root)
    path = a.root/"T5/numerics.json"
    if a.save:
        with path.open("x", encoding="utf-8") as f:
            json.dump(stats, f, allow_nan=False, indent=2)
    else:
        verify(stats == load(path), "numerical comparison")
    print("T5 OK", stats["tasks"], "tasks", stats["extra_executions"], "extra executions")
    for row in stats["rows"]:
        if row["mode"] == "neural" and row["kind"] == "both":
            print(row)
