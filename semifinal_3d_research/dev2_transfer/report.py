"""Build a self-contained local explainer from already scored runs."""
import argparse
import json
from pathlib import Path

from .cases import read_rows


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def examples(folder):
    """Illustrations chosen after scoring. No changes to the reported population."""
    rows = {(r["i"], r["kind"], r["mode"]): r for r in read_rows(folder/"scored.jsonl")
            if r["engine"] == "mujoco"}
    out = []
    for n in (0, 1, 2):
        # First matching task with an informative, positive example if one exists.
        candidates = [v for v in rows.values() if v["mode"] == "voi2" and v["n"] == n
                      and not v["fallback"]]
        if not candidates:
            continue
        def initial(v):
            return rows[v["i"], v["kind"], "regular"]
        preferred = [v for v in candidates if v["hit"] > .75 and
                     (not n or v["hit"] > initial(v)["hit"])]
        choice = (preferred or candidates)[0]
        out.append(dict(choice=choice, start=initial(choice)))
    failures = [r for r in rows.values() if r["mode"] == "voi2" and
                r["group"] == "P6_extreme" and r["p"] >= .80 and r["hit"] < .50]
    if failures:
        choice = max(failures, key=lambda r: r["p"]-r["hit"])
        out.append(dict(choice=choice, start=rows[choice["i"], choice["kind"], "regular"],
                        failure=True))
    return out


def followup(root):
    """Compact diagnostic tables. For each stratum take its first world, not the best."""
    t3 = load(root/"T3"/"summary.json")
    t4 = load(root/"T4"/"summary.json")
    paths = {}
    for row in read_rows(root/"T4"/"predictions.jsonl"):
        if row["i"] >= 6:
            break
        if row["engine"] != "mujoco":
            continue
        for k, values in row["actions"].items():
            paths[str(row["i"])+"-"+k] = {
                v["mode"]: dict(x=v["trajectory"]["x_mean_m"], s=v["trajectory"]["x_std_m"])
                for v in values}
    for r in read_rows(root/"T4"/"trials.jsonl"):
        if r["i"] >= 6:
            break
        if r["engine"] != "mujoco":
            continue
        actual = r["trajectories"]
        paths[str(r["i"])+"-"+r["kind"]]["actual"] = dict(
            n=len(actual), x=[0.]+[sum(t)/len(t) for t in zip(*actual, strict=True)])
    return dict(t3={k: t3[k] for k in ("overall", "calibration", "cal_groups", "brier_pairs", "pairs")},
        t4={k: t4[k] for k in ("overall", "types", "pairs")}, paths=paths,
        numerics=load(root/"T5"/"numerics.json"),
        effects=load(root/"T1-main"/"effects.json"), vision=load(root/"vision.json")["results"],
        priority={k: load(root/v/"priority.json")["engines"] for k, v in
                  (("t2", "T2"), ("confirmation", "holdout"))})


def build(root, path, legacy_only=False, first_only=False):
    results = dict(example=load(root/"legacy.json"), bench=load(root/"bench.json"))
    if not legacy_only:
        results.update(t1=load(root/"T1-main"/"summary.json"), t2=load(root/"T2"/"summary.json"),
                       confirmation=load(root/"holdout"/"summary.json"),
                       matched=dict(t2=load(root/"T2"/"matched.json"),
                                    confirmation=load(root/"holdout"/"matched.json")),
                       risk=dict(t2=load(root/"T2"/"risk.json"),
                                 confirmation=load(root/"holdout"/"risk.json")),
                       diagnostics=load(root/"T1-main"/"diagnostics.json"),
                       stories=examples(root/"T2"))
        if not first_only:
            results.update(followup(root))
    template = Path(__file__).with_name("report.template.html").read_text(encoding="utf-8")
    data = json.dumps(results, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*__DATA__*/", data))
    print(path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("path", type=Path)
    ap.add_argument("--legacy-only", action="store_true")
    ap.add_argument("--first-only", action="store_true")
    args = ap.parse_args()
    build(args.root, args.path, args.legacy_only, args.first_only)
