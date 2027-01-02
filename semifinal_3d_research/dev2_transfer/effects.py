"""Post-hoc attribution of the overall hit difference to physical strata."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from .cases import ENGINES, KINDS, read_rows, save
from .metrics import bootstrap_indices


def breakdown(left, right):
    keys = [(i, k) for i in range(384) for k in KINDS]
    def extract(sample):
        t = {(r["i"], r["kind"]): r for r in sample}
        if set(t) != set(keys) or len(sample) != len(t):
            raise ValueError("Unpaired comparison")
        return [t[key] for key in keys]
    a, b = map(extract, (left, right))
    labels = np.array([r["group"] for r in a])
    if np.any(labels[::2] != labels[1::2]) or not np.array_equal(labels, [r["group"] for r in b]):
        raise ValueError("World strata changed")
    x, y = [np.asarray([r["hit"] for r in rows]).reshape(384, 2).mean(axis=1)
            for rows in (a, b)]
    by = labels[::2]
    samples = bootstrap_indices(by)
    rows = []
    for name in ["all", "excluding_P2", *sorted(set(by))]:
        keep = (np.ones(384, bool) if name == "all" else
                by != "P2_cam_shift" if name == "excluding_P2" else by == name)
        subset = samples[keep[samples]].reshape(len(samples), -1)
        delta = (x-y)[keep].mean()
        ci = np.percentile((x-y)[subset].mean(axis=1), [2.5, 97.5])
        rows.append(dict(group=name, n=int(keep.sum()), a=float(x[keep].mean()),
                         b=float(y[keep].mean()), delta=float(delta), ci95=ci.tolist(),
                         contribution=float(delta*keep.mean())))
    return rows


def analyze(folder, t3=False):
    data = list(read_rows(folder/"scored.jsonl"))
    out = {}
    for engine in ENGINES:
        def select(m):
            return [r for r in data if r["engine"] == engine and r["mode"] == m and r["n"] == 2]
        ref = select("fixed2" if t3 else "residual")
        entries = dict(vs_analytic=breakdown(ref, select("analytic")))
        if t3:
            entries["vs_translate"] = breakdown(ref, select("translate"))
            entries["vs_bounded"] = breakdown(ref, select("bounded"))
            entries["translate_vs_analytic"] = breakdown(select("translate"), select("analytic"))
        else:
            high = [r for r in ref if r["p"] >= .8]
            hard = [r for r in high if r["group"] == "P6_extreme"]
            entries["extreme"] = dict(worlds=len({r["i"] for r in hard}), high=len(hard),
                wall=sum(r["kind"] == "wall" for r in hard), no_hits=sum(r["hit"] == 0 for r in hard),
                fraction_high_errors=sum(1-r["hit"] for r in hard)/sum(1-r["hit"] for r in high))
        out[engine] = entries
    save(folder/"effects.json", out)
    for key, value in out["mujoco"].items():
        print(key, value if isinstance(value, dict) else [value[i] for i in (0, 1, 3)])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--t3", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.t3)
