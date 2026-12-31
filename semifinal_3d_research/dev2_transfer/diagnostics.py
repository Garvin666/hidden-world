"""Decompose the engine difference and check simple stop-on-confidence replay."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .cases import ENGINES, read_rows, save
from .metrics import aggregate, bootstrap_indices, contrast, groups, mean, read_trials


def decomposition(source, target):
    """One ordered path: swap scoring first, then observations."""
    paired = [(a, b) for a, b in zip(source, target, strict=True)]
    if any((a["i"], a["kind"]) != (b["i"], b["kind"]) for a, b in paired):
        raise ValueError("Choices are not paired")
    return dict(
        r3=mean([a["hit"] for a, _ in paired]),
        r3_choice_in_mj=mean([a["cross_hit"] for a, _ in paired]),
        mj=mean([b["hit"] for _, b in paired]),
        execution_delta=mean([a["cross_hit"]-a["hit"] for a, _ in paired]),
        decision_delta=mean([b["hit"]-a["cross_hit"] for a, b in paired]),
        changed_action=mean([a["idx"] != b["idx"] for a, b in paired]),
        same_choice_different_hit=mean([a["switched"] for a, _ in paired]))


def confidence_stop(rows):
    # A new evaluation of archived decisions. Never select on actual hit, x, group or engine.
    output = []
    for sample in groups(rows, "i", "kind").values():
        ordered = sorted(sample, key=lambda r: r["n"])
        if [r["n"] for r in ordered] != [0, 1, 2]:
            raise ValueError("Incomplete history")
        output.append(next(r for r in ordered if r["n"] == 2 or r["p"] >= .80))
    return output


def verification(rows, trials):
    records = []
    for r in rows:
        key = r["i"], r["engine"], r["kind"], r["idx"]
        shot = trials[key]
        q, p = r["hit"], r["p"]
        if p is not None:
            brier = np.mean((p-shot["hit"].astype(float))**2)
            if not (np.isclose(brier, r["brier"]) and
                    np.isclose(brier, r["frequency_mse"]+q*(1-q))):
                raise ValueError("Repeated-shot Brier decomposition failed")
        t = np.abs(np.abs(shot["x"]-shot["goal"])-shot["tol"])
        records.append(dict(i=r["i"], kind=r["kind"], group=r["group"], p=p, q=q,
                            within_5mm=float(np.mean(t <= .005)), j=r["j"],
                            mean_x=r["mean_x"], goal=shot["goal"]))
    return records


def independent_pairs(summary, buckets, strata):
    # Algebraically independent implementation using counts rather than slicing.
    from .verify_probes import bootstrap
    rng = np.random.default_rng(summary["bootstrap_seed"])
    size, draws = len(strata), summary["draws"]
    counts = np.zeros((draws, size))
    for name in sorted(set(strata)):
        idx = np.where(strata == name)[0]
        random = rng.integers(len(idx), size=(draws, len(idx)))
        # Count individual world copies within each bootstrap draw.
        np.add.at(counts, (np.arange(draws)[:, None], idx[random]), 1)
    checked = 0
    for pair in summary["pairs"]:
        for key in ("hit", "net", "wall", "free"):
            def matrix(label):
                rows = buckets[tuple(label)]
                entries = {(r["i"], r["kind"]): r for r in rows}
                kinds = (key,) if key in ("wall", "free") else ("wall", "free")
                return np.array([[entries[i, k]["net" if key == "net" else "hit"]
                                  for k in kinds] for i in range(size)])
            avg, ci = bootstrap(counts, matrix(pair["a"]), matrix(pair["b"]))
            if not (np.isclose(pair[key]["delta"], avg) and
                    np.allclose(pair[key]["ci95"], ci, atol=1e-10, rtol=0)):
                raise ValueError("Independent interval check failed")
            checked += 1
    return checked


def analyze(path):
    summary = json.loads((path/"summary.json").read_text())
    rows = list(read_rows(path/"scored.jsonl"))
    trials = read_trials(path)
    by = groups(rows, "engine", "mode", "n")
    g = {r["i"]: r["group"] for r in rows}
    strata = np.array([g[i] for i in range(len(g))])
    indices = bootstrap_indices(strata)
    intervals = independent_pairs(summary, by, strata)
    swaps = {}
    for m in ("analytic", "smooth", "residual", "direct"):
        swaps[m] = [decomposition(by["r3", m, n], by["mujoco", m, n]) for n in range(3)]
    early, reliability = {}, {}
    for e in ENGINES:
        two = by[e, "residual", 2]
        all_budgets = [r for r in rows if r["mode"] == "residual" and r["engine"] == e]
        variable = confidence_stop(all_budgets)
        early[e] = dict(**aggregate(variable), probes=mean([r["n"] for r in variable]),
                        hist=[sum(r["n"] == n for r in variable) for n in range(3)],
                        vs_two_hit=contrast(variable, two, indices),
                        vs_two_net=contrast(variable, two, indices, "net"))
        records = verification(two, trials)
        high = [r for r in records if r["p"] >= .8]
        cases = sorted(high, key=lambda r: r["p"]-r["q"], reverse=True)
        reliability[e] = dict(near_edge=mean([r["within_5mm"] for r in records]),
                              high_tasks=len(high), high_mean_p=mean([r["p"] for r in high]),
                              high_success=mean([r["q"] for r in high]),
                              worst_high=cases[:5],
                              by_group={k[0]: dict(count=len(rs), p=mean([r["p"] for r in rs]),
                                                   q=mean([r["q"] for r in rs]))
                                        for k, rs in groups(high, "group").items()})
    out = dict(intervals_verified=intervals, engine_swap=swaps,
               confidence_stop=early, two_probe_reliability=reliability)
    save(path/"diagnostics.json", out)
    print("Independent paired intervals", intervals)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    analyze(p.parse_args().folder)
