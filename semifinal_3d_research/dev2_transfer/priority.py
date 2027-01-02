"""Post-hoc batch baselines. Rank solely by regular-readout predictions."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from .cases import ENGINES, KINDS, digest, load_design, save
from .metrics import BOOT_SEED, DRAWS, bootstrap_indices
from .probe_score import lookup, read_choices

PLANS = ("reverse", "fixed2", "entropy2", "histogram")
RANKS = ("lowest", "near_half")


def allocations(p, copies, n1, n2, rank):
    """Expected number of task copies to buy each plan for, one row per draw.

    The scheduler sees only the regular predictions, batch composition and
    aggregates n1 and n2 (counts of single and double probes). No hit labels,
    active decisions by task or subsequent measurements enter the ranking.
    """
    if (rank not in RANKS or not np.all((p >= 0) & (p <= 1)) or
            copies.shape != (len(n1), len(p)) or n1.shape != n2.shape or
            np.any(copies < 0) or np.any(n1 < 0) or np.any(n2 < 0) or
            np.any(n1+n2 > copies.sum(axis=1))):
        raise ValueError("Invalid batch or quota")
    score = p if rank == "lowest" else np.abs(p-.5)
    order = np.argsort(score)
    # Pool tied predicted scores, including repeated worlds and zero copies.
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    group = np.empty(len(p), dtype=int)
    group[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(p)]))
    count = np.add.reduceat(copies[:, order], starts, axis=1)
    before = count.cumsum(axis=1)-count

    def take(quota):
        fraction = np.clip(quota[:, None]-before, 0, count)/np.maximum(1, count)
        chosen = copies*fraction[:, group]
        if not np.allclose(chosen.sum(axis=1), quota, atol=1e-10, rtol=0):
            raise ValueError("Could not allocate the requested budget")
        return chosen

    budget = n1+2*n2
    enough = budget <= copies.sum(axis=1)
    once = take(np.where(enough, budget, 0))
    once[~enough] = np.nan  # A one-probe plan cannot spend this draw's budget.
    twice = take(budget/2)
    high = take(n2)
    return {"reverse": {"reverse": once}, "fixed2": {"fixed2": twice},
            "entropy2": {"entropy2": twice},
            "histogram": {"fixed2": high, "reverse": take(n1+n2)-high}}


def estimates(p, active_n, hits, samples):
    """Pairs of tasks are interleaved by world. Resample and reallocate together."""
    n = len(p)
    if (samples.ndim != 2 or 2*samples.shape[1] != n or samples.min() < 0 or
            samples.max() >= n//2 or active_n.shape != (n,) or
            not np.isin(active_n, [0, 1, 2]).all()):
        raise ValueError("Incomplete worlds or invalid probe counts")
    for mode in ("regular", "reverse", "fixed2", "entropy2", "voi2"):
        v = hits[mode]
        if v.shape != (n,) or not np.all((v >= 0) & (v <= 1)):
            raise ValueError("Incomplete or invalid hits")
    draws = np.vstack([np.arange(n//2), samples])
    results = {(r, m): np.empty(len(draws)) for r in RANKS for m in PLANS}
    active = np.empty(len(draws))
    for start in range(0, len(draws), 128):
        sl = slice(start, start+128)
        block = draws[sl]
        worlds = np.zeros((len(block), n//2), dtype=int)
        np.add.at(worlds, (np.arange(len(block))[:, None], block), 1)
        copies = np.repeat(worlds, 2, axis=1)
        n1, n2 = (copies @ (active_n == i) for i in (1, 2))
        active[sl] = copies @ hits["voi2"]/n
        base = copies @ hits["regular"]
        for rank in RANKS:
            for plan, weights in allocations(p, copies, n1, n2, rank).items():
                gain = sum(w @ (hits[m]-hits["regular"]) for m, w in weights.items())
                results[rank, plan][sl] = (base+gain)/n
    out = []
    for (rank, plan), rates in results.items():
        delta = active-rates
        valid_draws = int(np.isfinite(delta[1:]).sum())
        ci = None
        if np.isfinite(delta).all():
            ci = np.quantile(delta[1:], [.025, .975]).tolist()
        out.append(dict(rank=rank, plan=plan, valid_draws=valid_draws,
                        expected_hit=float(rates[0]) if np.isfinite(rates[0]) else None,
                        delta=float(delta[0]) if np.isfinite(delta[0]) else None, ci95=ci))
    return dict(tasks=n, probe_histogram=np.bincount(active_n, minlength=3).tolist(),
                budget=int(active_n.sum()), mean_probes=float(active_n.mean()),
                active_hit=float(active[0]), comparisons=out)


def compare(source, folder):
    seal = json.loads((folder/"trials-seal.json").read_text(encoding="utf-8"))
    if (digest(folder/"trials.jsonl") != seal["trials"] or
            digest(folder/"choices-seal.json") != seal["decisions"]):
        raise ValueError("Changed T2a evidence")
    size = load_design(source)["size"]
    choices = {(r["engine"], r["mode"], r["i"], r["kind"]): r
               for r in read_choices(folder, source)}
    labels = lookup(folder)
    output = dict(worlds=size, draws=DRAWS, bootstrap_seed=BOOT_SEED, seal=seal,
                  code=digest(Path(__file__)), engines={})
    for e in ENGINES:
        keys = [(i, k) for i in range(size) for k in KINDS]
        p = np.array([choices[e, "regular", i, k]["p"] for i, k in keys])
        active_n = np.array([choices[e, "voi2", i, k]["n"] for i, k in keys])
        groups, hits = {}, {}
        for mode in ("regular", "reverse", "fixed2", "entropy2", "voi2"):
            rates = []
            for i, k in keys:
                hit, group = labels[i, e, k, choices[e, mode, i, k]["idx"]]
                if group != groups.setdefault(i, group):
                    raise ValueError("Inconsistent world strata")
                rates.append(hit)
            hits[mode] = np.array(rates)
        samples = bootstrap_indices(np.array([groups[i] for i in range(size)]))
        output["engines"][e] = estimates(p, active_n, hits, samples)
    save(folder/"priority.json", output)
    print(folder.name, len(ENGINES)*len(RANKS)*len(PLANS), "priority comparisons")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    compare(args.source, args.folder)
