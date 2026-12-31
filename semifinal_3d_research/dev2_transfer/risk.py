"""Post-decision safety diagnostics. Never use failure group as a feature."""
import argparse
import math
from pathlib import Path
from collections import defaultdict

import numpy as np

from .cases import ENGINES, read_rows, save
from .metrics import bootstrap_indices, contrast, mean


def gates(p, regular):
    a, b = regular
    gap = abs(a["y_obs_m"]-b["y_obs_m"])
    sigma = math.hypot(a["sigma_obs_m"], b["sigma_obs_m"])
    return {"all": True, "half": p >= .5, "high": p >= .8,
            "half_and_consistent": p >= .5 and gap <= 3*sigma}


def rates(rows):
    chosen = [r for r in rows if r["execute"]]
    high = [r for r in chosen if r["p"] >= .8]
    return dict(tasks=len(rows), coverage=len(chosen)/len(rows),
                hit=mean([r["hit"] for r in rows]), conditional=mean([r["hit"] for r in chosen]),
                net=mean([r["net"] for r in rows]), high_count=len(high),
                high_p=mean([r["p"] for r in high]), high_hit=mean([r["hit"] for r in high]),
                hc_error=sum(1-r["hit"] for r in high)/len(rows))


def analyze(source, folder, mode="voi2"):
    public = {r["i"]: r for r in read_rows(source/"public.jsonl")}
    policies = defaultdict(list)
    strata = {}
    for r in read_rows(folder/"scored.jsonl"):
        if r["mode"] != mode or (mode != "voi2" and r["n"] != 2):
            continue
        en, i = r["engine"], r["i"]
        strata[i] = r["group"]
        for rule, ok in gates(r["p"], public[i][en][:2]).items():
            policies[en, rule].append(dict(i=i, kind=r["kind"], group=r["group"], p=r["p"],
                                           hit=r["hit"]*ok, execute=ok,
                                           net=(2*r["hit"]-1)*ok-.05*r["n"]))
    indices = bootstrap_indices(np.array([strata[i] for i in range(len(public))]))
    out = []
    for (en, rule), rows in policies.items():
        if en not in ENGINES or len(rows) != 2*len(public):
            raise ValueError("Incomplete risk replay")
        sub = {}
        for group in sorted(set(strata.values())):
            sub[group] = rates([r for r in rows if r["group"] == group])
        out.append(dict(engine=en, rule=rule, **rates(rows), by_group=sub,
                        net_delta=contrast(rows, policies[en, "all"], indices, "net")))
    save(folder/"risk.json", out)
    for row in out:
        if row["engine"] == "mujoco":
            print(row["rule"], round(row["coverage"], 4), round(row["hit"], 4),
                  round(row["net"], 4), row["net_delta"]["ci95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=("residual", "voi2"), default="voi2")
    args = parser.parse_args()
    analyze(args.source, args.folder, args.mode)
