"""Post-reveal only. No imports from this module in the inference path."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean

from contracts.interface_v1 import EpisodeRecord, compute_core_metrics

SAMPLE = Path(__file__).resolve().parents[1] / "integration" / "scoring_only.json"
PROBE_IMPULSES = tuple(math.copysign(math.sqrt(2 * .25 * 9.81 * abs(x)), x)
                       for x in (0., -.50, .35, .55, .75))


def _number(x, name, low=-math.inf, high=math.inf):
    if type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f"invalid {name}: {x!r}")
    return x


def _flag(value, name):
    if type(value) is not bool:
        raise ValueError(f"missing or invalid {name}")
    return value


def _name(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {field}")
    return value


def _ratio(n, d):
    return n / d if d else None


def utility(record):
    return (2 * record.hit - record.executed) - 0.05 * record.probes_used


def summarize(records, *, dp=None, fixed=None):
    """Single policy/budget. The two v1 waste metrics only describe initial state."""
    if not records or len({r.policy_id for r in records}) != 1:
        raise ValueError("require records from one policy")
    for ref in (dp, fixed):
        if ref is not None:
            _number(ref, "reference", 0)
    n = len(records)
    t = sorted(r.probes_used for r in records)
    avg = sum(t) / n
    hits = sum(r.hit for r in records)
    runs = sum(r.executed for r in records)
    zero = [r for r in records if not r.probes_used]

    def wasted(field):
        eligible = [r for r in records if getattr(r, field)]
        return _ratio(sum(r.probes_used > 0 for r in eligible), len(eligible))

    return dict(
        n_episodes=n, hit_rate=hits / n, execution_rate=runs / n,
        abstain_rate=(n - runs) / n, wrong_exec_rate=(runs - hits) / n,
        hit_given_execution=_ratio(hits, runs),
        wrong_given_execution=_ratio(runs - hits, runs),
        hc_err_rate=sum(r.hc_err for r in records) / n,
        t_bar=avg, t_p90=t[(9 * n - 1) // 10], zero_probe_rate=len(zero) / n,
        zero_probe_execution_rate=sum(r.executed for r in zero) / n,
        zero_probe_hit_rate=sum(r.hit for r in zero) / n,
        zero_probe_abstain_rate=sum(not r.executed for r in zero) / n,
        u_net_mean=fmean(map(utility, records)),
        excess_probes=None if dp is None else avg - dp,
        competitive_ratio_rho=_ratio(avg, dp),
        probe_saving_rate=1 - avg / fixed if fixed else None,
        wasted_probe_when_overlap_rate=wasted("overlap_before_probe"),
        wasted_probe_when_alarm_locked_rate=wasted("alarm_locked_before_probe"),
    )


def check_sample(path=SAMPLE):
    sample = json.loads(Path(path).read_text(encoding="utf-8"))
    supplied = [EpisodeRecord(**row["record"]) for row in sample["rows"]]
    records = []
    for row, rec in zip(sample["rows"], supplied):
        p = _number(row["max_feas_prob"], "max_feas_prob", 0, 1)
        records.append(replace(rec, hc_err=rec.executed and not rec.hit and p >= 0.8))
    scores = summarize(records)
    shared = compute_core_metrics(supplied)
    differences = [r.episode_id for r, s in zip(records, supplied) if r.hc_err != s.hc_err]
    for source in (sample["expected"], shared):
        differences.extend(key for key in scores.keys() & source.keys()
                           if scores[key] != source[key] and
                           (None in (scores[key], source[key]) or
                            abs(scores[key] - source[key]) > 0.00000051))
    if differences:
        raise ValueError(f"independent score mismatch: {differences}")
    return {"example_only": True, "metrics": scores,
            "utility": {r.episode_id: utility(r) for r in records}}


def _reconstruct(log, truth):
    steps = log["steps"]
    budget = log["budget"]
    if type(budget) is not int or budget not in (1, 2) or not steps:
        raise ValueError("need a nonempty trace and a budget of 1 or 2")
    violations = []
    for i, step in enumerate(steps):
        if type(step["remaining"]) is not int or step["remaining"] != budget - i:
            raise ValueError(f"step {i}: inconsistent remaining budget")
        action = step["decision_type"]
        if action not in (("execute", "abstain") if i == len(steps)-1 else ("probe",)):
            raise ValueError(f"step {i}: missing or premature terminal action")
        _flag(step["overlap"], "overlap")
        if _flag(step["locked"], "locked") and action != "abstain":
            violations.append(f"step {i}: {action} after lock")
        if action == "probe":
            j = _number(step["impulse_ns"], "probe impulse")
            if min(abs(j - v) for v in PROBE_IMPULSES) > 1e-6:
                violations.append(f"step {i}: off-menu probe")
            if i >= budget:
                violations.append(f"step {i}: exhausted budget")
    end = steps[-1]
    p = _number(end["max_feas_prob"], "max_feas_prob", 0, 1)
    executed = end["decision_type"] == "execute"
    impulse, x = end.get("final_impulse_ns"), truth.get("x_end_m")
    hit = False
    if executed:
        _number(impulse, "final_impulse_ns", 0.6, 5.5)
        if min(abs(impulse - (.6 + i*4.9/120)) for i in range(121)) > 1e-6:
            violations.append("off-grid execution")
        if impulse != truth["final_impulse_ns"]:
            raise ValueError("executed impulse differs from scoring evidence")
        _number(x, "x_end_m")
        goal = _number(truth["goal_m"], "physical goal")
        tol = _number(truth["tol_m"], "tol_m", 0)
        wall = truth["wall_m"]
        contact = True
        if wall is not None:
            _number(wall, "wall_m", 0)
            contact = _flag(truth.get("contact"), "contact evidence")
        hit = contact and abs(x - goal) <= tol
    elif impulse is not None or x is not None or truth.get("final_impulse_ns") is not None:
        raise ValueError("abstention with execution evidence")
    return EpisodeRecord(
        log["episode_id"], _name(truth, "group"), _name(log, "policy_id"),
        executed, hit, executed and not hit and p >= 0.80, len(steps) - 1,
        steps[0]["overlap"], steps[0]["locked"], impulse, x,
    ), violations


def _unique(rows):
    index = {}
    for row in rows:
        key = _name(row, "episode_id")
        if key in index:
            raise ValueError(f"duplicate episode {key}")
        index[key] = row
    return index


def _step_rates(logs):
    out = {}
    for flag in ("locked", "overlap"):
        eligible = [s for log in logs for s in log["steps"] if s[flag]]
        probes = sum(s["decision_type"] == "probe" for s in eligible)
        out[flag] = dict(probes=probes, states=len(eligible), rate=_ratio(probes, len(eligible)))
    return out


def _paired(pairs, candidate, reference, draws, seed):
    # Each stratum retains its observed world count. Every world gets equal weight.
    by_world = defaultdict(list)
    for (world, case), pair in pairs.items():
        if set(pair) != {candidate, reference}:
            raise ValueError(f"incomplete pair {world}/{case}: {sorted(pair)}")
        by_world[world].append(utility(pair[candidate]) - utility(pair[reference]))
    return paired_interval(by_world, draws, seed)


def paired_interval(by_world, draws=2000, seed=42):
    """Input maps (stratum, world) to matched case-level net utility differences."""
    groups = defaultdict(list)
    for world in sorted(by_world):
        groups[world[0]].append(fmean(by_world[world]))
    rng = Random(seed)
    samples = sorted(fmean(d for group in groups.values() for d in rng.choices(group, k=len(group)))
                     for _ in range(draws))
    return dict(worlds=len(by_world), delta_u=fmean(map(fmean, by_world.values())),
                ci95=[samples[math.ceil(q * draws) - 1] for q in (.025, .975)],
                seed=seed, draws=draws)


def audit(logs, truths, candidate, reference=None, *, draws=2000, seed=42):
    """Audit a single budget. Pair repeated cases before resampling whole worlds."""
    decisions, revealed = _unique(logs), _unique(truths)
    if decisions.keys() != revealed.keys():
        raise ValueError(f"unmatched episodes: {sorted(decisions.keys() ^ revealed.keys())}")
    if candidate == reference or draws < 1 or len({r["budget"] for r in logs}) != 1:
        raise ValueError("require one budget, distinct policies and positive draws")
    policies = [candidate] if reference is None else [candidate, reference]
    rows, groups, models, cases = {}, {}, {}, {}
    pairs, records = defaultdict(dict), defaultdict(list)
    for eid, log in decisions.items():
        truth = revealed[eid]
        try:
            record, issues = _reconstruct(log, truth)
            world, case = _name(truth, "world_id"), _name(truth, "case_id")
            backend = _name(log, "model_id")
            key = record.policy_id
            if key not in policies or models.setdefault(key, backend) != backend:
                raise ValueError("unexpected policy or mixed decision backends")
            if groups.setdefault(world, record.group) != record.group:
                raise ValueError("world spans multiple strata")
            spec = tuple(truth[k] for k in ("wall_m", "goal_m", "tol_m"))
            if cases.setdefault((world, case), spec) != spec:
                raise ValueError("paired tasks differ")
            pair = pairs[((record.group, world), case)]
            if key in pair:
                raise ValueError(f"duplicate policy for {world}/{case}")
            pair[key] = record
            records[key].append(record)
            rows[eid] = {**asdict(record), "world_id": world, "case_id": case,
                         "u_net": utility(record), "violations": issues}
        except (KeyError, ValueError) as exc:
            raise ValueError(f"episode {eid}: {exc}") from exc
    paired = _paired(pairs, candidate, reference, draws, seed) if reference is not None else None
    return dict(
        budget=logs[0]["budget"], rows=rows, model_ids=models,
        protocol_violations=sum(bool(r["violations"]) for r in rows.values()),
        metrics={k: summarize(records[k]) for k in policies},
        predecision={k: _step_rates([r for r in logs if r["policy_id"] == k]) for k in policies},
        candidate_minus_reference=paired,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--candidate")
    parser.add_argument("--reference")
    args = parser.parse_args()
    if not any(vars(args).values()):
        result = check_sample()
    elif args.logs and args.truth and args.candidate:
        result = audit(json.loads(args.logs.read_text(encoding="utf-8")),
                       json.loads(args.truth.read_text(encoding="utf-8")),
                       args.candidate, args.reference)
    else:
        parser.error("provide --logs, --truth and --candidate together")
    print(json.dumps(result, indent=2, allow_nan=False))
