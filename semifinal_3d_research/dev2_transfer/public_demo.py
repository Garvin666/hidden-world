"""Generate a portable, prediction-only v1 interface demonstration."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from contracts.interface_v1 import HistoryStep, ProbeAction, TaskSpec
from .adapter import PublicWorldModel
from .rollout_model import AXIS


def example(bundle):
    raw = json.loads((Path(__file__).parents[1]/"integration"/"examples.json").read_text(
                     encoding="utf-8"))["world_model"]
    observation = HistoryStep(**raw["history"][0])
    histories = [(observation,), (replace(observation, y_obs_m=-.26),)]
    standard = TaskSpec(**raw["task"])
    probe = ProbeAction(**raw["probe"])
    tasks = [standard, replace(standard, goal_cam_m=.60, tol_m=.06, wall_m=None)]
    out = dict(axis=list(AXIS), readings=[h[0].y_obs_m for h in histories],
               sigma=observation.sigma_obs_m, models={})
    for method in ("neural", "likelihood"):
        model = PublicWorldModel(bundle, method=method)
        cases = [dict(reverse=asdict(model.predict_observation(h, probe)), tasks=[]) for h in histories]
        for k, t in enumerate(tasks):
            impulses = [*AXIS, 3.2 if k == 0 else 1.7]
            for i, h in enumerate(histories):
                scores = model.feasible_action_probs(h, t, impulses)
                cases[i]["tasks"].append(dict(
                    selected=int(np.argmax(scores[:121])), impulses=impulses, probs=scores, paths=[],
                    effective=model.inspect(h, t).effective_worlds))
            for a, j in enumerate(impulses):
                for i, h in enumerate(histories):
                    d, r = model.predict_task_outcome(h, t, j)
                    group = cases[i]["tasks"][k]
                    if (len(r.times_s) != 85 or r.x_mean_m[-1] != d.mean_m or
                            (t.wall_m is not None and group["probs"][a] > d.hit_wall_prob+1e-9)):
                        raise ValueError("Invalid public demo trajectory")
                    group["paths"].append(dict(
                        mean=np.round(r.x_mean_m, 7).tolist(), std=np.round(r.x_std_m, 7).tolist(),
                        lo=d.p05_m, hi=d.p95_m, contact=d.hit_wall_prob))
                if (a+1) % 40 == 0:
                    print(method, "free" if k else "wall", a+1, flush=True)
        out["models"][method] = cases
    return out


def build(folder, target):
    data = json.loads((folder/"demo.json").read_text(encoding="utf-8"))
    doc = Path(__file__).with_name("demo.template.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    with target.open("x", encoding="utf-8") as f:
        f.write(doc.replace("/*__DEMO__*/", encoded))
    print(target, target.stat().st_size)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    if args.html:
        build(args.folder, args.html)
    else:
        with (args.folder/"demo.partial").open("x", encoding="utf-8") as f:
            json.dump(example(args.folder/"model.npz"), f, allow_nan=False, separators=(",", ":"))
        (args.folder/"demo.partial").rename(args.folder/"demo.json")
