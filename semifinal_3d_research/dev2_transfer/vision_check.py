"""Replay sealed scalar observations through the unmodified, synthetic overhead CV frontend.

No decision model is run. In particular, invalid reads do not change archived actions.
Run in a Python environment with NumPy and OpenCV. No MuJoCo or PyTorch is needed.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contracts.interface_v1 import FrameMeta, HistoryStep, validate_cv_observation
from dev2_model.model import encode
from dev2_model.simulation import PROBES, r1, r3
from .cases import ENGINES, KINDS, digest, load_design, new_worlds, read_rows, save


FIELDS = {"default": (-.45, 1.05), "wide": (-.85, 1.20)}
STEPS = ("regular_1", "regular_2", "reverse_50", "forward_75")
BATCHES = (("T1-main", "T2"), ("holdout-worlds", "holdout"))


@dataclass(frozen=True)
class Receipt:
    event: str
    index: int
    phase: str
    impulse: float
    wall: float | None


class History:
    """An offline receipt check. Never convert missing pixels to a zero reading."""
    def __init__(self):
        self.seen = {}
        self.frames = {}
        self.valid = []
        self.paid = 0

    def consume(self, receipt, frame, obs):
        validate_cv_observation(obs)
        if frame.frame_id != obs.frame_id or frame.phase != receipt.phase:
            raise ValueError("Wrong frame association")
        if not obs.valid and obs.y_hat_m is not None:
            raise ValueError("Invalid reading with nonempty position")
        if self.frames.setdefault(obs.frame_id, receipt.event) != receipt.event:
            raise ValueError("One frame used for two actions")
        if receipt.event in self.seen:
            if self.seen[receipt.event] != receipt:
                raise ValueError("Conflicting action receipt")
            return
        if receipt.index != len(self.seen) or receipt.phase not in ("regular", "probe"):
            raise ValueError("Missing action receipt")
        self.seen[receipt.event] = receipt
        self.paid += int(receipt.phase == "probe")
        if obs.valid:
            # For this layout test the target is the supplied camera coordinate.
            # sigma_cv_m describes image localization only, not the upstream sensor.
            self.valid.append(HistoryStep(receipt.index, receipt.phase, receipt.impulse,
                                          receipt.wall, obs.y_hat_m, obs.sigma_cv_m))


def image_read(frontend, png, position, phase, wall, uid, occluded=False):
    from cv_pipeline.overhead_renderer import render_overhead_frame, save_bgr_image
    image = render_overhead_frame(x_cam_m=position, wall_m=wall, cal=frontend.cal,
                                  occluded=occluded)
    save_bgr_image(png, image)
    frame = FrameMeta(uid, phase, 2.50, image_path=png.name)
    return frame, frontend.localize(frame)


def stats(pairs, cal):
    """Only valid frames enter the localization errors. Keep failures in all rates."""
    if not pairs:
        return {"frames": 0}
    errors = [abs(y-o.y_hat_m)*1000 for y, o in pairs if o.valid]
    reasons = Counter(o.reason for _, o in pairs if not o.valid)
    return dict(frames=len(pairs), valid=len(errors), invalid=sum(reasons.values()),
                reasons=dict(reasons), valid_rate=len(errors)/len(pairs),
                out_of_calibration=sum(not cal.x_min_m <= y <= cal.x_max_m for y, _ in pairs),
                center_outside=sum(not 105 <= cal.m_to_px(y) <= 1175 for y, _ in pairs),
                min_m=min(y for y, _ in pairs), max_m=max(y for y, _ in pairs),
                mae_mm=float(np.mean(errors)) if errors else None,
                max_abs_mm=max(errors, default=None),
                p95_abs_mm=float(np.quantile(errors, .95)) if errors else None)


def noise_at_reverse(w):
    """Scoring-side only. Remove the original additive noise, retaining scale and offset."""
    rng = np.random.default_rng([w.seed, 2])
    for _ in range(3):
        rng.normal()  # Each of these three commands is nonzero and consumes one jitter.
        noise = r1.observe(0., w.params, rng) - w.params["bias"]
    return float(noise)


def load_batch(root, source, archive):
    p, q = root/source, root/archive
    d = load_design(p)
    h = json.loads((q/"choices-seal.json").read_text())
    if (h["inputs"]["source"] != digest(p/"inputs.json") or
            h["decisions"] != digest(q/"choices.jsonl")):
        raise ValueError("Mismatched choice logs")
    worlds = new_worlds(d["seed"], d["size"])
    if ([w.key for w in worlds] != d["worlds"] or
            any(digest(Path(m.__file__)) != d["train"]["sources"][Path(m.__file__).name]
                for m in (r1, r3))):
        raise ValueError("Mismatched world generator")
    public = list(read_rows(p/"public.jsonl"))
    if [r["i"] for r in public] != list(range(d["size"])):
        raise ValueError("Missing or duplicated observations")
    choices = {}
    for row in read_rows(q/"choices.jsonl"):
        if row["mode"] != "voi2":
            continue
        key = row["engine"], row["i"], row["kind"]
        seq = tuple((s["probe"], s["y"]) for s in row["steps"])
        if (key in choices or len(seq) != row["n"] or len(seq) > 2 or
                len({i for i, y in seq}) != len(seq) or
                any(i not in range(5) or not math.isfinite(y) for i, y in seq)):
            raise ValueError("Invalid archived path")
        choices[key] = seq
    if set(choices) != {(e, i, k) for e in ENGINES for i in range(len(worlds)) for k in KINDS}:
        raise ValueError("Incomplete archived paths")
    return dict(source=source, worlds=worlds, public=public, choices=choices,
                inputs=digest(p/"inputs.json"), actions=h["decisions"])


def check_one(batch, engine, label, tmp):
    from cv_pipeline import OverheadCVFrontend, TrackCalibration

    lo, hi = FIELDS[label]
    cal = TrackCalibration(x_min_m=lo, x_max_m=hi)
    if label == "default" and cal != TrackCalibration():
        raise ValueError("The teammate's default calibration changed")
    frontend = OverheadCVFrontend(cal, base_dir=tmp)
    png = tmp/"frame.png"
    fixed, groups, adaptive = defaultdict(list), defaultdict(list), defaultdict(list)
    failed, lost_paths = [], 0
    n_images, wall_errors = 0, 0
    for row, world in zip(batch["public"], batch["worlds"], strict=True):
        seen = {}

        def read(y, phase, wall):
            nonlocal n_images
            key = (y, phase, wall)
            if key not in seen:
                n_images += 1
                seen[key] = image_read(frontend, png, y, phase, wall, f"f{n_images:06}")
            return seen[key]

        steps = [HistoryStep(**s) for s in row[engine]]
        history = History()
        for i, (name, s) in enumerate(zip(STEPS, steps, strict=True)):
            if (s.step_idx != i or s.phase != ("regular" if i < 2 else "probe") or
                    s.wall_m != (.55 if i < 2 else None) or
                    s.impulse_ns != (3.3, 3.3, PROBES[1].impulse_ns, PROBES[4].impulse_ns)[i]):
                raise ValueError("Unexpected fixed history")
            y = s.y_obs_m
            frame, obs = read(y, s.phase, s.wall_m)
            action = Receipt(f"a{i}", i, s.phase, s.impulse_ns, s.wall_m)
            history.consume(action, frame, obs)
            history.consume(action, frame, obs)  # Redelivery must not double charge.
            fixed[name].append((y, obs))
            wall_errors += int(obs.wall_detected != (s.wall_m is not None))
            if not obs.valid:
                failed.append(dict(i=row["i"], step=i, reason=obs.reason))
            if i == 2:
                groups[world.group].append((y, obs))
                clean = y-noise_at_reverse(world)
                fixed["reverse_before_noise"].append((clean, read(clean, "probe", None)[1]))
        if history.paid != 2 or len(history.valid) != sum(fixed[name][-1][1].valid for name in STEPS):
            raise ValueError("Incorrect handling of failed or duplicated observations")
        encode(history.valid)  # Contract smoke only. No input to a fitted neural model.
        for kind in KINDS:
            path = batch["choices"][engine, row["i"], kind]
            lost = False
            for a, y in path:
                obs = read(y, "probe", None)[1]
                adaptive[str(a)].append((y, obs))
                lost |= not obs.valid
            lost_paths += int(lost)
    n = len(batch["public"])
    return dict(source=batch["source"], engine=engine, field=label, worlds=n,
                unique_pngs=n_images, fixed={k: stats(v, cal) for k, v in fixed.items()},
                all_fixed=stats([x for key in STEPS for x in fixed[key]], cal),
                reverse_by_group={k: stats(v, cal) for k, v in groups.items()},
                fixed_failures=failed, fixed_issued_probes=n*2,
                fixed_wall_flag_errors=wall_errors,
                voi2=dict(tasks=2*n, paths_with_invalid_probe=lost_paths,
                          probes=stats([x for xs in adaptive.values() for x in xs], cal),
                          per_probe={str(k): stats(adaptive[str(k)], cal) for k in range(5)}))


def run(root, target, workers=3):
    import cv2
    import cv_pipeline
    cv2.setNumThreads(1)
    if target.exists():
        raise FileExistsError(target)
    batches = [load_batch(root, *args) for args in BATCHES]
    ids = [w.key for b in batches for w in b["worlds"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Batches overlap")
    jobs = [(b, e, f) for b in batches for e in ENGINES for f in FIELDS]

    def worker(job):
        with TemporaryDirectory(prefix="vision_", dir=target.parent) as tmp:
            result = check_one(*job, Path(tmp))
            print(result["source"], result["engine"], result["field"],
                  "invalid reverse", result["fixed"]["reverse_50"]["invalid"],
                  "images", result["unique_pngs"], flush=True)
            return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = list(pool.map(worker, jobs))
    cv = Path(cv_pipeline.__file__).parent
    files = [Path(__file__), cv/"cv_frontend.py", cv/"overhead_renderer.py"]
    save(target, dict(cv2=cv2.__version__, numpy=np.__version__, fields=FIELDS,
                      sources={f.name: digest(f) for f in files},
                      batches=[{k: b[k] for k in ("source", "inputs", "actions")} for b in batches],
                      results=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.root, args.target, args.workers)
