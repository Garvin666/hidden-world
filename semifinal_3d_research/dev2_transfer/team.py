"""Small, offline T4 entry point for Dev 1 and Dev 3. No evaluation data is read."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from pathlib import Path

from contracts.interface_v1 import (CVObservation, FrameMeta, HistoryStep, SCHEMA_VERSION,
                                    validate_cv_observation)
from .adapter import PublicWorldModel
from .rollout_model import observed, probe_index

KIT = Path(__file__).resolve().parent / "kit"
MODEL_SHA256 = "9c08e8f0c105efae6202f497deacf9a9e4b994e408ea92d7466f857c2fb2378d"


def verified_bundle():
    path = KIT / "world_model_weights.npz"
    if sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Unexpected T4 model. Restore dev2_transfer/kit/world_model_weights.npz from this commit.")
    return path


def load_model(*, method):
    """Use one explicitly selected model throughout a session."""
    return PublicWorldModel(verified_bundle(), method=method)


def from_ledger(history, *, regular_wall_m: float | None) -> tuple[HistoryStep, ...]:
    """Use the actual public regular-action setup when Q6 receipts omit the wall.

    The caller must confirm the same wall on all regular actions. Never infer it
    from CV positions or task geometry. Keep the ledger and its total sigma intact.
    """
    if regular_wall_m != .55:
        raise ValueError("T4 requires a confirmed 0.55 m wall on the regular actions")
    result = []
    for step in history:
        if step.phase == "regular":
            if step.wall_m is not None and step.wall_m != regular_wall_m:
                raise ValueError("Regular wall conflicts with the action record")
            step = replace(step, wall_m=regular_wall_m)
        result.append(step)
    observed(result)  # Reject unsupported actions, probe repeats, order or window size.
    return tuple(result)


def frame_to_step(frame: FrameMeta, obs: CVObservation, *, step_idx: int, phase: str,
                  impulse_ns: float, wall_m: float | None, sigma_obs_m: float | None) -> HistoryStep | None:
    """Convert one final, already de-duplicated observation. The caller owns billing and event IDs.

    sigma_obs_m is the total observed standard deviation, in metres. Pass None for
    an invalid reading. Never infer the total sensor error from confidence.
    """
    validate_cv_observation(obs)
    if frame.frame_id != obs.frame_id or frame.phase != phase or phase not in ("regular", "probe"):
        raise ValueError("Mismatched frame, observation or event phase")
    if type(step_idx) is not int or step_idx < 0:
        raise ValueError("Invalid step index")
    if (not isinstance(impulse_ns, (float, int)) or isinstance(impulse_ns, bool)
            or not math.isfinite(impulse_ns)):
        raise ValueError("Invalid impulse")
    if phase == "regular":
        if wall_m != .55 or abs(impulse_ns - 3.3) > 1e-6:
            raise ValueError("Unsupported T4 regular action")
    else:
        if wall_m is not None:
            raise ValueError("T4 probes must be wall-free")
        probe_index(impulse_ns)
    if not obs.valid:
        if obs.y_hat_m is not None:
            raise ValueError("An invalid frame must not carry a position")
        return None
    if (not isinstance(sigma_obs_m, (float, int)) or isinstance(sigma_obs_m, bool)
            or not math.isfinite(sigma_obs_m) or sigma_obs_m <= 0):
        raise ValueError("Supply the total positive observation sigma in metres")
    return HistoryStep(step_idx, phase, impulse_ns, wall_m, obs.y_hat_m, sigma_obs_m)


def check_kit():
    from .check_handoff import check
    path = verified_bundle()
    src = KIT.parents[1] / "integration" / "examples.json"
    cases = json.loads(src.read_text(encoding="utf-8"))["cv_cases"]
    steps = []
    for case in cases:
        frame = FrameMeta(**case["frame"])
        obs = CVObservation(**case["observation"])
        # These three independent synthetic inputs define sigma_cv_m as total error.
        step = frame_to_step(frame, obs, step_idx=0, phase="regular", impulse_ns=3.3,
                             wall_m=.55, sigma_obs_m=obs.sigma_cv_m if obs.valid else None)
        delta = [asdict(step)] if step is not None else []
        if delta != case["history_delta"]:
            raise ValueError("CV history mismatch")
        steps.append(dict(frame_id=frame.frame_id, history_delta=delta))
    rows = [check(path, m) for m in ("neural", "likelihood")]
    return dict(schema=SCHEMA_VERSION, model_sha256=MODEL_SHA256, cv_cases=steps, models=rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write predictions to a new JSON file")
    args = parser.parse_args()
    data = check_kit()
    for row in data["models"]:
        print("OK", row["model_id"], "85 frames, 121 actions, wall + free, unsupported goal blocked")
    print("OK", data["schema"], "CV history lengths", [len(c["history_delta"]) for c in data["cv_cases"]])
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(data, file, allow_nan=False, indent=2)
            file.write("\n")
