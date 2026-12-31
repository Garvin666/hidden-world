"""T2 reference table built entirely from V1's R3 training worlds."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from dev2_model.simulation import AXIS, PROBES, r1, r3
from .cases import KINDS, digest, save, train_split

QUANTILES = 9
REGULAR = (r3.J0, r3.L0)
MENU = (REGULAR,) + tuple((p.impulse_ns, p.wall_m) for p in PROBES)


@dataclass
class Reference:
    keys: np.ndarray
    bias: np.ndarray
    scale: np.ndarray
    sigma: np.ndarray
    bad: np.ndarray
    camera: np.ndarray
    x: np.ndarray
    touch: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            obj = cls(**dict(f))
        if obj.keys.tolist() != [w.key for w in train_split()["train"]]:
            raise ValueError("Unexpected reference split")
        return obj


def build(worlds, quantiles=QUANTILES):
    n = len(worlds)
    camera = np.zeros((n, len(MENU), quantiles))
    x = np.zeros((n, len(KINDS), len(AXIS), quantiles))
    touch = np.zeros_like(x, dtype=bool)
    zs = ndtri((np.arange(quantiles)+.5)/quantiles)
    # Jitter is applied deterministically before calling the original solver.
    rng = np.random.default_rng(19)
    count = 0
    for index, w in enumerate(worlds):
        p = w.params
        raw = dict(p, jit=0.)
        factors = 1 + zs*p["jit"]/100 if p["jit"] else [1.]
        for d, factor in enumerate(factors):
            for k, (j, wall) in enumerate(MENU):
                pos, _, _ = r3.simulate_slide_signed_240hz(
                    raw, r3.M0, raw["mu"], j*factor, wall, 2.5, rng)
                camera[index, k, d] = raw["bias"]+raw["scale"]*pos
                count += 1
            for kind, key in enumerate(KINDS):
                t, _ = w.task(key == "wall")
                for a, j in enumerate(AXIS):
                    pos, _, c = r1.simulate_slide_240hz(
                        raw, t.mass_kg, t.mu_base, j*factor, t.wall_m, t.deadline_s, rng)
                    x[index, kind, a, d] = pos
                    touch[index, kind, a, d] = c
                    count += 1
        if not p["jit"]:
            for arr in (camera, x, touch):
                arr[index, ..., 1:] = arr[index, ..., :1]
        if (index+1) % 32 == 0:
            print("Reference", index+1, "/", n, flush=True)
    def field(key):
        return np.array([w.params[key] for w in worlds])
    return Reference(np.array([w.key for w in worlds]), field("bias"), field("scale"),
                     field("sig"), field("glitch")/100, camera, x, touch), count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    path = ap.parse_args().folder
    path.mkdir(parents=True, exist_ok=False)
    ref, count = build(train_split()["train"])
    np.savez_compressed(path/"reference.npz", **vars(ref))
    save(path/"library.json", dict(calls=count, worlds=len(ref.keys), quantiles=QUANTILES,
                                   sha256=digest(path/"reference.npz"), code=digest(Path(__file__)),
                                   design=digest(Path(__file__).with_name("PROBES.md"))))
    print("Total R3 calls", count)
