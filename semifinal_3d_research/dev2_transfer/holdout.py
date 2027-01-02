"""Fresh paired worlds with the T2a reference and all ten policies locked."""
import argparse
import json
from pathlib import Path
import shutil

from .cases import create, digest, load_design, new_worlds, save
from .probe_decisions import predict
from .probe_inputs import generate

SEED = 621904


def prepare(root, workers=2):
    original, ref = root/"T1-main", root/"T2"
    source, second = root/"holdout-worlds", root/"holdout"
    run = load_design(original)
    old = set(run["worlds"])
    pool = new_worlds(SEED, run["size"])
    if old.intersection(w.key for w in pool):
        raise ValueError("Repeated worlds")
    seals = json.loads((ref/"choices-seal.json").read_text())
    here = Path(__file__).parent
    for name, expected in seals["files"].items():
        if digest(here/name) != expected:
            raise ValueError(f"Changed policy: {name}")
    if digest(here/"probe_inputs.py") != seals["inputs"]["code"]:
        raise ValueError("Changed observation stream")
    if digest(ref/"reference.npz") != seals["reference"]:
        raise ValueError("Changed reference library")
    second.mkdir(exist_ok=False)
    for name in ("reference.npz", "library.json"):
        shutil.copyfile(ref/name, second/name)
    save(second/"lock.json", dict(seed=SEED, n=len(pool), worlds=[w.key for w in pool],
                                  reference=seals["reference"], files=seals["files"],
                                  plan=digest(here/"HOLDOUT.md")))
    create(source, SEED, len(pool), workers)
    generate(source, second, workers)
    predict(source, second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    opt = parser.parse_args()
    prepare(opt.root, opt.workers)
