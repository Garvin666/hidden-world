"""Create an unused T3 directory and record the protocol and split digests."""
from argparse import ArgumentParser
from pathlib import Path
from .cases import create, digest, load_design, new_worlds, save


def prepare(source, folder, workers=3):
    d = load_design(source)
    if d["seed"] != 621903 or d["size"] != 384:
        raise ValueError("Use the T1 development batch")
    keys = set(d["worlds"]) | {w.key for w in new_worlds(621904, 384)}
    fresh = new_worlds(621905, 384)
    if len(keys | {w.key for w in fresh}) != 1152:
        raise ValueError("Overlapping calibration and assessment samples")
    create(folder, seed=621905, size=384, workers=workers)
    save(folder/"plan.json", dict(seed=621905, training_inputs=digest(source/"inputs.json"),
        plan=digest(Path(__file__).with_name("T3.md")), input=digest(folder/"inputs.json")))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare(args.source, args.folder, args.workers)
