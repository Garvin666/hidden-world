"""Replay T2a policies using the public history and an isolated probe reader."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from contracts.interface_v1 import HistoryStep, TaskSpec
from .bank import Reference
from .cases import ENGINES, KINDS, digest, load_design, read_rows, save, save_rows
from .probes import POLICIES, Planner


class Reader:
    def __init__(self, data, engine):
        self._table = data[engine]
        self.used = []

    def __call__(self, slot, choice):
        if slot != len(self.used) or slot >= 2 or choice not in range(5) or choice in self.used:
            raise ValueError("Invalid T2 probe request")
        self.used.append(choice)
        return self._table[slot][choice]


def decisions(public, private, planner, menu):
    if public["i"] != private["i"]:
        raise ValueError("Observation order mismatch")
    for en in ENGINES:
        regular = tuple(HistoryStep(**s) for s in public[en][:2])
        for kind in KINDS:
            task = TaskSpec(**public["tasks"][kind])
            belief = planner.condition(regular, task)
            for policy in POLICIES:
                reader = Reader(private, en)
                d = planner.decide(belief, policy, reader, menu)
                if d["n"] != len(reader.used) or [s["probe"] for s in d["steps"]] != reader.used:
                    raise ValueError("Probe budget mismatch")
                yield dict(i=public["i"], engine=en, kind=kind, mode=policy, **d)


def predict(source, folder):
    d = load_design(source)
    ref_path = folder/"reference.npz"
    spec = json.loads((folder/"library.json").read_text())
    seals = json.loads((folder/"probe-inputs.json").read_text())
    root = Path(__file__).parent
    if (seals["source"] != digest(source/"inputs.json") or
            seals["private"] != digest(folder/"private.jsonl") or spec["sha256"] != digest(ref_path)
            or spec["design"] != digest(root/"PROBES.md")):
        raise ValueError("Input integrity failure")
    library = Reference.load(ref_path)
    if set(library.keys) & set(d["worlds"]):
        raise ValueError("Test world in the bank")
    planner = Planner(library)
    def generate():
        menu_rng = np.random.default_rng(99413)
        counter = 0
        for row, private in zip(read_rows(source/"public.jsonl"),
                                read_rows(folder/"private.jsonl"), strict=True):
            if row["i"] != counter:
                raise ValueError("Non-sequential input")
            menu = tuple(map(int, menu_rng.choice(5, 2, replace=False)))
            yield from decisions(row, private, planner, menu)
            counter += 1
            if counter % 32 == 0:
                print("Decided", counter, flush=True)
        if counter != d["size"]:
            raise ValueError("Missing observations")
    save_rows(folder/"choices.jsonl", generate())
    save(folder/"choices-seal.json", dict(inputs=seals, reference=spec["sha256"],
                                           decisions=digest(folder/"choices.jsonl"),
                                           files={f: digest(root/f) for f in [
                                               "PROBES-A.md", "probes.py", "probe_decisions.py"]}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    predict(args.source, args.folder)
