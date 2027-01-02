"""Compare completed fixed-history runs; no reads from held-out test worlds."""
import argparse
import json
from pathlib import Path
from .experiment import save
from .scoring import paired_interval
from .simulation import split_worlds, manifest


def compare(directory):
    def read(stem):
        return json.loads((directory / (stem+".json")).read_text(encoding="utf-8"))

    config = read("analytic")
    splits = split_worlds(config["seed"], config["train"], config["validation"])
    if read("manifest") != manifest(splits):
        raise ValueError("generator or manifest changed")
    worlds = splits["validation"]
    keys = {(i, wall, n) for i, w in enumerate(worlds) for n in range(3)
            for wall in ((True, False) if w.group == "P4_cancel_tilt" else (True,))}

    def index(mode):
        header = read(mode)
        for field in ("seed", "train", "validation", "protocol"):
            if header[field] != config[field]:
                raise ValueError(f"unmatched {field}")
        rows = read(mode+"-rows")
        result = {(r["world_index"], r["wall"], r["probes"]): r for r in rows}
        if len(result) != len(rows) or result.keys() != keys:
            raise ValueError(f"duplicate or missing case: {mode}")
        return result

    base = index("analytic")
    output = {}
    for mode in ("residual", "direct", "mlp"):
        candidate = index(mode)
        groups = {}
        for n in range(3):
            pairs = {}
            for key in sorted(keys):
                if key[2] != n:
                    continue
                a, b = candidate[key], base[key]
                if any(a[k] != b[k] for k in ("labels", "x", "y", "contact")):
                    raise ValueError(f"different simulation: {mode}, {key}")
                w = worlds[key[0]]
                pairs.setdefault((w.group, w.key), []).append(a["u_net"]-b["u_net"])
            groups[str(n)] = paired_interval(pairs)
        output[mode+"_minus_analytic"] = groups
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    save(args.directory / "paired.json", compare(args.directory))
