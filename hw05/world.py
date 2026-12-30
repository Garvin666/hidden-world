"""Ground truth for HW-05: only for instrument simulation and retrospective scoring.

Policy modules (belief, design, repair, evaluate's controllers) must not import this file.
"""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np
import hw04.world as _hw04

from .config import (ROOT, CFG, G, M0, MU0, E0, E1, L0, J0, LIGHT, HEAVY,
                     MOVE_LOW, MOVE_HIGH, SIGMA, READ_TIME, TERM_WALL, TERM_TIME, TOL, IMPULSES)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_link(p):
    p = Path(p)
    if p.is_symlink():
        return True
    isjunction = getattr(os.path, 'isjunction', None)
    return bool(isjunction and isjunction(p))


def output(name, root=None):
    """Create a fresh hw05_* output directory. Refuses links, traversal, non-hw05 names and existing dirs."""
    root = Path(root) if root is not None else ROOT
    root = root.resolve()
    if Path.cwd().resolve() != root:
        raise ValueError('project root required as working directory')
    if (not isinstance(name, str) or not name.startswith('hw05_') or name == 'hw05_'
            or Path(name).name != name or any(c in name for c in '/\\:')):
        raise ValueError('hw05_ prefix and plain basename required')
    results = root / 'results'
    if not results.is_dir() or _is_link(results):
        raise ValueError('results directory missing or is a link')
    target = results / name
    if _is_link(target):
        raise ValueError('directory link refused')
    if target.exists():
        raise ValueError('output exists')
    if target.resolve().parent != results.resolve():
        raise ValueError('output escapes results')
    target.mkdir(exist_ok=False)
    return target


def dump(path, obj):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False,
                  default=lambda x: x.tolist())


def dump_jsonl(path, rows):
    with Path(path).open('x', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, ensure_ascii=False,
                               default=lambda x: x.tolist()) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text('utf8').splitlines() if s.strip()]


def old_files():
    """Digest of every pre-HW-05 project file. HW-05 code, outputs and report are excluded."""
    out = {}
    skip_dirs = {'hw05', '__pycache__', '.git', '.workbuddy', 'node_modules'}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        parts = rel.split('/')
        if parts[0] in skip_dirs or any(x == '__pycache__' for x in parts):
            continue
        if parts[0] == 'results' and len(parts) > 1 and parts[1].startswith('hw05_'):
            continue
        if parts[0] == '研究' and (parts[-1].startswith('HW05') or parts[-1].startswith('HW05')):
            continue
        out[rel] = sha(p)
    return out


def env_snapshot():
    return {
        'python': sys.version,
        'numpy': np.__version__,
        'platform': platform.platform(),
        'cwd': str(Path.cwd()),
        'protocol_sha256': sha(ROOT / 'hw05/protocol.json'),
        'old_files': old_files(),
    }


def create_run(rel):
    """audit entry: rel must be 'results/hw05_<id>'. Writes env.json and returns the path."""
    rel = str(rel).replace('\\', '/').rstrip('/')
    if not rel.startswith('results/'):
        raise ValueError('results/hw05_<id> required')
    path = output(rel.split('/', 1)[1])
    dump(path / 'env.json', env_snapshot())
    return path


# ---------------------------------------------------------------- physics truth

def law(e):
    return (0.0, 1.0, 'constant', float(e), float(e))


def motion(m, mu, e, impulse, wall, t):
    """Truth trajectory via HW-04 motion with a constant restitution law."""
    return _hw04.motion(m, mu, law(e), impulse, wall, t)


def free_stop(m, mu, impulse):
    return np.asarray(impulse, dtype=float) ** 2 / (2 * m * m * mu * G)


def stop_point(m, mu, e, impulse, wall):
    """Position at t=20 s (terminal rest point) and hit flag."""
    x, hit, _, _ = motion(m, mu, e, impulse, wall, READ_TIME)
    return x, hit


def stop_one(m, mu, e, impulse, wall):
    x, hit = stop_point(m, mu, e, impulse, wall)
    return float(np.ravel(x)[0]), bool(np.ravel(hit)[0])


def terminal(m, mu, e, impulses, goal):
    x, hit, _, _ = motion(m, mu, e, impulses, TERM_WALL, TERM_TIME)
    ok = hit & (np.abs(x - goal) <= TOL)
    return x, hit, ok


def camera(cause, e0, e1, L0v):
    """Camera map y = a + s*x. Only S drifts; scale centre fixed at the old wall L0."""
    if cause == 'S':
        s = (e1 / e0) ** 2
        return L0v * (1.0 - s), s
    return 0.0, 1.0


def true_e(cause, e0, e1):
    return e1 if cause == 'W' else e0


def anomaly_offset(m, mu, e0, e1, L0v):
    """Matched O offset: makes the first reading equal to the W/S first reading."""
    x1, _ = stop_point(m, mu, e1, J0, L0v)
    x0, _ = stop_point(m, mu, e0, J0, L0v)
    return float(x1 - x0)


def reading_noiseless(m, mu, e0, e1, L0v, cause, wall, impulse, first=False, natural=None):
    """Return (true world x, noiseless sensor reading) for an impact reading."""
    e = true_e(cause, e0, e1)
    x, hit = stop_point(m, mu, e, impulse, wall)
    x = float(x)
    hit = bool(hit)
    if not hit:
        raise ValueError('impulse does not reach the wall')
    a, s = camera(cause, e0, e1, L0v)
    y = a + s * x
    if cause == 'O' and first:
        off = anomaly_offset(m, mu, e0, e1, L0v) if natural is None else float(natural)
        y += off
    return x, float(y)


def calibrate_noiseless(cause, e0, e1, L0v):
    """Static known origin x=0 read through the camera. Returns (world 0.0, y)."""
    a, s = camera(cause, e0, e1, L0v)
    return 0.0, float(a)


def observe(mean, noise):
    return float(mean + noise)
