"""HW-05R shared helpers: strict output directories, digests, CSV/JSON writers, provenance.

Writes are always exclusive ('x'); an existing file or run directory is never overwritten.
hw05/ and results/hw05_02/ are read-only inputs; this module never writes there.
"""
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HW05_DIR = ROOT / 'hw05'
HW05R_DIR = ROOT / 'hw05r'
RESULTS_DIR = ROOT / 'results'
RUN_PREFIX = 'hw05r_'
SOURCE_DEFAULT = 'results/hw05_02'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_link(p):
    p = Path(p)
    if p.is_symlink():
        return True
    isjunction = getattr(os.path, 'isjunction', None)
    return bool(isjunction and isjunction(p))


def _rel_parts(rel):
    rel = str(rel).replace('\\', '/').strip('/')
    return [p for p in rel.split('/') if p]


def check_path(rel):
    """Resolve rel under ROOT; refuse links/junctions on every component. Returns Path."""
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError('project root required as working directory')
    parts = _rel_parts(rel)
    if not parts or '..' in parts or any(':' in p for p in parts):
        raise ValueError('plain project-relative path required')
    cur = ROOT
    for p in parts:
        cur = cur / p
        if is_link(cur):
            raise ValueError('path component is a link: ' + str(cur))
    return cur


def create_run(rel):
    """Create results/hw05r_<id> once. Refuses links, traversal, other prefixes and existing dirs."""
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError('project root required as working directory')
    parts = _rel_parts(rel)
    if len(parts) != 2 or parts[0] != 'results':
        raise ValueError('results/hw05r_<id> required')
    name = parts[1]
    if (not name.startswith(RUN_PREFIX) or name == RUN_PREFIX or Path(name).name != name
            or any(c in name for c in '/\\:')):
        raise ValueError('hw05r_ prefix and plain basename required')
    results = check_path('results')
    if not results.is_dir():
        raise ValueError('results directory missing')
    target = results / name
    if is_link(target):
        raise ValueError('directory link refused')
    if target.exists():
        raise ValueError('output exists: ' + rel)
    if target.resolve().parent != results.resolve():
        raise ValueError('output escapes results')
    target.mkdir(exist_ok=False)
    return target


def existing_run(rel):
    """Validate an existing results/hw05r_<id> directory (no links, no traversal)."""
    parts = _rel_parts(rel)
    if len(parts) != 2 or parts[0] != 'results' or not parts[1].startswith(RUN_PREFIX):
        raise ValueError('results/hw05r_<id> required')
    path = check_path(rel)
    if not path.is_dir():
        raise ValueError('run directory missing: ' + rel)
    if path.resolve().parent != (ROOT / 'results').resolve():
        raise ValueError('run directory escapes results')
    return path


def _default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError('not JSON serializable: %r' % type(obj))


def dump_json(path, obj):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False, default=_default)


def dump_jsonl(path, rows):
    with Path(path).open('x', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, ensure_ascii=False, default=_default) + '\n')


def dump_csv(path, fieldnames, rows):
    with Path(path).open('x', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fieldnames})


def write_text(path, text):
    with Path(path).open('x', encoding='utf8', newline='\n') as f:
        f.write(text)


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text('utf8').splitlines() if s.strip()]


def code_digests(dirpath=HW05_DIR, suffixes=('.py', '.json')):
    out = {}
    for p in sorted(Path(dirpath).glob('*')):
        if p.is_file() and p.suffix in suffixes:
            out[p.name] = sha(p)
    return out


def hw05r_digests():
    return code_digests(HW05R_DIR, ('.py', '.json', '.md'))


def env_snapshot(source_rel=SOURCE_DEFAULT, run_rel=''):
    src = ROOT / source_rel
    return {
        'python': sys.version,
        'numpy': np.__version__,
        'platform': platform.platform(),
        'cwd': str(Path.cwd()),
        'run_rel': run_rel,
        'source_rel': source_rel,
        'source_sha256': {
            'SHA256SUMS.txt': sha(src / 'SHA256SUMS.txt') if (src / 'SHA256SUMS.txt').is_file() else None,
            'frozen.json': sha(src / 'frozen.json') if (src / 'frozen.json').is_file() else None,
            'holdout.jsonl': sha(src / 'holdout.jsonl') if (src / 'holdout.jsonl').is_file() else None,
            'actions.jsonl': sha(src / 'actions.jsonl') if (src / 'actions.jsonl').is_file() else None,
        },
        'hw05_code_sha256': code_digests(),
        'hw05r_code_sha256': hw05r_digests(),
        'note': ('HW-05R reads hw05/ and results/hw05_02/ without modifying them; '
                 'all new outputs live under hw05r/ and results/hw05r_<id>/.'),
    }
