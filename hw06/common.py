"""HW-06 shared helpers: strict project-relative paths, exclusive writes, read-only digests.

All writes use exclusive mode ('x') so existing runs and evidence are never overwritten.
hw04/, hw05/, hw05r/, results/hw05_02/, results/hw05r_02/ and v0.1 files are read-only.
"""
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
HW06_DIR = ROOT / 'hw06'
RESULTS_DIR = ROOT / 'results'
RUN_PREFIX = 'hw06_'
SOURCE_HW05R_METRICS = 'results/hw05r_02/metrics.json'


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
    """Resolve rel under ROOT; refuse links/junctions/traversal/drive letters."""
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError('project root required as working directory')
    s = str(rel)
    if not s or os.path.isabs(s) or ':' in s:
        raise ValueError('plain project-relative path required: ' + s)
    parts = _rel_parts(s)
    if not parts or '..' in parts:
        raise ValueError('traversal refused: ' + s)
    cur = ROOT
    for p in parts:
        cur = cur / p
        if is_link(cur):
            raise ValueError('path component is a link: ' + str(cur))
    if not str(cur.resolve()).startswith(str(ROOT.resolve())):
        raise ValueError('path escapes project root: ' + s)
    return cur


def create_run(rel):
    """Create results/hw06_<id> once. Refuses links, traversal, other prefixes and existing dirs."""
    parts = _rel_parts(rel)
    if len(parts) != 2 or parts[0] != 'results':
        raise ValueError('results/hw06_<id> required')
    name = parts[1]
    if (not name.startswith(RUN_PREFIX) or name == RUN_PREFIX or Path(name).name != name
            or any(c in name for c in '/\\:')):
        raise ValueError('hw06_ prefix and plain basename required')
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
    """Validate an existing results/hw06_<id> directory."""
    parts = _rel_parts(rel)
    if len(parts) != 2 or parts[0] != 'results' or not parts[1].startswith(RUN_PREFIX):
        raise ValueError('results/hw06_<id> required')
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


def write_text(path, text):
    with Path(path).open('x', encoding='utf8', newline='\n') as f:
        f.write(text)


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text('utf8').splitlines() if s.strip()]


def dir_digests(dirpath, suffixes=('.py', '.json', '.md')):
    out = {}
    for p in sorted(Path(dirpath).glob('*')):
        if p.is_file() and p.suffix in suffixes:
            out[p.name] = sha(p)
    return out


def protected_digests():
    """Digests of key read-only files/dirs that HW-06 must never alter."""
    out = {
        'hw05': dir_digests(HW05_DIR, ('.py', '.json')),
        'hw05r': dir_digests(HW05R_DIR, ('.py', '.json')),
        'hw04_world': sha(ROOT / 'hw04/world.py') if (ROOT / 'hw04/world.py').is_file() else None,
        'hw05r_02_metrics': sha(ROOT / SOURCE_HW05R_METRICS) if (ROOT / SOURCE_HW05R_METRICS).is_file() else None,
        'hw05r_02_sums': sha(ROOT / 'results/hw05r_02/SHA256SUMS.txt') if (ROOT / 'results/hw05r_02/SHA256SUMS.txt').is_file() else None,
        'v01_html': sha(ROOT / 'HiddenWorld.html') if (ROOT / 'HiddenWorld.html').is_file() else None,
        'v01_zip': sha(ROOT / '交付/LATENT-HIDDEN-WORLD-v0.1.zip') if (ROOT / '交付/LATENT-HIDDEN-WORLD-v0.1.zip').is_file() else None,
        'readme': sha(ROOT / 'README.md') if (ROOT / 'README.md').is_file() else None,
        'memory': sha(ROOT / '项目记忆.md') if (ROOT / '项目记忆.md').is_file() else None,
        'agents': sha(ROOT / 'AGENTS.md') if (ROOT / 'AGENTS.md').is_file() else None,
        'claude': sha(ROOT / 'CLAUDE.md') if (ROOT / 'CLAUDE.md').is_file() else None,
    }
    return out


def env_snapshot(run_rel=''):
    return {
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'os': platform.system(),
        'release': platform.release(),
        'machine': platform.machine(),
        'run_rel': run_rel,
        'hw06_code_sha256': dir_digests(HW06_DIR, ('.py', '.json')),
        'protected_sha256': protected_digests(),
        'note': ('Sanitized environment snapshot (no host user name or private paths). '
                 'hw04/, hw05/, hw05r/, results/hw05_02/, results/hw05r_02/ and v0.1 are read-only.'),
    }
