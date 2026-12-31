"""Shared utilities for Q3 (dev1_recheck_03). Dev-only run; no formal sealed evaluation."""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

R_DIR = Path(__file__).resolve().parent
P_DIR = R_DIR.parents[1]          # .../HIDDEN-WORLD
Q_DIR = R_DIR.parent / 'dev1_recheck_01'
Q2_DIR = R_DIR.parent / 'dev1_recheck_02'
Q3_DIR = R_DIR.parent / 'dev1_recheck_03'


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def read_jsonl(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path, rows, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'w' if overwrite else 'x'
    with open(path, mode, encoding='utf-8') as f:
        for r in rows:
            f.write(canonical_json(r) + '\n')


def write_json(path, obj, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 'w' if overwrite else 'x'
    with open(path, mode, encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')


def write_text(path, text, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w' if overwrite else 'x', encoding='utf-8') as f:
        f.write(text)


def refuse_exists(path):
    if Path(path).exists():
        raise SystemExit(f'refusing to overwrite existing output: {path}')


# ---------------- exact binomial bounds
def binom_cdf(k, n, p):
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return min(1.0, total)


def binom_upper(k, n, conf=0.95):
    if n <= 0 or k >= n:
        return 1.0
    alpha = 1.0 - conf
    lo, hi = k / n, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def zero_event_n(conf=0.95, upper=0.01):
    """Minimum n s.t. one-sided Clopper-Pearson upper bound with 0 events <= upper."""
    n = 1
    while binom_upper(0, n, conf) > upper:
        n += 1
    return n


# ---------------- family-cluster bootstrap
def cluster_bootstrap_ci(rows, stat_fn, n_boot=5000, alpha=0.05, seed=20261231, two_sided=True):
    if not rows:
        return {'point': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n_boot': int(n_boot)}
    seeds = sorted({int(r['seed']) for r in rows})
    fams = {}
    for s in seeds:
        by = {}
        for r in rows:
            if int(r['seed']) == s:
                by.setdefault(r['family_id'], []).append(r)
        fams[s] = (sorted(by), by)
    point = float(stat_fn(rows))
    rng = np.random.default_rng(int(seed))
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = []
        for s in seeds:
            ids, by = fams[s]
            k = len(ids)
            idx = rng.integers(0, k, size=k)
            for j in idx:
                sample.extend(by[ids[int(j)]])
        vals[b] = float(stat_fn(sample))
    if two_sided:
        lo = float(np.quantile(vals, alpha / 2.0))
        hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    else:
        lo = float(np.quantile(vals, alpha))
        hi = float(np.quantile(vals, 1.0 - alpha))
    return {'point': point, 'lo': lo, 'hi': hi, 'n_boot': int(n_boot)}


def mean(vals):
    vals = list(vals)
    return float(sum(vals) / len(vals)) if vals else float('nan')
