"""Shared utilities for the public dev1_core_algo snapshot (IO, hashing, binomial bounds, bootstrap)."""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

R_DIR = Path(__file__).resolve().parent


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
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_jsonl(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        for r in rows:
            f.write(canonical_json(r) + '\n')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def refuse_exists(path):
    if Path(path).exists():
        raise SystemExit(f'refusing to overwrite existing output: {path}')


# ---------------------------------------------------------------- exact binomial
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
    """One-sided Clopper-Pearson upper bound; 1.0 for n=0 or k>=n."""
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


def binom_lower(k, n, conf=0.95):
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return float((1.0 - conf) ** (1.0 / n))
    alpha = 1.0 - conf
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if 1.0 - binom_cdf(k - 1, n, mid) > alpha:
            hi = mid
        else:
            lo = mid
    return lo


def cluster_bootstrap_ci(rows, stat_fn, n_boot=5000, alpha=0.05, seed=20261231, two_sided=True):
    """Resample whole families within each seed stratum."""
    if not rows:
        return {'point': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n_boot': int(n_boot)}
    seeds = sorted({int(r['seed']) for r in rows})
    fams = {}
    for s in seeds:
        ids = sorted({r['family_id'] for r in rows if int(r['seed']) == s})
        by = {fid: [r for r in rows if int(r['seed']) == s and r['family_id'] == fid] for fid in ids}
        fams[s] = (ids, by)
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


def paired_bootstrap_ci(rows, contrast_fn, n_boot=5000, alpha=0.05, seed=20261231, two_sided=True):
    """rows carry seed/family_id; contrast_fn(row)->float; family-cluster paired bootstrap."""
    agg = {}
    for r in rows:
        k = (int(r['seed']), r['family_id'])
        a = agg.setdefault(k, [0.0, 0])
        a[0] += float(contrast_fn(r))
        a[1] += 1
    out = [{'seed': s, 'family_id': fid, 'sum': v[0], 'n': v[1]} for (s, fid), v in sorted(agg.items())]
    return cluster_bootstrap_ci(out, lambda rs: sum(x['sum'] for x in rs) / max(1, sum(x['n'] for x in rs)),
                               n_boot=n_boot, alpha=alpha, seed=seed, two_sided=two_sided)


def mean(vals):
    vals = list(vals)
    return float(sum(vals) / len(vals)) if vals else float('nan')


def parse_args_common(ap):
    ap.add_argument('--out', default=None)
    return ap
