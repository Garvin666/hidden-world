#!/usr/bin/env python
"""HW-08 independent audit: verify freeze, recompute every table from per-episode logs.

Usage (from project root):
  python -B -X utf8 tasks/HW08_01/audit.py --verify
Exit code 0 only if every check passes and all recomputed counts match with zero differences.
Writes results/evaluate/audit.json exclusively (a second run verifies the existing report).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
ROOT = R.parents[1]
if str(R) not in sys.path:
    sys.path.insert(0, str(R))
import world as W  # noqa: E402
import run as RUN  # noqa: E402

EVAL = R / 'results' / 'evaluate'


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text('utf8'))


def read_jsonl(p):
    return [json.loads(s) for s in Path(p).read_text('utf8').splitlines() if s.strip()]


def wilson_ind(k, n):
    if n == 0:
        return {'n': 0, 'k': 0, 'rate': None, 'lo': None, 'hi': None}
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return {'n': int(n), 'k': int(k), 'rate': float(p),
            'lo': float(max(0.0, c - h)), 'hi': float(min(1.0, c + h))}


def recompute_tables(rows):
    """Independent loop-based recomputation of every reported table."""
    out = {}
    methods = sorted(set(r['method'] for r in rows))
    groups = list(W.GROUPS)
    seeds = sorted(set(r['seed'] for r in rows))
    for m in methods:
        rs = [r for r in rows if r['method'] == m]
        d = {'n': len(rs), 'overall': {}, 'by_group': {}, 'by_seed': {}, 'by_seed_group': {},
             'high_conf_bu': {}}
        hit = [1 if r['hit'] else 0 for r in rs]
        lib = [r for r in rs if r['group'] in ('N', 'W', 'S', 'F')]
        d['overall'] = {
            'n': len(rs), 'hits': int(sum(hit)), 'hit_rate_7': sum(hit) / len(rs),
            'hit_rate_lib4': sum(1 for r in lib if r['hit']) / len(lib),
            'alarm_n': sum(1 for r in rs if r['alarm']),
            'alarm_rate': sum(1 for r in rs if r['alarm']) / len(rs),
            'paused_n': sum(1 for r in rs if not r['executed']),
            'pause_rate': sum(1 for r in rs if not r['executed']) / len(rs),
            'executed_n': sum(1 for r in rs if r['executed']),
            'coverage': sum(1 for r in rs if r['executed']) / len(rs),
            'post_exec_fail_n': sum(1 for r in rs if r['executed'] and not r['hit']),
            'probe_n': sum(1 for r in rs if r['probe_used']),
            'mean_probes': sum(1 for r in rs if r['probe_used']) / len(rs),
            'revision_n': sum(1 for r in rs if r['revision']),
            'revision_rate': sum(1 for r in rs if r['revision']) / len(rs),
            'false_revision_n': sum(1 for r in rs if r['revision'] and r['executed']
                                    and r['group'] in ('N', 'W', 'S', 'F') and r['map_exec'] != r['group']),
            'accepted_wrong_n': sum(1 for r in rs if r['executed'] and r['group'] in ('N', 'W', 'S', 'F')
                                    and r['map_exec'] != r['group']),
        }
        d['overall']['post_exec_fail_rate'] = d['overall']['post_exec_fail_n'] / max(1, d['overall']['executed_n'])
        for g in groups:
            gg = [r for r in rs if r['group'] == g]
            n = len(gg)
            rec = {'n': n, 'hits': int(sum(1 for r in gg if r['hit'])),
                   'hit_rate': sum(1 for r in gg if r['hit']) / n,
                   'alarm_n': sum(1 for r in gg if r['alarm']),
                   'alarm': wilson_ind(sum(1 for r in gg if r['alarm']), n),
                   'paused_n': sum(1 for r in gg if not r['executed']),
                   'pause_rate': sum(1 for r in gg if not r['executed']) / n,
                   'executed_n': sum(1 for r in gg if r['executed']),
                   'post_exec_fail_n': sum(1 for r in gg if r['executed'] and not r['hit']),
                   'probe_n': sum(1 for r in gg if r['probe_used']),
                   'mean_probes': sum(1 for r in gg if r['probe_used']) / n,
                   'revision_n': sum(1 for r in gg if r['revision']),
                   'no_feasible_n': sum(1 for r in gg if r['no_feasible'])}
            if g in ('N', 'W', 'S', 'F'):
                rec['accepted_wrong_n'] = sum(1 for r in gg if r['executed'] and r['map_exec'] != g)
                rec['false_revision_n'] = sum(1 for r in gg if r['revision'] and r['executed'] and r['map_exec'] != g)
            if g in ('B', 'U'):
                k80 = sum(1 for r in gg if r['conf_max'] >= 0.8)
                k80e = sum(1 for r in gg if r['conf_max'] >= 0.8 and r['executed'])
                rec['high_conf80_forced_error'] = wilson_ind(k80, n)
                rec['high_conf80_accepted_executed'] = wilson_ind(k80e, n)
            d['by_group'][g] = rec
        for s in seeds:
            ss = [r for r in rs if r['seed'] == s]
            sl = [r for r in ss if r['group'] in ('N', 'W', 'S', 'F')]
            d['by_seed'][str(s)] = {'n': len(ss), 'hits': sum(1 for r in ss if r['hit']),
                               'hit_rate_7': sum(1 for r in ss if r['hit']) / len(ss),
                               'hit_rate_lib4': sum(1 for r in sl if r['hit']) / len(sl),
                               'alarm_n': sum(1 for r in ss if r['alarm'])}
            d['by_seed_group'][str(s)] = {}
            for g in groups:
                sg = [r for r in ss if r['group'] == g]
                d['by_seed_group'][str(s)][g] = {
                    'n': len(sg), 'hits': sum(1 for r in sg if r['hit']),
                    'hit_rate': sum(1 for r in sg if r['hit']) / len(sg),
                    'alarm_n': sum(1 for r in sg if r['alarm']),
                    'alarm_rate': sum(1 for r in sg if r['alarm']) / len(sg)}
        for g in ('B', 'U'):
            gg = [r for r in rs if r['group'] == g]
            n = len(gg)
            d['high_conf_bu'][g] = {
                'forced_error': wilson_ind(sum(1 for r in gg if r['conf_max'] >= 0.8), n),
                'accepted_executed': wilson_ind(sum(1 for r in gg if r['conf_max'] >= 0.8 and r['executed']), n)}
        out[m] = d
    return out


def compare_tables(a, b, path=''):
    """Return list of differences between recomputed (a) and stored (b)."""
    diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a.keys()), set(b.keys())
        if ka != kb:
            diffs.append('keys differ at %s: %s' % (path, sorted(ka ^ kb)))
        for k in sorted(ka & kb):
            diffs.extend(compare_tables(a[k], b[k], path + '/' + str(k)))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append('len differs at %s: %d vs %d' % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(compare_tables(x, y, path + '/%d' % i))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                diffs.append('%s: %r vs %r' % (path, a, b))
        elif abs(a - b) > 1e-9:
            diffs.append('%s: %.12g vs %.12g' % (path, a, b))
    else:
        if a != b:
            diffs.append('%s: %r vs %r' % (path, a, b))
    return diffs


def recompute_bootstrap(rows, controls, best_const, n_boot, boot_seed):
    methods = sorted(set(r['method'] for r in rows))
    seeds = sorted(set(r['seed'] for r in rows))
    groups = list(W.GROUPS)
    data = {}
    for m in methods:
        rs = sorted([r for r in rows if r['method'] == m], key=lambda r: (r['seed'], r['episode']))
        data[m] = {}
        for s in seeds:
            for g in groups:
                data[m][(s, g)] = np.array([r['hit'] for r in rs if r['seed'] == s and r['group'] == g], dtype=bool)
    rng = np.random.default_rng(boot_seed)
    strata = [(s, g) for s in seeds for g in groups]
    acc = {c: np.zeros(n_boot) for c in controls}
    wgt = 1.0 / len(strata)
    for key in strata:
        n = len(data['adaptive'][key])
        idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int16)
        a = data['adaptive'][key].astype(np.float64)[idx].mean(axis=1)
        for c in controls:
            b = data[c][key].astype(np.float64)[idx].mean(axis=1)
            acc[c] += wgt * (a - b)
    out = {}
    for c in controls:
        dd = acc[c] * 100.0
        out[c] = {'diff_pp': float(dd.mean()),
                  'ci_low_pp': float(np.quantile(dd, 0.00625)),
                  'ci_high_pp': float(np.quantile(dd, 0.99375))}
    # in-library one-sided
    rng2 = np.random.default_rng(boot_seed + 1)
    strata_lib = [(s, g) for s in seeds for g in W.LIB_GROUPS]
    acc2 = np.zeros(n_boot)
    wgt2 = 1.0 / len(strata_lib)
    for key in strata_lib:
        n = len(data['adaptive'][key])
        idx = rng2.integers(0, n, size=(n_boot, n), dtype=np.int16)
        a = data['adaptive'][key].astype(np.float64)[idx].mean(axis=1)
        b = data[best_const][key].astype(np.float64)[idx].mean(axis=1)
        acc2 += wgt2 * (a - b)
    dd2 = acc2 * 100.0
    lib4 = {'diff_pp': float(dd2.mean()), 'one_sided_95_lower_pp': float(np.quantile(dd2, 0.05))}
    return out, lib4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true', default=True)
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit('project root required as working directory')
    checks = {}
    details = {}

    # ---- integrity ----
    fz = read_json(R / 'freeze.json')
    cur = {'code': RUN.code_digests(),
           'fixtures': sha_file(R / 'fixtures.json'),
           'split_manifest': sha_file(R / 'split_manifest.json'),
           'dev_scores': sha_file(R / 'scores.jsonl'),
           'dev_summary': sha_file(R / 'results/dev/summary.json'),
           'calibration': sha_file(R / 'results/calibration.json'),
           'select': sha_file(R / 'results/select.json'),
           'protected': RUN.protected_digests()}
    for k, v in cur.items():
        checks['freeze_digest_' + k] = (fz['digests'].get(k) == v)
    checks['rc1_hash_unchanged'] = (RUN.protected_digests()[RUN.RC1_REL] == RUN.RC1_SHA)
    details['rc1_sha256'] = RUN.protected_digests()[RUN.RC1_REL]

    # ---- files exist ----
    need = ['episodes.jsonl', 'adaptive_selections.jsonl', 'summary.json', 'paired.json',
            'mechanism.json', 'failure_examples.json', 'manifest.json']
    for f in need:
        checks['eval_file_' + f] = (EVAL / f).is_file()
    if not all(checks.values()):
        print(json.dumps({'ok': False, 'checks': checks}, ensure_ascii=False, indent=2))
        raise SystemExit(1)

    rows = read_jsonl(EVAL / 'episodes.jsonl')
    det = read_jsonl(EVAL / 'adaptive_selections.jsonl')
    summary = read_json(EVAL / 'summary.json')
    paired = read_json(EVAL / 'paired.json')
    mech = read_json(EVAL / 'mechanism.json')
    manifest = read_json(EVAL / 'manifest.json')
    sel = read_json(R / 'results/select.json')

    # ---- structural / budget / blind checks ----
    methods = sorted(set(r['method'] for r in rows))
    checks['methods_match'] = (methods == sorted(W.METHODS))
    checks['row_count'] = (len(rows) == 20 * 2688)
    checks['rows_per_method'] = all(sum(1 for r in rows if r['method'] == m) == 2688 for m in methods)
    checks['rows_per_group_seed'] = all(
        sum(1 for r in rows if r['method'] == m and r['seed'] == s and r['group'] == g) == 128
        for m in methods for s in W.SEEDS['eval'] for g in W.GROUPS)
    checks['budget_single_probe'] = all((r['action'] in (-1, 0, 1, 2, 3, 4)) for r in rows)
    checks['probe_used_matches_action'] = all(r['probe_used'] == (r['action'] >= 0) for r in rows)
    checks['calibration_is_not_skip'] = all(
        (r['action'] == 0) == (r['action'] == 0 and r['probe_used']) for r in rows)
    checks['hit_implies_executed'] = all((not r['hit']) or r['executed'] for r in rows)
    checks['executed_implies_J'] = all((not r['executed']) or (r['J'] is not None) for r in rows)
    checks['paused_implies_no_J'] = all(r['executed'] or (r['J'] is None) for r in rows)
    checks['no_feasible_not_executed'] = all((not r['no_feasible']) or (not r['executed']) for r in rows)
    checks['pause_reason_known'] = all(r['pause_reason'] in ('', 'alarm', 'revision_empty', 'no_feasible', 'all_pause')
                                       for r in rows)
    checks['alarm_implies_pause'] = all((not r['alarm']) or (not r['executed']) for r in rows)
    checks['adaptive_details_n'] = (len(det) == 2688)
    checks['adaptive_details_budget'] = all(d['xstar'] in (-1, 0, 1, 2, 3, 4) for d in det)
    checks['adaptive_details_shape'] = all(len(d['D']) == 5 and len(d['Q']) == 5 and len(d['U']) == 5 for d in det)
    hidden_names = {'e_true', 'a_true', 's_true', 'mu_ref', 'goal_phys', 'terminal_e', 'delta',
                    'shift', 'glitch_pos', 'reg_mean', 'probe_means'}
    checks['episode_rows_blind_fields'] = all(not (hidden_names & set(r.keys())) for r in rows)
    checks['adaptive_rows_blind_fields'] = all(not (hidden_names & set(d.keys())) for d in det)
    src_policy = (R / 'policy.py').read_text('utf8')
    src_base = (R / 'baselines.py').read_text('utf8')
    checks['policy_source_blind'] = all(w not in src_policy for w in
                                        ('e_true', 'a_true', 's_true', 'mu_ref', 'goal_phys', 'terminal_e'))
    checks['baselines_source_blind'] = all(w not in src_base for w in
                                           ('e_true', 'a_true', 's_true', 'mu_ref', 'terminal_e'))
    checks['eval_after_freeze_time'] = (manifest['created'] >= fz['created'])
    checks['eval_manifest_rows'] = (manifest['rows_total'] == len(rows))

    # ---- independent table recomputation ----
    re = recompute_tables(rows)
    diffs = compare_tables(re, summary['methods'], 'methods')
    details['table_diffs_count'] = len(diffs)
    details['table_diffs_head'] = diffs[:10]

    # ---- paired bootstrap recomputation ----
    controls = ['pure_d', sel['chosen'], 'strong_action', 'shuffled_w']
    re_boot, re_lib = recompute_bootstrap(rows, controls, sel['chosen'], paired['n_boot'], paired['boot_seed'])
    bdiffs = []
    for c in controls:
        for k in ('diff_pp', 'ci_low_pp', 'ci_high_pp'):
            if abs(re_boot[c][k] - paired['adaptive_vs'][c][k]) > 1e-9:
                bdiffs.append('%s.%s: %.12g vs %.12g' % (c, k, re_boot[c][k], paired['adaptive_vs'][c][k]))
    for k in ('diff_pp', 'one_sided_95_lower_pp'):
        if abs(re_lib[k] - paired['in_library_adaptive_vs_best_const'][k]) > 1e-9:
            bdiffs.append('lib4.%s: %.12g vs %.12g' % (k, re_lib[k], paired['in_library_adaptive_vs_best_const'][k]))
    details['paired_diffs_count'] = len(bdiffs)
    details['paired_diffs_head'] = bdiffs[:10]

    # ---- mechanism recomputation ----
    from collections import Counter
    mot = dict(Counter(d['motivation'] for d in det))
    mech_diffs = []
    if mot != mech['motivation_total']:
        mech_diffs.append('motivation_total')
    if sum(1 for d in det if d['contested']) != mech['contested_total']:
        mech_diffs.append('contested_total')
    details['mechanism_diffs_count'] = len(mech_diffs)

    # ---- calibration consistency with per-episode thresholds ----
    calib = read_json(R / 'results/calibration.json')
    th_diffs = []
    for m in methods:
        rec = calib['methods'][m]
        thr = rec.get('threshold')
        vals = set(r['threshold'] for r in rows if r['method'] == m)
        if thr is None:
            if vals != {None}:
                th_diffs.append(m + ': expected None threshold')
        else:
            if len(vals) != 1 or abs(list(vals)[0] - thr) > 1e-12:
                th_diffs.append(m + ': threshold mismatch')
    details['threshold_diffs_count'] = len(th_diffs)

    all_checks = all(checks.values())
    zero_diff = (len(diffs) == 0 and len(bdiffs) == 0 and len(mech_diffs) == 0 and len(th_diffs) == 0)
    report = {'created': now(), 'checks': checks, 'all_checks_pass': bool(all_checks),
              'zero_differences': bool(zero_diff), 'table_diffs_count': len(diffs),
              'paired_diffs_count': len(bdiffs), 'mechanism_diffs_count': len(mech_diffs),
              'threshold_diffs_count': len(th_diffs),
              'n_episode_rows': len(rows), 'n_methods': len(methods),
              'rc1_sha256': details.get('rc1_sha256'),
              'verdict': 'PASS' if (all_checks and zero_diff) else 'FAIL'}

    out_p = EVAL / 'audit.json'
    if out_p.exists():
        old = read_json(out_p)
        same = (old.get('verdict') == 'PASS' and old.get('zero_differences') == zero_diff
                and old.get('all_checks_pass') == all_checks)
        print(json.dumps({'audit_already_exists': True, 'verdict': old.get('verdict'),
                          'recheck_same': bool(same), 'current_verdict': report['verdict']},
                         ensure_ascii=False))
        if not same:
            raise SystemExit(1)
        return
    if not (all_checks and zero_diff):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        with out_p.open('x', encoding='utf8', newline='\n') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write('\n')
        raise SystemExit(1)
    with out_p.open('x', encoding='utf8', newline='\n') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
