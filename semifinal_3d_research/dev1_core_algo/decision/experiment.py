"""Q6 dev-only calibration / selection (consumed seeds WITHHELD-WITHHELD; never formal).

Protocols: crc_alpha_0.05 (main run), cov_0.50 (main equal-coverage), crc_alpha_0.02 (strict reference).
Every method (including mean_hit_no_ood_gate) gets its own fair threshold per protocol on WITHHELD n=400.
"""
import csv
import json
import math

import numpy as np

from common_r import R_DIR, cluster_bootstrap_ci, write_json, write_jsonl
from paired import worlds as W
from paired import physics as PH
from decision import inference as INF
from decision import core as CORE

SEEDS = {'dev': {'seed': WITHHELD, 'n': 300},
         'calibrate': {'seed': WITHHELD, 'n': 400},
         'select': {'seed': WITHHELD, 'n': 400},
         'withdrawal': {'seed': WITHHELD, 'n': 120},
         'knowledge': {'seed': WITHHELD, 'n': 240},
         'calibrate_clean': {'seed': WITHHELD, 'n': 250}}
CRC_ALPHAS = (0.05, 0.02)
COV_TARGETS = (0.50,)
PROTO_TARGETS = {'crc_alpha_0.05': ('crc', 0.05), 'cov_0.50': ('cov', 0.50), 'crc_alpha_0.02': ('crc', 0.02)}


def true_hit(world, impulse):
    task = world['public']; p = world['truth']['params']
    v0 = float(impulse) / float(task['mass_kg'])
    law = p['law']
    if law == 'linear':
        x = PH.x_nowall_linear(np.array([v0]), p['mu'], p['k'], task['deadline_s'])[0]
    elif law == 'quad':
        x = PH.x_nowall_quad(np.array([v0]), p['mu'], p['q'], task['deadline_s'])[0]
    elif law == 'piecewise':
        x = PH.x_nowall_piecewise(np.array([v0]), p['mu'], p['mu2'], p['v_sw'], task['deadline_s'])[0]
    else:
        raise ValueError(law)
    return bool(abs(float(x) - float(task['goal_m'])) <= float(task['tol_m']))


def record_of(world):
    """Fit once per world and cache method profile + candidate-hit lookup."""
    task = world['public']; ev = task['evidence']
    diag = INF.fit_hypotheses(ev)
    prof = CORE.method_profile(diag, task)
    hits = {}
    for m in CORE.METHODS:
        imp = prof[m]['impulse']
        if imp is not None and imp not in hits:
            hits[imp] = true_hit(world, imp)
    return {'family_id': world['family_id'], 'seed': int(world['truth']['seed']),
            'mechanism': world['truth']['mechanism'], 'ood': bool(world['truth']['ood']),
            'goal_m': float(task['goal_m']), 'n_slide': len(ev['slide']),
            'profile': {m: {'impulse': prof[m]['impulse'], 'score': prof[m]['score'],
                            'blocked': prof[m]['blocked'],
                            'hit': (hits.get(prof[m]['impulse']) if prof[m]['impulse'] is not None else False)}
                        for m in CORE.METHODS}}


def _records(stage):
    cfg = SEEDS[stage]
    return [record_of(w) for w in W.make_split(cfg['seed'], cfg['n'])]


def _exec(rec, m, tau):
    p = rec['profile'][m]
    return (not p['blocked']) and (p['score'] >= float(tau))


def _crc_tau(recs, m, alpha):
    n = len(recs)
    nonblocked = [r['profile'][m]['score'] for r in recs if not r['profile'][m]['blocked']]
    if not nonblocked:
        return 1.0
    top = float(max(nonblocked)) + 1.0
    for tau in sorted(set(float(x) for x in nonblocked) | {top}):
        wrong = sum(1 for r in recs if _exec(r, m, tau) and not r['profile'][m]['hit'])
        bound = (n / (n + 1.0)) * (wrong / n) + 1.0 / (n + 1.0)
        if bound <= alpha + 1e-12:
            return float(tau)
    return float(top)


def _cov_tau(recs, m, target):
    n = len(recs)
    nonblocked = [r['profile'][m]['score'] for r in recs if not r['profile'][m]['blocked']]
    if not nonblocked:
        return 1.0
    top = float(max(nonblocked)) + 1.0
    best_tau, best_diff, best_cov = top, 1e9, -1.0
    for tau in sorted(set(float(x) for x in nonblocked) | {top}):
        cov = sum(1 for r in recs if _exec(r, m, tau)) / n
        diff = abs(cov - target)
        if diff < best_diff - 1e-12 or (abs(diff - best_diff) <= 1e-12 and cov > best_cov):
            best_diff, best_tau, best_cov = diff, float(tau), cov
    return float(best_tau)


def _metrics(recs, m, tau, with_subsets=True):
    rows = []
    for r in recs:
        p = r['profile'][m]
        ex = _exec(r, m, tau)
        hit = bool(ex and p['hit']); we = bool(ex and not p['hit']); pause = not ex
        rows.append({'family_id': r['family_id'], 'seed': r['seed'], 'ood': r['ood'],
                     'mechanism': r['mechanism'], 'hit': hit, 'we': we, 'pause': pause,
                     'exec': ex, 'loss': 3.0 * we + float(pause),
                     'score': p['score']})
    def agg(sub):
        n = len(sub); hit = sum(x['hit'] for x in sub); we = sum(x['we'] for x in sub)
        ex = sum(x['exec'] for x in sub); pause = n - ex
        return {'n': n, 'hit_rate': hit / n if n else None, 'we_rate': we / n if n else None,
                'exec_coverage': ex / n if n else None, 'pause_rate': pause / n if n else None,
                'we_given_exec': we / ex if ex else 0.0,
                'u_net_mean': (hit - we) / n if n else None,
                'hc_err_rate': None, 'mean_loss': (3.0 * we + pause) / n if n else None}
    out = agg(rows)
    if with_subsets:
        out['in_model'] = agg([x for x in rows if not x['ood']])
        out['ood'] = agg([x for x in rows if x['ood']])
    return out, rows


def run_dev():
    recs = _records('dev')
    summary = {'stage': 'dev', 'seed': SEEDS['dev']['seed'], 'n_families': len(recs),
               'status': 'development_only_consumed_seed',
               'action_grid': PH.ACTION_GRID,
               'mechanism_counts': {m: sum(1 for r in recs if r['mechanism'] == m)
                                    for m in sorted({r['mechanism'] for r in recs})},
               'ood_rate': sum(1 for r in recs if r['ood']) / len(recs),
               'method_profile_unblocked': {m: sum(1 for r in recs if not r['profile'][m]['blocked'])
                                            for m in CORE.METHODS},
               'mean_score_unblocked': {m: float(np.mean([r['profile'][m]['score'] for r in recs
                                                           if not r['profile'][m]['blocked']]))
                                         for m in CORE.METHODS}}
    d = R_DIR / 'results' / 'dev'
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / 'summary.json', summary, overwrite=True)
    print('dev done', summary['mechanism_counts'])
    return summary


def _select_block(sel, params):
    """Evaluate the select seed (WITHHELD) under every frozen protocol: metrics, rows, contrasts."""
    sel_metrics = {}
    rows_sel = []
    for proto in PROTO_TARGETS:
        sel_metrics[proto] = {}
        for m in CORE.METHODS:
            tau = params['protocols'][proto]['tau'][m]
            met, rows = _metrics(sel, m, tau)
            sel_metrics[proto][m] = met
            for r in rows:
                r.update({'method': m, 'protocol': proto})
                rows_sel.append(r)
    contrasts = {}
    for proto in PROTO_TARGETS:
        bmap = {}
        for r in rows_sel:
            if r['protocol'] != proto:
                continue
            bmap.setdefault(r['method'], {})[r['family_id']] = r
        for base in ('mean_hit_no_ood_gate', 'worst_minimax'):
            if 'mean_hit' not in bmap or base not in bmap:
                continue
            diffs = [bmap[base][f]['loss'] - bmap['mean_hit'][f]['loss'] for f in sorted(bmap['mean_hit'])]
            boot = [{'seed': 1, 'family_id': str(i), 'contrast': d} for i, d in enumerate(diffs)]
            ci1 = cluster_bootstrap_ci(boot, lambda rs: sum(x['contrast'] for x in rs) / len(rs),
                                       n_boot=3000, alpha=0.05, seed=20261270, two_sided=False)
            ci2 = cluster_bootstrap_ci(boot, lambda rs: sum(x['contrast'] for x in rs) / len(rs),
                                       n_boot=3000, alpha=0.05, seed=20261271, two_sided=True)
            contrasts[f'{proto}|mean_hit_vs_{base}'] = {
                'contrast_mean_hit_minus_base_loss': ci2['point'],
                'ci95_lo': ci2['lo'], 'ci95_hi': ci2['hi'], 'one_sided_95_low': ci1['lo'],
                'n_families': len(diffs)}
    return sel_metrics, rows_sel, contrasts


def _write_select_artifacts(sel, params, sel_metrics, rows_sel, contrasts):
    ds = R_DIR / 'results' / 'select'
    ds.mkdir(parents=True, exist_ok=True)
    write_jsonl(ds / 'rows.jsonl', rows_sel, overwrite=True)
    write_json(ds / 'summary.json', {'stage': 'select', 'seed': SEEDS['select']['seed'],
                                     'n_families': len(sel), 'status': 'development_only_consumed_seed',
                                     'protocols': params['protocols'], 'metrics': sel_metrics,
                                     'contrasts': contrasts}, overwrite=True)


def _write_dev_metrics_csv(metrics_cal, sel_metrics):
    rp = R_DIR / 'reports'
    rp.mkdir(parents=True, exist_ok=True)
    cols = ['stage', 'protocol', 'method', 'split', 'n', 'hit_rate', 'we_rate', 'exec_coverage',
            'pause_rate', 'we_given_exec', 'u_net_mean', 'mean_loss']
    with open(rp / 'dev_protocol_metrics.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader()
        for stage, mm in (('calibrate', metrics_cal), ('select', sel_metrics)):
            for proto in PROTO_TARGETS:
                for m in CORE.METHODS:
                    for split, sub in (('all', mm[proto][m]), ('in_model', mm[proto][m]['in_model']),
                                       ('ood', mm[proto][m]['ood'])):
                        row = {'stage': stage, 'protocol': proto, 'method': m, 'split': split, **sub}
                        wr.writerow({k: row.get(k) for k in cols})


def run_calibrate():
    recs = _records('calibrate')
    params = {'schema': 'q6-protocol-params-v1', 'action_grid': PH.ACTION_GRID,
              'calibrate_seed': SEEDS['calibrate']['seed'], 'calibrate_n': len(recs),
              'protocols': {}}
    metrics_cal = {}
    for proto, (kind, target) in PROTO_TARGETS.items():
        tau = {}
        for m in CORE.METHODS:
            tau[m] = _crc_tau(recs, m, target) if kind == 'crc' else _cov_tau(recs, m, target)
        params['protocols'][proto] = {'target_type': kind,
                                      'alpha': target if kind == 'crc' else None,
                                      'coverage_target': target if kind == 'cov' else None,
                                      'tau': tau}
        metrics_cal[proto] = {}
        for m in CORE.METHODS:
            met, _ = _metrics(recs, m, tau[m])
            metrics_cal[proto][m] = met
    d = R_DIR / 'results' / 'calibrate'
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / 'params.json', params, overwrite=True)
    write_json(d / 'summary.json', {'stage': 'calibrate', 'seed': SEEDS['calibrate']['seed'],
                                    'n_families': len(recs), 'status': 'development_only_consumed_seed',
                                    'protocols': params['protocols'], 'metrics': metrics_cal}, overwrite=True)
    # dev select check (seed WITHHELD) under all three protocols
    sel = _records('select')
    sel_metrics, rows_sel, contrasts = _select_block(sel, params)
    _write_select_artifacts(sel, params, sel_metrics, rows_sel, contrasts)
    _write_dev_metrics_csv(metrics_cal, sel_metrics)
    print('calibrate done; select contrasts', {k: round(v['contrast_mean_hit_minus_base_loss'], 4)
                                               for k, v in contrasts.items()})
    return params, sel_metrics, contrasts


def run_select():
    """Re-run the select stage only, reusing the frozen calibrate params (no re-fitting taus)."""
    params_path = R_DIR / 'results' / 'calibrate' / 'params.json'
    if not params_path.exists():
        raise SystemExit('results/calibrate/params.json missing; run --stage calibrate first')
    params = json.loads(params_path.read_text(encoding='utf-8'))
    if params.get('calibrate_seed') != SEEDS['calibrate']['seed']:
        raise SystemExit(f'calibrate seed mismatch: {params.get("calibrate_seed")} != WITHHELD')
    missing = [p for p in PROTO_TARGETS if p not in params.get('protocols', {})]
    if missing:
        raise SystemExit(f'calibrate params missing protocols: {missing}')
    sel = _records('select')
    sel_metrics, rows_sel, contrasts = _select_block(sel, params)
    _write_select_artifacts(sel, params, sel_metrics, rows_sel, contrasts)
    print('select done; contrasts', {k: round(v['contrast_mean_hit_minus_base_loss'], 4)
                                     for k, v in contrasts.items()})
    return sel_metrics, contrasts
