"""Q4/02 dev-only experiment: fixed-evidence source-effect, equal-coverage and CRC protocols.

Stages (dev-only): dev/calibrate/select. Dev seeds are consumed and withheld from the public copy.
Formal seeds 181xx/182xx are never used while isolation is unavailable.
"""
import csv
import json
import math
from collections import Counter

import numpy as np

from common_r import R_DIR, binom_upper, cluster_bootstrap_ci, sha256_text, write_json, write_jsonl
from paired import worlds as W
from paired import physics as PH
from decision import inference as INF
from decision import source_effect as SE

STAGES = {'dev': {'seed': None, 'n': 300},
          'calibrate': {'seed': None, 'n': 400},
          'select': {'seed': None, 'n': 400}}
METHODS = ('mean_hit', 'worst_minimax', 'mean_propose_worst_reject', 'worst_propose_mean_reject',
           'confidence_reject', 'device_linked', 'candidate_source', 'candidate_no_switch',
           'shuffled_source', 'always_pause')
TAU_GRID = np.round(np.arange(0.0, 0.981, 0.02), 3)
TARGETS_CRC = (0.02, 0.05)
TARGETS_COV = (0.40, 0.50, 0.60)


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


def precompute_record(world):
    task = world['public']; ev = task['evidence']
    full, variants = SE.diagnose_variants(ev)
    prep = SE.prepare(full, task, variants)
    full_risk = prep.get('full_risk', np.ones(len(PH.ACTION_IMPULSES)))
    vrisk = prep.get('variant_risk', full_risk)
    rec = {'family_id': world['family_id'], 'seed': world['truth']['seed'],
           'mechanism': world['truth']['mechanism'], 'ood': bool(world['truth']['ood']),
           'goal_m': task['goal_m'], 'n_slide': len(ev['slide']),
           'out_of_model': bool(full.get('out_of_model')), 'prep': prep, 'world': world,
           'source_delta': (np.asarray(vrisk) - np.asarray(full_risk))}
    return rec


def _decide(rec, method, tau, risk_override=None):
    prep = rec['prep']
    return SE.decide(method, None, rec.get('task', rec['world']['public']), prep=prep,
                     params={'tau': float(tau)}, risk_override=risk_override)


def evaluate_records(recs, method, tau):
    """Call SE.decide for every record once; returns rows with outcomes."""
    rows = []
    for r in recs:
        risk_override = None
        if method == 'shuffled_source':
            risk_override = np.clip(np.asarray(r['prep'].get('full_risk', np.ones(len(PH.ACTION_IMPULSES))))
                                    + r.get('next_delta', np.zeros(len(PH.ACTION_IMPULSES))), 0.0, 1.0)
        d = SE.decide(method, None, r['world']['public'], prep=r['prep'], params={'tau': tau},
                      risk_override=risk_override)
        if d['action'] == 'execute':
            imp = float(d['impulse'])
            hit = true_hit(r['world'], imp)
            we = not hit; pause = False
        else:
            imp = None; hit, we, pause = False, False, True
        rows.append({'stage': r.get('stage', ''), 'family_id': r['family_id'], 'mechanism': r['mechanism'],
                     'ood': r['ood'], 'method': method, 'tau': float(tau),
                     'action': d['action'], 'impulse': imp, 'score': float(d.get('score', -1.0)),
                     'why': d.get('why'), 'hit': bool(hit), 'we': bool(we), 'pause': bool(pause),
                     'loss': 3.0 * float(we) + float(pause),
                     'switched': bool(d.get('switched_action', False))})
    return rows


def metrics_from_rows(rows):
    out = {}
    for m in sorted({r['method'] for r in rows}):
        sub = [r for r in rows if r['method'] == m]
        n = len(sub)
        if n == 0:
            continue
        hit = sum(r['hit'] for r in sub); we = sum(r['we'] for r in sub); pause = sum(r['pause'] for r in sub)
        ex = hit + we
        out[m] = {'n': n, 'hit_rate': hit / n, 'we_rate': we / n, 'pause_rate': pause / n,
                  'exec_coverage': ex / n, 'we_given_exec': (we / ex) if ex else 0.0,
                  'mean_loss': sum(r['loss'] for r in sub) / n}
        for name, filt in (('in_model', lambda r: not r['ood']), ('ood', lambda r: r['ood'])):
            ss = [r for r in sub if filt(r)]
            if ss:
                exs = sum(1 for r in ss if r['action'] == 'execute')
                out[m][name] = {'n': len(ss), 'hit_rate': sum(r['hit'] for r in ss) / len(ss),
                                'we_rate': sum(r['we'] for r in ss) / len(ss),
                                'exec_coverage': exs / len(ss),
                                'mean_loss': sum(r['loss'] for r in ss) / len(ss)}
    return out


def _load_recs(stage):
    cfg = STAGES[stage]
    worlds = W.make_split(cfg['seed'], cfg['n'])
    recs = []
    for w in worlds:
        r = precompute_record(w)
        r['stage'] = stage
        recs.append(r)
    # shuffled_source: permute source risk delta across worlds (cyclic shift)
    for i, r in enumerate(recs):
        r['next_delta'] = recs[(i + 1) % len(recs)]['source_delta']
        r['next_prep_delta'] = None
    return recs


def _safe_dump_stage(stage, rows, summary, extra=None):
    d = R_DIR / 'results' / stage
    if d.exists():
        raise SystemExit(f'refusing to overwrite existing stage dir: {d}')
    d.mkdir(parents=True)
    write_jsonl(d / 'rows.jsonl', rows)
    write_json(d / 'summary.json', summary)
    if extra:
        for name, obj in extra.items():
            write_json(d / name, obj)
    return d


def run_dev():
    recs = _load_recs('dev')
    rows = []
    for m in METHODS:
        rows.extend(evaluate_records(recs, m, 0.5))
    summ = {'stage': 'dev', 'seed': STAGES['dev']['seed'], 'n_families': STAGES['dev']['n'],
            'status': 'development_only_consumed_seed', 'tau': 0.5,
            'metrics': metrics_from_rows(rows)}
    _safe_dump_stage('dev', rows, summ)
    print('dev done; records', len(recs))


def _select_tau_crc(scores, losses, alpha):
    """CRC-style finite-sample monotone threshold selection (inspired by get_lhat):
    choose smallest tau such that n/(n+1)*R_hat(tau)+1/(n+1) <= alpha, where
    R_hat = mean(loss_i * 1{score_i >= tau}) over all n calibration points."""
    n = len(scores)
    order = sorted(set(float(s) for s in scores), reverse=False)
    # candidate thresholds: all unique scores plus 1.0 (always pause)
    best = 1.0
    for tau in sorted(set(order + [1.0])):
        executed = [i for i in range(n) if scores[i] >= tau]
        r_hat = sum(losses[i] for i in executed) / n
        bound = (n / (n + 1.0)) * r_hat + 1.0 / (n + 1.0)
        if bound <= alpha + 1e-12:
            best = float(tau)
            break
    return best


def _select_tau_cov(scores, target):
    """Threshold so that calibration coverage is closest to target (choose >= target minimal)."""
    n = len(scores)
    vals = sorted(set(float(s) for s in scores))
    best_tau, best_diff = 1.0, 1e9
    for tau in vals + [1.0]:
        cov = sum(1 for s in scores if s >= tau) / n
        diff = abs(cov - target)
        if diff < best_diff - 1e-12 or (abs(diff - best_diff) <= 1e-12 and tau < best_tau):
            best_diff, best_tau = diff, float(tau)
    return best_tau


def run_calibrate():
    recs = _load_recs('calibrate')
    # evaluate each method at tau=0 to get scores/actions? decide with tau=0 still yields chosen action
    # For each method, sweep TAU_GRID calling decide to obtain losses at candidate thresholds.
    params = {}
    for m in METHODS:
        params[m] = {'crc': {}, 'cov': {}}
        # candidate score/loss pairs at tau=0 (for always_pause score -1)
        rows0 = evaluate_records(recs, m, 0.0)
        # For methods whose executed action depends on tau (candidate_source), recompute rows at each tau
        # For CRC/cov we scan TAU_GRID via decide calls at each tau (bounded cost).
        # Build per-record score/loss at tau grid efficiently: evaluate once per tau.
        by_tau = {}
        for tau in TAU_GRID:
            rws = evaluate_records(recs, m, float(tau))
            by_tau[float(tau)] = rws
        scores = np.array([r['score'] for r in by_tau[float(TAU_GRID[0])]], dtype=float)
        for alpha in TARGETS_CRC:
            # use tau grid losses: find smallest tau with CRC bound <= alpha
            chosen = 1.0
            for tau in TAU_GRID:
                rws = by_tau[float(tau)]
                # loss per record = 1 if wrong_exec else 0 (overall wrong-exec rate target)
                losses = [1.0 if r['we'] else 0.0 for r in rws]
                n = len(losses)
                bound = (n / (n + 1.0)) * (sum(losses) / n) + 1.0 / (n + 1.0)
                if bound <= alpha + 1e-12:
                    chosen = float(tau)
                    break
            params[m]['crc'][f'{alpha:.2f}'] = chosen
        for target in TARGETS_COV:
            chosen = _select_tau_cov([r['score'] for r in by_tau[float(TAU_GRID[0])]], target)
            # snap to grid nearest chosen via deciding at chosen; store exact chosen tau
            params[m]['cov'][f'{target:.2f}'] = float(chosen)
    # also produce summary at default CRC 0.02 thresholds on calibrate
    rows = []
    for m in METHODS:
        tau = params[m]['crc']['0.02']
        rows.extend(evaluate_records(recs, m, tau))
    summ = {'stage': 'calibrate', 'seed': STAGES['calibrate']['seed'], 'n_families': STAGES['calibrate']['n'],
            'status': 'development_only_consumed_seed', 'params': params,
            'protocols': {'crc_alpha': list(TARGETS_CRC), 'equal_coverage': list(TARGETS_COV)},
            'metrics_at_crc002': metrics_from_rows(rows)}
    _safe_dump_stage('calibrate', rows, summ, extra={'params.json': params})
    print('calibrate done; records', len(recs))


def run_select():
    cd = R_DIR / 'results' / 'calibrate'
    if not (cd / 'params.json').exists():
        raise SystemExit('run calibrate first')
    params = json.loads((cd / 'params.json').read_text(encoding='utf-8'))
    recs = _load_recs('select')
    # Evaluate all protocols into rows_protocols mapping
    all_rows = []
    protocol_metrics = {}
    for proto in ['crc_0.02', 'crc_0.05'] + [f'cov_{c:.2f}' for c in TARGETS_COV]:
        rows_p = []
        if proto.startswith('crc_'):
            alpha = proto.split('_')[1]
            for m in METHODS:
                tau = params[m]['crc'][alpha]
                rws = evaluate_records(recs, m, tau)
                for r in rws:
                    r['protocol'] = proto
                rows_p.extend(rws)
        else:
            target = proto.split('_')[1]
            for m in METHODS:
                tau = params[m]['cov'][target]
                rws = evaluate_records(recs, m, tau)
                for r in rws:
                    r['protocol'] = proto
                rows_p.extend(rws)
        protocol_metrics[proto] = metrics_from_rows(rows_p)
        all_rows.extend(rows_p)
    # default protocol rows for file (crc_0.02)
    rows_default = [r for r in all_rows if r['protocol'] == 'crc_0.02']
    summ = {'stage': 'select', 'seed': STAGES['select']['seed'], 'n_families': STAGES['select']['n'],
            'status': 'development_only_consumed_seed', 'params': params,
            'protocol_metrics': protocol_metrics,
            'metrics': protocol_metrics['crc_0.02']}
    d = _safe_dump_stage('select', rows_default, summ)
    # save all protocol rows separately
    write_jsonl(d / 'rows_all_protocols.jsonl', all_rows)
    write_reports(recs, all_rows, params, protocol_metrics)
    # abandonment decision
    mets = protocol_metrics['crc_0.02']
    cand = mets.get('candidate_source', {})
    wm = mets.get('worst_minimax', {})
    mh = mets.get('mean_hit', {})
    abandon = bool(cand.get('mean_loss', 9) >= min(wm.get('mean_loss', 9), mh.get('mean_loss', 9)))
    ab = {'abandon_source_effect_as_engine': abandon,
          'reason': 'candidate_source dev select mean_loss not lower than min(worst_minimax, mean_hit) under CRC 0.02 protocol',
          'candidate_loss': cand.get('mean_loss'), 'worst_minimax_loss': wm.get('mean_loss'),
          'mean_hit_loss': mh.get('mean_loss'),
          'locked_engine': 'best simple baseline + OOD gate' if abandon else 'candidate_source (dev only; not formal)'}
    write_json(R_DIR / 'reports' / 'abandon_decision.json', ab)
    print('select done; abandon=', abandon, 'candidate loss', cand.get('mean_loss'),
          'worst', wm.get('mean_loss'), 'mean', mh.get('mean_loss'))


def _outcome_label(r):
    if r['action'] == 'pause':
        return 'P'
    return 'H' if r['hit'] else 'W'


def write_reports(recs, all_rows, params, protocol_metrics):
    rep = R_DIR / 'reports'
    rep.mkdir(parents=True, exist_ok=True)
    # source_effect.csv per select family (candidate prep)
    cols = ['family_id', 'mechanism', 'ood', 'goal_m', 'n_slide', 'a0_impulse', 'a_best_impulse',
            'risk_a0', 'risk_best', 'switched', 'key_risk_source', 'missing_hint', 'compatible',
            'out_of_model', 'source_effects']
    with open(rep / 'source_effect.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader()
        for r in recs:
            prep = r['prep']; d = prep.get('diag', {})
            wr.writerow({
                'family_id': r['family_id'], 'mechanism': r['mechanism'], 'ood': r['ood'],
                'goal_m': r['goal_m'], 'n_slide': r['n_slide'],
                'a0_impulse': float(prep['impulses'][prep.get('a_mean', 0)]) if prep.get('a_mean') is not None else '',
                'a_best_impulse': float(prep['impulses'][prep.get('a_best', 0)]) if prep.get('a_best') is not None else '',
                'risk_a0': prep.get('risk_a0'), 'risk_best': prep.get('risk_best'),
                'switched': bool(prep.get('a_best') != prep.get('a_mean')) if prep.get('a_best') is not None else '',
                'key_risk_source': prep.get('key_risk_source', ''),
                'missing_hint': '; '.join(prep.get('missing_hint', [])),
                'compatible': '|'.join(d.get('compatible', [])) if d else '',
                'out_of_model': d.get('out_of_model', '') if d else '',
                'source_effects': json.dumps(prep.get('source_effects', {}), ensure_ascii=False),
            })
    # risk_coverage.csv on select all protocols? per method/tau grid; use crc_0.02? compute from all_rows? We'll generate per method tau grid for select.
    rc_rows = []
    for m in METHODS:
        for tau in TAU_GRID:
            rws = evaluate_records(recs, m, float(tau))
            for subset, filt in (('all', lambda r: True), ('in_model', lambda r: not r['ood']), ('ood', lambda r: r['ood'])):
                sub = [r for r in rws if filt(r)]
                if not sub: continue
                ex = [r for r in sub if r['action'] == 'execute']
                hit = sum(1 for r in sub if r['hit']); we = sum(1 for r in sub if r['we'])
                rc_rows.append({'method': m, 'tau': float(tau), 'subset': subset, 'n': len(sub),
                                'exec_coverage': len(ex) / len(sub), 'hit_rate': hit / len(sub),
                                'we_rate': we / len(sub), 'we_given_exec': (we / len(ex)) if ex else 0.0,
                                'mean_loss': (3.0 * we + (len(sub) - len(ex))) / len(sub)})
    with open(rep / 'risk_coverage.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rc_rows[0].keys())); wr.writeheader()
        for r in rc_rows: wr.writerow(r)
    # paired_transitions.csv under crc_0.02
    rows_crc = [r for r in all_rows if r['protocol'] == 'crc_0.02']
    by = {}
    for r in rows_crc:
        by.setdefault(r['method'], {})[r['family_id']] = r
    trans_rows = []
    for base in ('mean_hit', 'worst_minimax', 'mean_propose_worst_reject'):
        if base not in by or 'candidate_source' not in by: continue
        cnt = Counter()
        for fid, rb in by[base].items():
            rc = by['candidate_source'].get(fid)
            if rc is None: continue
            cnt[f"{_outcome_label(rb)}->{_outcome_label(rc)}"] += 1
        for k, v in sorted(cnt.items()):
            trans_rows.append({'baseline': base, 'candidate': 'candidate_source',
                               'transition': k, 'count': v, 'protocol': 'crc_0.02'})
    # action switch vs pause decomposition
    switch_rows = []
    for base in ('mean_hit', 'worst_minimax'):
        if base not in by: continue
        cr = by['candidate_source']
        rescued = sum(1 for fid in by[base] if by[base][fid]['we'] and cr[fid]['hit'] and cr[fid]['action'] == 'execute'
                      and by[base][fid].get('impulse') != cr[fid].get('impulse'))
        extra_pause = sum(1 for fid in by[base] if by[base][fid]['hit'] and cr[fid]['pause'])
        pause_to_hit = sum(1 for fid in by[base] if by[base][fid]['pause'] and cr[fid]['hit'])
        switch_rows.append({'baseline': base, 'action_switch_rescued': rescued,
                            'extra_pause_lost_hit': extra_pause, 'pause_to_hit': pause_to_hit})
    with open(rep / 'paired_transitions.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['baseline', 'candidate', 'transition', 'count', 'protocol'])
        wr.writeheader()
        for r in trans_rows: wr.writerow(r)
        for r in switch_rows:
            wr.writerow({'baseline': r['baseline'], 'candidate': 'candidate_source',
                         'transition': 'action_switch_rescued', 'count': r['action_switch_rescued'], 'protocol': 'crc_0.02'})
            wr.writerow({'baseline': r['baseline'], 'candidate': 'candidate_source',
                         'transition': 'extra_pause_lost_hit', 'count': r['extra_pause_lost_hit'], 'protocol': 'crc_0.02'})
            wr.writerow({'baseline': r['baseline'], 'candidate': 'candidate_source',
                         'transition': 'pause_to_hit', 'count': r['pause_to_hit'], 'protocol': 'crc_0.02'})
    # paired_effects.csv: equal coverage + CRC protocols across methods, and paired bootstrap candidate vs baselines
    eff_rows = []
    # per protocol method metrics selected subset rows
    for proto, mets in protocol_metrics.items():
        for m, d in mets.items():
            eff_rows.append({'analysis': 'protocol_metrics', 'protocol': proto, 'method': m,
                             'n_families': d['n'], 'target': proto, 'coverage': d['exec_coverage'],
                             'hit_rate': d['hit_rate'], 'we_rate': d['we_rate'],
                             'we_given_exec': d['we_given_exec'], 'mean_loss': d['mean_loss'],
                             'in_model_loss': d.get('in_model', {}).get('mean_loss'),
                             'ood_loss': d.get('ood', {}).get('mean_loss'),
                             'in_model_we': d.get('in_model', {}).get('we_rate'),
                             'ood_we': d.get('ood', {}).get('we_rate')})
    # paired family contrasts candidate vs baselines under crc_0.02 and equal coverage 0.40/0.50
    for proto in ('crc_0.02', 'cov_0.40', 'cov_0.50'):
        rp = [r for r in all_rows if r['protocol'] == proto]
        bmap = {}
        for r in rp: bmap.setdefault(r['method'], {})[r['family_id']] = r
        for base in ('mean_hit', 'worst_minimax', 'mean_propose_worst_reject'):
            if base not in bmap or 'candidate_source' not in bmap: continue
            diffs = []
            for fid in sorted(bmap[base]):
                diffs.append(bmap[base][fid]['loss'] - bmap['candidate_source'][fid]['loss'])
            if not diffs: continue
            boot = [{'seed': 1, 'family_id': str(i), 'contrast': d} for i, d in enumerate(diffs)]
            ci2 = cluster_bootstrap_ci(boot, lambda rs: sum(x['contrast'] for x in rs) / len(rs),
                                       n_boot=3000, alpha=0.05, seed=20261250, two_sided=True)
            ci1 = cluster_bootstrap_ci(boot, lambda rs: sum(x['contrast'] for x in rs) / len(rs),
                                       n_boot=3000, alpha=0.05, seed=20261251, two_sided=False)
            eff_rows.append({'analysis': 'paired_contrast', 'protocol': proto,
                             'method': 'candidate_source', 'baseline': base,
                             'n_families': len(diffs), 'contrast_point': float(np.mean(diffs)),
                             'ci95_lo': ci2['lo'], 'ci95_hi': ci2['hi'],
                             'one_sided_95_low': ci1['lo'],
                             'target': proto})
    # collect all keys
    keys = set()
    for r in eff_rows: keys |= set(r.keys())
    keys = [k for k in ['analysis', 'protocol', 'method', 'baseline', 'target', 'n_families',
                        'coverage', 'hit_rate', 'we_rate', 'we_given_exec', 'mean_loss',
                        'in_model_loss', 'ood_loss', 'in_model_we', 'ood_we',
                        'contrast_point', 'ci95_lo', 'ci95_hi', 'one_sided_95_low'] if k in keys]
    with open(rep / 'paired_effects.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in eff_rows: wr.writerow({k: r.get(k, '') for k in keys})
