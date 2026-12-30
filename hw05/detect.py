"""HW-05 / 02. Online detection of a persistent change against isolated bad readings.

The public detector receives only the regular terminal readings. Predictions for each step
are frozen from the stable model before the reading is revealed. Detectors:
  z          fixed standardized residual |z| > c
  two        two consecutive exceedances |z_t| > c and |z_{t-1}| > c
  cusum      two-sided CUSUM (reference k, threshold h)
  bocpd      Bayesian online changepoint detection with a fixed hazard h
  bocpd_mix  candidate: mixture over hazards h in {0.002,0.01,0.04,0.12} with posterior
             weights plus a small-probability heavy-tail single-point contamination branch
"""
import argparse
import numpy as np
from pathlib import Path

from . import world as W
from . import kinematics as K
from . import stream as S

CFG = W.CFG
SIG = W.SIGMA
MU0 = float(K.stop_x(W.M0, W.MU0, W.E0, W.J0, W.L0)[0])
STEPS = S.STEPS
WARMUP = S.WARMUP
DCFG = CFG['detect']
Z95 = 1.959963984540054
DETECTORS = ['z', 'two', 'cusum', 'bocpd', 'bocpd_mix']


def _npdf(x, mean, var):
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var)


def default_params():
    return {
        'z': {'c': 2.5},
        'two': {'c': 2.2},
        'cusum': {'k': 1.0, 'h': 5.0},
        'bocpd': {'h': 0.01, 'theta': 0.5},
        'bocpd_mix': {'theta': 0.5},
    }


def param_grid():
    th = DCFG['thresholds']
    out = []
    for c in th['z']:
        out.append(('z', {'c': float(c)}))
    for c in th['two']:
        out.append(('two', {'c': float(c)}))
    for k in th['cusum_k']:
        for h in th['cusum_h']:
            out.append(('cusum', {'k': float(k), 'h': float(h)}))
    for h in th['bocpd_h']:
        for theta in th['theta']:
            out.append(('bocpd', {'h': float(h), 'theta': float(theta)}))
    for theta in th['theta']:
        out.append(('bocpd_mix', {'theta': float(theta)}))
    return out


def _ncdf(x):
    """Standard normal CDF via Abramowitz-Stegun 7.1.26 (max error ~1.5e-7)."""
    x = np.asarray(x, dtype=float)
    sign = np.sign(x)
    ax = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf = sign * (1.0 - poly * np.exp(-ax * ax))
    return 0.5 * (1.0 + erf)


SUSTAIN_THRESHOLD = 1.0


def _bocpd(z, h, theta, eps=0.0, kappa=5.0, tau_sigma=2.0, threshold=SUSTAIN_THRESHOLD):
    """Fixed-hazard Bayesian online changepoint detection with an optional heavy-tail branch.

    State s = number of readings in the current run. With probability eps a reading is a
    single-point outlier: the state distribution is frozen and the reading is not used.
    p_change is the sustained-state posterior: sum_s P(s) * P(|mean_s - mu0| > threshold*sigma | data),
    i.e. the probability that the current segment mean has moved by more than one sigma.
    p_recent is the posterior mass of runs of length <= 3 (a change within the last 3 steps).
    """
    n, T = z.shape
    v0 = tau_sigma ** 2
    out_var = kappa ** 2
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(z, axis=1)], axis=1)
    P = np.zeros((n, T + 1))
    P[:, 0] = 1.0
    p_sust = np.zeros((n, T))
    p_recent = np.zeros((n, T))
    p_out = np.zeros((n, T))
    pred_lik = np.zeros((n, T))
    for t in range(T):
        zt = z[:, t]
        s = np.arange(t + 1, dtype=float)
        v_s = 1.0 / (1.0 / v0 + s)
        S_s = cs[:, t:t + 1] - cs[:, t - s.astype(int)]
        n_s = _npdf(zt[:, None], v_s * S_s, 1.0 + v_s)
        n_out = _npdf(zt, 0.0, out_var)
        Pprev = P[:, :t + 1]
        Z_std = h * n_s[:, 0] + (1.0 - h) * np.sum(Pprev * n_s, axis=1)
        Z = (1.0 - eps) * Z_std + eps * n_out
        pred_lik[:, t] = Z
        if eps > 0:
            p_out[:, t] = eps * n_out / np.maximum(Z, 1e-300)
        Pnew = np.zeros((n, t + 2))
        Pnew[:, 1] += (1.0 - eps) * h * n_s[:, 0] / Z
        Pnew[:, 1:] += (1.0 - eps) * (1.0 - h) * Pprev * n_s / Z[:, None]
        Pnew[:, :t + 1] += eps * n_out[:, None] * Pprev / Z[:, None]
        P = Pnew
        p_recent[:, t] = P[:, :4].sum(axis=1)
        # sustained-state posterior using the posterior of each run mean
        s2 = np.arange(t + 2, dtype=float)
        v2 = 1.0 / (1.0 / v0 + s2)
        S2 = cs[:, t + 1:t + 2] - cs[:, t + 1 - s2.astype(int)]
        m2 = v2 * S2
        sd = np.sqrt(v2)
        g = _ncdf((m2 - threshold) / sd) + _ncdf((-threshold - m2) / sd)
        p_sust[:, t] = np.sum(P * g, axis=1)
    return p_sust, p_out, pred_lik, p_recent


def run_detector(name, params, readings):
    """Run one detector on a batch of sequences. readings shape (n, T). Returns dict of arrays."""
    readings = np.asarray(readings, dtype=float)
    n, T = readings.shape
    z = (readings - MU0) / SIG
    theta = float(params.get('theta', 0.5))
    out = {}
    if name == 'z':
        alarm = np.abs(z) > params['c']
        p_change = alarm.astype(float)
        p_out = np.zeros_like(z)
        commit = alarm.copy()
    elif name == 'two':
        big = np.abs(z) > params['c']
        alarm = np.zeros_like(big)
        alarm[:, 1:] = big[:, 1:] & big[:, :-1]
        p_change = alarm.astype(float)
        p_out = np.zeros_like(z)
        commit = alarm.copy()
    elif name == 'cusum':
        k, h = params['k'], params['h']
        sp = np.zeros(n)
        sn = np.zeros(n)
        alarm = np.zeros((n, T), dtype=bool)
        for t in range(T):
            sp = np.maximum(0.0, sp + z[:, t] - k)
            sn = np.maximum(0.0, sn - z[:, t] - k)
            hit = (sp > h) | (sn > h)
            alarm[:, t] = hit
            sp = np.where(hit, 0.0, sp)
            sn = np.where(hit, 0.0, sn)
        p_change = alarm.astype(float)
        p_out = np.zeros_like(z)
        commit = alarm.copy()
    elif name == 'bocpd':
        p_change, p_out, _, p_recent = _bocpd(z, params['h'], theta)
        alarm = p_change >= theta
        commit = p_change >= max(theta, DCFG['write_p'])
    elif name == 'bocpd_mix':
        hs = DCFG['h_mix']
        eps = DCFG['eps']
        kappa = DCFG['kappa']
        tau = DCFG['tau_sigma']
        C = len(hs)
        pcs, pouts, liks = [], [], []
        for h in hs:
            pc, po, lik, _ = _bocpd(z, h, theta, eps=eps, kappa=kappa, tau_sigma=tau)
            pcs.append(pc)
            pouts.append(po)
            liks.append(lik)
        pcs = np.stack(pcs)      # (C, n, T)
        pouts = np.stack(pouts)
        liks = np.stack(liks)
        logw = np.zeros((n, C))
        p_change = np.zeros((n, T))
        p_out = np.zeros((n, T))
        for t in range(T):
            logw = logw + np.log(np.maximum(liks[:, :, t].T, 1e-300))
            logw -= logw.max(axis=1, keepdims=True)
            w = np.exp(logw)
            w /= w.sum(axis=1, keepdims=True)
            p_change[:, t] = np.sum(w.T * pcs[:, :, t], axis=0)
            p_out[:, t] = np.sum(w.T * pouts[:, :, t], axis=0)
        alarm = p_change >= theta
        commit = p_change >= max(theta, DCFG['write_p'])
    else:
        raise ValueError(name)
    suspicion = np.abs(z) > DCFG['suspicion_z']
    return {'p_change': p_change, 'p_out': p_out, 'alarm': alarm, 'commit': commit,
            'suspicion': suspicion, 'z': z,
            'p_recent': locals().get('p_recent', np.zeros_like(z))}


def _empty_metrics():
    return {
        'steps_total': 0, 'stable_steps': 0, 'alarms_stable': 0,
        'far_per100': 0.0,
        'coverage_overall': 0.0, 'coverage_stable': 0.0, 'coverage_changed': 0.0,
        'n_change_events': 0, 'hits': 0, 'misses': 0, 'recall3': 0.0,
        'delays': [], 'delay_mean': None, 'delay_median': None,
        'censored_delays': [], 'censored_mean': None,
        'repeated_alarms': 0,
        'n_glitches': 0, 'glitch_wrong_write': 0, 'glitch_wrong_write_rate': 0.0,
        'glitch_write_duration_mean': 0.0, 'glitch_write_duration_max': 0,
        'suspicion_stable_per100': 0.0, 'suspicion_on_glitch': 0.0,
        'stable_commit_steps': 0, 'stable_commit_per_seq': 0.0,
        'cumulative_alarms_mean': [],
    }


def evaluate(seqs, det_outputs, detectors=None):
    """Compute detection metrics from per-sequence outputs. det_outputs[name] = run_detector dict."""
    detectors = detectors or list(det_outputs.keys())
    n = len(seqs)
    readings = np.array([s['readings'] for s in seqs])
    metrics = {}
    for name in detectors:
        d = det_outputs[name]
        alarm = d['alarm']
        commit = d['commit']
        susp = d['suspicion']
        m = _empty_metrics()
        by_group = {}
        delays, cens, censor_delays = [], [], []
        total_stable = 0
        total_alarm_stable = 0
        cov_all, cov_stable, cov_changed = [], [], []
        stable_commit_steps = 0
        cum = np.zeros(STEPS)
        for i, s in enumerate(seqs):
            states = s['states']
            glitch = s['glitch']
            y = s['readings']
            g = s['group']
            gm = by_group.setdefault(g, {'stable_steps': 0, 'alarms_stable': 0, 'n_change_events': 0,
                                         'hits': 0, 'delays': [], 'censored': [], 'repeated_alarms': 0,
                                         'n_glitches': 0, 'glitch_wrong_write': 0,
                                         'suspicion_stable': 0, 'suspicion_glitch': 0,
                                         'stable_commit_steps': 0, 'n': 0})
            gm['n'] += 1
            change_steps = [e['step'] for e in s['events'] if e['type'] in ('onset', 'recovery')]
            change_windows = set()
            for tau in change_steps:
                for tt in range(tau, min(tau + DCFG['alarm_window'], STEPS)):
                    change_windows.add(tt)
            for t in range(WARMUP, STEPS):
                in_band = abs(y[t] - MU0) <= Z95 * SIG
                cov_all.append(in_band)
                if states[t] == 'N' and t not in change_windows:
                    total_stable += 1
                    gm['stable_steps'] += 1
                    if not glitch[t]:
                        cov_stable.append(in_band)
                    if alarm[i, t]:
                        total_alarm_stable += 1
                        gm['alarms_stable'] += 1
                    if commit[i, t]:
                        stable_commit_steps += 1
                        gm['stable_commit_steps'] += 1
                    if susp[i, t] and not glitch[t]:
                        gm['suspicion_stable'] += 1
                elif states[t] == 'N':
                    if not glitch[t]:
                        cov_stable.append(in_band)
                else:
                    cov_changed.append(in_band)
            cum += np.cumsum(alarm[i])
            # change events
            for k, e in enumerate(s['events']):
                if e['type'] not in ('onset', 'recovery'):
                    continue
                tau = e['step']
                nxt = change_steps[change_steps.index(tau) + 1] if tau in change_steps and change_steps.index(tau) + 1 < len(change_steps) else STEPS
                end = nxt - 1
                win = list(range(tau, min(tau + DCFG['alarm_window'], end + 1)))
                first = next((t for t in win if alarm[i, t]), None)
                gm['n_change_events'] += 1
                m['n_change_events'] += 1
                if first is not None:
                    delay = first - tau
                    m['hits'] += 1
                    gm['hits'] += 1
                    delays.append(delay)
                    gm['delays'].append(delay)
                    rep = int(alarm[i, first + 1:end + 1].sum()) if first + 1 <= end else 0
                    m['repeated_alarms'] += rep
                    gm['repeated_alarms'] += rep
                else:
                    m['misses'] += 1
                    cd = end - tau
                    cens.append(cd)
                    gm['censored'].append(cd)
            for e in s['events']:
                if e['type'] != 'glitch':
                    continue
                tg = e['step']
                m['n_glitches'] += 1
                gm['n_glitches'] += 1
                gm['suspicion_glitch'] += int(susp[i, tg])
                win = range(tg, min(tg + 3, STEPS))
                cm = [t for t in win if commit[i, t]]
                if cm:
                    m['glitch_wrong_write'] += 1
                    gm['glitch_wrong_write'] += 1
                    m.setdefault('_gdur', []).append(len(cm))
        m['steps_total'] = n * (STEPS - WARMUP)
        m['stable_steps'] = total_stable
        m['alarms_stable'] = total_alarm_stable
        m['far_per100'] = 100.0 * total_alarm_stable / max(total_stable, 1)
        m['coverage_overall'] = float(np.mean(cov_all))
        m['coverage_stable'] = float(np.mean(cov_stable)) if cov_stable else None
        m['coverage_changed'] = float(np.mean(cov_changed)) if cov_changed else None
        m['recall3'] = m['hits'] / max(m['n_change_events'], 1)
        m['delays'] = [int(v) for v in delays]
        m['delay_mean'] = float(np.mean(delays)) if delays else None
        m['delay_median'] = float(np.median(delays)) if delays else None
        m['censored_delays'] = [int(v) for v in cens]
        m['censored_mean'] = float(np.mean(cens)) if cens else None
        m['glitch_wrong_write_rate'] = m['glitch_wrong_write'] / max(m['n_glitches'], 1)
        gd = m.pop('_gdur', [])
        m['glitch_write_duration_mean'] = float(np.mean(gd)) if gd else 0.0
        m['glitch_write_duration_max'] = int(max(gd)) if gd else 0
        m['suspicion_stable_per100'] = 100.0 * sum(g['suspicion_stable'] for g in by_group.values()) / max(total_stable, 1)
        ng = sum(g['n_glitches'] for g in by_group.values())
        m['suspicion_on_glitch'] = (sum(g['suspicion_glitch'] for g in by_group.values()) / ng) if ng else None
        m['stable_commit_steps'] = stable_commit_steps
        m['stable_commit_per_seq'] = stable_commit_steps / n
        m['cumulative_alarms_mean'] = [float(v) for v in cum / n]
        by = {}
        for g, gm in by_group.items():
            by[g] = {
                'n': gm['n'],
                'stable_steps': gm['stable_steps'],
                'alarms_stable': gm['alarms_stable'],
                'far_per100': 100.0 * gm['alarms_stable'] / max(gm['stable_steps'], 1),
                'n_change_events': gm['n_change_events'],
                'hits': gm['hits'],
                'recall3': gm['hits'] / gm['n_change_events'] if gm['n_change_events'] else None,
                'delays': gm['delays'],
                'censored': gm['censored'],
                'repeated_alarms': gm['repeated_alarms'],
                'n_glitches': gm['n_glitches'],
                'glitch_wrong_write': gm['glitch_wrong_write'],
                'glitch_wrong_write_rate': gm['glitch_wrong_write'] / gm['n_glitches'] if gm['n_glitches'] else None,
                'suspicion_stable_per100': 100.0 * gm['suspicion_stable'] / max(gm['stable_steps'], 1),
                'suspicion_on_glitch': gm['suspicion_glitch'] / gm['n_glitches'] if gm['n_glitches'] else None,
                'stable_commit_per_seq': gm['stable_commit_steps'] / gm['n'],
            }
        m['by_group'] = by
        metrics[name] = m
    return metrics


def _run_all(seqs, params_by_det, detectors=None):
    readings = np.array([s['readings'] for s in seqs])
    detectors = detectors or list(params_by_det.keys())
    return {name: run_detector(name, params_by_det[name], readings) for name in detectors}


def evaluate_split(seed, n, params_by_det, stress=None, detectors=None):
    seqs = S.make_split(seed, n, stress=stress)
    outs = _run_all(seqs, params_by_det, detectors)
    metrics = evaluate(seqs, outs, detectors)
    return seqs, outs, metrics


def tune(seed, n):
    """Grid search on the tuning split. Constraint: stable FAR <= 2 per 100 steps; maximise recall@3."""
    seqs = S.make_split(seed, n)
    readings = np.array([s['readings'] for s in seqs])
    cache = {}
    results = {}
    for name, params in param_grid():
        key = name
        if name not in cache:
            cache[name] = {}
        # cheap detectors are re-run; bocpd variants are keyed by their parameters
        pkey = tuple(sorted(params.items()))
        if pkey not in cache[name]:
            cache[name][pkey] = run_detector(name, params, readings)
        out = cache[name][pkey]
        m = evaluate(seqs, {name: out}, [name])[name]
        results.setdefault(name, []).append({
            'params': params, 'far_per100': m['far_per100'], 'recall3': m['recall3'],
            'glitch_wrong_write_rate': m['glitch_wrong_write_rate'],
            'repeated_alarms': m['repeated_alarms'],
            'feasible': bool(m['far_per100'] <= DCFG['far_limit'] * 100),
        })
    chosen = {}
    for name, rows in results.items():
        feasible = [r for r in rows if r['feasible']]
        pool = feasible if feasible else rows
        if feasible:
            best = max(pool, key=lambda r: (r['recall3'], -r['far_per100'], -r['glitch_wrong_write_rate']))
        else:
            best = min(pool, key=lambda r: (r['far_per100'], -r['recall3']))
        chosen[name] = {
            'params': best['params'], 'feasible': best['feasible'],
            'tune_far_per100': best['far_per100'], 'tune_recall3': best['recall3'],
            'tune_glitch_wrong_write_rate': best['glitch_wrong_write_rate'],
            'grid': rows,
        }
    return chosen


def _write_split(R, split, seqs, outs, metrics, params_by_det, detectors):
    suffix = {'dev': '', 'tune': '_tune', 'formal': '_formal', 'stress': '_stress'}[split]
    rows = []
    for i, s in enumerate(seqs):
        for t in range(STEPS):
            rec = {
                'seq': s['idx'], 'group': s['group'], 'stress': s['stress'], 'step': t,
                'y': float(s['readings'][t]),
                'pred': [MU0, SIG, MU0 - Z95 * SIG, MU0 + Z95 * SIG],
                'z': float(outs[detectors[0]]['z'][i, t]),
                'det': {name: {'p': float(outs[name]['p_change'][i, t]),
                               'a': int(outs[name]['alarm'][i, t]),
                               'c': int(outs[name]['commit'][i, t]),
                               's': int(outs[name]['suspicion'][i, t]),
                               'po': float(outs[name]['p_out'][i, t])} for name in detectors},
            }
            rows.append(rec)
    W.dump_jsonl(R / f'detection{suffix}.jsonl', rows)
    W.dump(R / f'detection{suffix}.json', {
        'split': split, 'seed': int(seqs[0]['seed']), 'n_sequences': len(seqs),
        'warmup': WARMUP, 'steps': STEPS, 'mu0': MU0, 'sigma': SIG,
        'params': params_by_det, 'metrics': metrics,
        'note': 'Predictions are frozen at the stable model before each reading is revealed.',
    })


def cli(split, R, frozen=None):
    R = Path(R)
    if split == 'dev':
        params = default_params()
        seqs, outs, metrics = evaluate_split(CFG['seeds']['online']['dev'],
                                             CFG['counts']['online']['dev'], params)
        _write_split(R, 'dev', seqs, outs, metrics, params, DETECTORS)
        return metrics, params
    if split == 'tune':
        chosen = tune(CFG['seeds']['online']['tune'], CFG['counts']['online']['tune'])
        params = {k: v['params'] for k, v in chosen.items()}
        seqs, outs, metrics = evaluate_split(CFG['seeds']['online']['tune'],
                                             CFG['counts']['online']['tune'], params)
        _write_split(R, 'tune', seqs, outs, metrics, params, DETECTORS)
        return metrics, params, chosen
    if split == 'formal':
        if frozen is None:
            frozen = W.read_json(R / 'frozen.json')
        params = frozen['detect']['params']
        seqs, outs, metrics = evaluate_split(CFG['seeds']['online']['formal'],
                                             CFG['counts']['online']['formal'], params)
        _write_split(R, 'formal', seqs, outs, metrics, params, DETECTORS)
        return metrics, params
    if split == 'stress':
        if frozen is None:
            frozen = W.read_json(R / 'frozen.json')
        params = frozen['detect']['params']
        all_metrics = {}
        all_seqs, all_outs = [], {}
        for g in CFG['stress']['groups']:
            seqs, outs, metrics = evaluate_split(CFG['seeds']['stress'], CFG['counts']['stress'],
                                                 params, stress=g)
            all_metrics[g] = metrics
            for s in seqs:
                s['idx'] = len(all_seqs)
                all_seqs.append(s)
            for name in DETECTORS:
                for k, v in outs[name].items():
                    all_outs.setdefault(name, {}).setdefault(k, []).append(v)
        merged = {name: {k: np.concatenate(v, axis=0) if isinstance(v, list) else v
                         for k, v in d.items()} for name, d in all_outs.items()}
        metrics = evaluate(all_seqs, merged, DETECTORS)
        _write_split(R, 'stress', all_seqs, merged, metrics, params, DETECTORS)
        W.dump(R / 'detection_stress_groups.json', {'groups': all_metrics})
        return metrics, params
    raise ValueError(split)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', required=True, choices=['dev', 'tune', 'formal', 'stress'])
    args = ap.parse_args()
    R = Path(args.run)
    res = cli(args.split, R)
    metrics = res[0]
    print('split', args.split, 'written to', R)
    for name, m in metrics.items():
        print('  %-10s FAR/100=%.2f recall3=%.3f glitch_write=%.2f delays=%s censored_mean=%s' % (
            name, m['far_per100'], m['recall3'], m['glitch_wrong_write_rate'],
            m['delay_mean'], m['censored_mean']))
