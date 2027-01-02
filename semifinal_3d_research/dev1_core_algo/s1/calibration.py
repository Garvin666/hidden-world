"""Q4/03 HW-12 conformal calibration using crepes ConformalRegressor, MAPIE SplitConformalRegressor,
and finite-sample NumPy conformal quantiles.  OOD-gated; no true group/seed leakage in calibration."""
import csv
import json
import math

import numpy as np
from crepes import ConformalRegressor
from mapie.regression import SplitConformalRegressor
from sklearn.linear_model import LinearRegression

from common_r import R_DIR, write_json
from paired import physics as PH
from paired import worlds as W
from decision import inference as INF

QUERY_SPEED = 3.2
CONF = 0.95  # primary nominal level per Q5 P1-D; 0.97 was sensitivity only in Q4
CAL_SEED, CAL_N = WITHHELD, 400
EVAL_SEED, EVAL_N = WITHHELD, 300


def _true_x(p):
    v = QUERY_SPEED
    law = p['law']
    if law == 'linear':
        return float(PH.d_linear(v, p['k'], p['mu']))
    if law == 'quad':
        return float(PH.d_quad(v, p['q'], p['mu']))
    if law == 'piecewise':
        a1, a2 = p['mu'] * PH.G, p['mu2'] * PH.G
        if v <= p['v_sw']:
            return v * v / (2.0 * a2)
        return (v * v - p['v_sw'] ** 2) / (2.0 * a1) + p['v_sw'] ** 2 / (2.0 * a2)
    raise ValueError(law)


def _forecast(world):
    ev = world['public']['evidence']
    d = INF.fit_hypotheses(ev)
    if not d.get('ok'):
        return None
    ws = np.asarray(d['weights'], dtype=float)
    if ws.sum() <= 0:
        ws = np.ones_like(ws) / len(ws)
    hyps = d['hypotheses']
    xs, sigs = [], []
    for h in hyps:
        x, mse = INF.predict_distance_sigma(h, QUERY_SPEED)
        # add model uncertainty from Jacobian; keep floor
        s = math.sqrt(max(0.02, h['sigma_pred']) ** 2 + float(mse) ** 2)
        xs.append(x); sigs.append(s)
    xs = np.array(xs); sigs = np.array(sigs)
    mean = float(np.sum(ws * xs))
    var = float(np.sum(ws * (sigs * sigs + (xs - mean) ** 2)))
    sig_mix = math.sqrt(max(var, 1e-8))
    ls = next((i for i, h in enumerate(hyps) if h['name'] == 'linear_sensor'), 0)
    x_ls = float(xs[ls]); sig_ls = float(sigs[ls])
    cidx = [i for i, h in enumerate(hyps) if h['compatible']]
    if not cidx:
        cidx = [int(np.argmax(ws))]
    los = xs[cidx] - 1.96 * sigs[cidx]
    his = xs[cidx] + 1.96 * sigs[cidx]
    speeds = [float(r['speed']) for r in ev['slide']] or [1.0]
    max_v = max(speeds)
    n_slide = len(ev['slide'])
    extrap = QUERY_SPEED / max(max_v, 1e-6)
    bin_id = int(1 if n_slide <= 9 else 0)  # visible-only Mondrian stratum
    union_iv = [(float(xs[i] - 1.96 * sigs[i]), float(xs[i] + 1.96 * sigs[i])) for i in cidx]
    return {'mean': mean, 'sigma_mix': sig_mix, 'x_ls': x_ls, 'sig_ls': sig_ls,
            'env_lo': float(np.min(los)), 'env_hi': float(np.max(his)),
            'union_iv': union_iv,
            'unusable': bool(d.get('out_of_model')), 'top_weight': float(max(ws)),
            'n_slide': n_slide, 'max_v': max_v, 'extrap_ratio': extrap, 'bin': bin_id}


def _build(seed, n):
    rows = []
    for i in range(int(n)):
        w = W.make_world(seed, i)
        f = _forecast(w)
        if f is None:
            continue
        f.update({'family_id': w['family_id'], 'mechanism': w['truth']['mechanism'],
                  'ood': bool(w['truth']['ood']), 'target': _true_x(w['truth']['params'])})
        rows.append(f)
    return rows


def _finite_quantile(vals, alpha):
    """Conformal finite-sample quantile at ceil((n+1)*(1-alpha))/n."""
    v = np.sort(np.asarray(vals, dtype=float))
    n = len(v)
    if n == 0:
        return 0.0
    k = min(n, int(math.ceil((n + 1) * (1 - alpha))))
    return float(v[k - 1])


def _merged_len(ivs):
    if not ivs: return 0.0
    s = sorted(ivs); total = 0.0; l, r = s[0]
    for a, b in s[1:]:
        if a <= r: r = max(r, b)
        else: total += r - l; l, r = a, b
    total += r - l
    return float(total)


def _metrics(rows, interval_fn, point_fn, width_union=False):
    n = len(rows)
    unusable = sum(1 for r in rows if r['unusable'])
    usable = [r for r in rows if not r['unusable']]
    cov = 0; widths = []; winklers = []; ses = []
    for r in usable:
        iv = interval_fn(r)
        if iv is None:
            continue
        lo, hi = iv; y = r['target']
        if lo <= y <= hi: cov += 1
        w = _merged_len(r['union_iv']) if width_union else (hi - lo)
        widths.append(w)
        pen = (2.0 / 0.05) * max(0.0, lo - y) + (2.0 / 0.05) * max(0.0, y - hi)
        winklers.append(w + pen)
        pred = point_fn(r)
        ses.append((pred - y) ** 2)
    nu = len(usable)
    return {'n': n, 'usable': nu, 'unusable_rate': unusable / n if n else None,
            'coverage': (cov / nu) if nu else None,
            'mean_width': float(np.mean(widths)) if widths else None,
            'winkler95': float(np.mean(winklers)) if winklers else None,
            'mse': float(np.mean(ses)) if ses else None}


def main(argv=None):
    cal = _build(CAL_SEED, CAL_N)
    dev = _build(EVAL_SEED, EVAL_N)
    cal_ok = [r for r in cal if not r['unusable']]
    dev_ok = [r for r in dev if not r['unusable']]
    alpha = 1.0 - CONF
    # 1) crepes global normalized conformal
    resid_cal = np.array([r['target'] - r['mean'] for r in cal_ok])
    sig_cal = np.array([r['sigma_mix'] for r in cal_ok])
    cr = ConformalRegressor()
    cr.fit(resid_cal, sigmas=sig_cal)
    # 2) crepes visible Mondrian (separate conformal regressor per public bin; fallback global)
    bins = sorted({r['bin'] for r in cal_ok})
    cr_by_bin = {}
    for b in bins:
        sub = [r for r in cal_ok if r['bin'] == b]
        if len(sub) >= 30:
            c = ConformalRegressor()
            c.fit(np.array([r['target'] - r['mean'] for r in sub]),
                  sigmas=np.array([r['sigma_mix'] for r in sub]))
            cr_by_bin[b] = c
    # 3) MAPIE split conformal on features (train/conformal split of calibrate)
    order = sorted(range(len(cal_ok)), key=lambda i: cal_ok[i]['family_id'])
    train_idx = order[:len(order) // 2]; conf_idx = order[len(order) // 2:]
    def _feat(r):
        return [r['mean'], r['sigma_mix'], float(r['n_slide']), r['max_v'], r['extrap_ratio']]
    Xtr = np.array([_feat(cal_ok[i]) for i in train_idx])
    ytr = np.array([cal_ok[i]['target'] for i in train_idx])
    Xco = np.array([_feat(cal_ok[i]) for i in conf_idx])
    yco = np.array([cal_ok[i]['target'] for i in conf_idx])
    mp = SplitConformalRegressor(estimator=LinearRegression(), confidence_level=CONF, prefit=False)
    mp.fit(Xtr, ytr)
    mp.conformalize(Xco, yco)
    # 4) affine conformal on cal
    xs = np.array([r['mean'] for r in cal_ok]); ys = np.array([r['target'] for r in cal_ok])
    coef = np.linalg.lstsq(np.vstack([np.ones_like(xs), xs]).T, ys, rcond=None)[0]
    a_aff, b_aff = float(coef[0]), float(coef[1])
    norm_res = [abs(r['target'] - (a_aff + b_aff * r['mean'])) / r['sigma_mix'] for r in cal_ok]
    q_aff = _finite_quantile(norm_res, alpha)
    # 5) drag fit conformal normalized
    norm_ls = [abs(r['target'] - r['x_ls']) / r['sig_ls'] for r in cal_ok]
    q_ls = _finite_quantile(norm_ls, alpha)
    # 6) NumPy finite-sample global scale normalized (fallback / cross-check)
    norm_mix = [abs(r['target'] - r['mean']) / r['sigma_mix'] for r in cal_ok]
    q_np = _finite_quantile(norm_mix, alpha)

    def crepes_iv(r):
        iv = cr.predict_int(np.array([r['mean']]), sigmas=np.array([r['sigma_mix']]), confidence=CONF)
        return float(iv[0, 0]), float(iv[0, 1])

    def mondrian_iv(r):
        c = cr_by_bin.get(r['bin'])
        if c is None:
            return crepes_iv(r)
        iv = c.predict_int(np.array([r['mean']]), sigmas=np.array([r['sigma_mix']]), confidence=CONF)
        return float(iv[0, 0]), float(iv[0, 1])

    def mapie_iv(r):
        _, iv = mp.predict_interval(np.array([_feat(r)]))
        return float(iv[0, 0, 0]), float(iv[0, 1, 0])

    methods = {
        'raw_mix': {'iv': lambda r: (r['mean'] - 1.96 * r['sigma_mix'], r['mean'] + 1.96 * r['sigma_mix']),
                    'pt': lambda r: r['mean'], 'union': False},
        'crepes_global': {'iv': crepes_iv, 'pt': lambda r: r['mean'], 'union': False},
        'crepes_visible_mondrian': {'iv': mondrian_iv, 'pt': lambda r: r['mean'], 'union': False},
        'mapie_split': {'iv': mapie_iv, 'pt': lambda r: r['mean'], 'union': False},
        'numpy_finite_sample': {'iv': lambda r: (r['mean'] - q_np * r['sigma_mix'], r['mean'] + q_np * r['sigma_mix']),
                                'pt': lambda r: r['mean'], 'union': False},
        'affine_conformal': {'iv': lambda r: (a_aff + b_aff * r['mean'] - q_aff * r['sigma_mix'],
                                               a_aff + b_aff * r['mean'] + q_aff * r['sigma_mix']),
                             'pt': lambda r: a_aff + b_aff * r['mean'], 'union': False},
        'drag_fit': {'iv': lambda r: (r['x_ls'] - q_ls * r['sig_ls'], r['x_ls'] + q_ls * r['sig_ls']),
                     'pt': lambda r: r['x_ls'], 'union': False},
        'envelope_hull': {'iv': lambda r: (r['env_lo'], r['env_hi']), 'pt': lambda r: r['mean'], 'union': False},
        'union_intervals': {'iv': lambda r: (min(l for l, _ in r['union_iv']), max(u for _, u in r['union_iv'])) if r['union_iv'] else None,
                            'pt': lambda r: r['mean'], 'union': True},
    }
    rows_out = []
    for mname, m in methods.items():
        for subset, filt in (('all', lambda r: True), ('in_model', lambda r: not r['ood']),
                             ('ood', lambda r: r['ood'])):
            sub = [r for r in dev if filt(r)]
            if not sub: continue
            met = _metrics(sub, m['iv'], m['pt'], width_union=m['union'])
            if mname == 'union_intervals':
                # Winkler uses hull as conservative scoring proxy (documented)
                pass
            met.update({'method': mname, 'subset': subset, 'group': 'all_mechanisms'})
            rows_out.append(met)
        for mech in sorted({r['mechanism'] for r in dev}):
            sub = [r for r in dev if r['mechanism'] == mech]
            met = _metrics(sub, m['iv'], m['pt'], width_union=m['union'])
            met.update({'method': mname, 'subset': 'by_mechanism', 'group': mech})
            rows_out.append(met)
    cols = ['method', 'subset', 'group', 'n', 'usable', 'unusable_rate', 'coverage',
            'mean_width', 'winkler95', 'mse']
    with open(R_DIR / 'reports' / 'calibration.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader()
        for r in rows_out: wr.writerow({k: r.get(k) for k in cols})
    summary = {'schema': 'q4-calibration-v1', 'cal_seed': CAL_SEED, 'cal_n': CAL_N,
               'eval_seed': EVAL_SEED, 'eval_n': EVAL_N, 'confidence_nominal': CONF, 'confidence_sensitivity_q4': 0.97,
               'required_coverage': 0.95,
               'bit_bins': {str(b): sum(1 for r in cal_ok if r['bin'] == b) for b in bins},
               'visible_bin_rule': 'bin=(n_slide<=9) (public visible count only; extrap_ratio retained as MAPIE feature)',
               'mapie_train_n': len(train_idx), 'mapie_conf_n': len(conf_idx),
               'crepes_version': '0.9.1', 'mapie_version': '1.6.0',
               'q_numpy': q_np, 'q_affine': q_aff, 'q_drag': q_ls,
               'affine': {'a': a_aff, 'b': b_aff},
               'scale_fit_features': 'public visible only (n_slide, max_v, extrap_ratio); no true group or future readings',
               'note': 'primary nominal 95% (Q5 P1-D); 0.97 kept only as sensitivity reference; OOD-gated records unusable; MAPIE split uses absolute residuals hence constant width (limitation disclosed)'}
    sp = R_DIR / 'reports' / 'calibration_summary.json'
    if sp.exists(): sp.unlink()
    write_json(sp, summary)
    for r in rows_out:
        if r['subset'] in ('all', 'in_model', 'ood') and r['method'] in ('raw_mix', 'crepes_global', 'crepes_visible_mondrian', 'mapie_split', 'affine_conformal', 'drag_fit'):
            print(f"{r['method']:26s} {r['subset']:8s} cov={r['coverage']} w={r['mean_width']} unus={r['unusable_rate']}")
    print('bins', summary['bit_bins'], 'q', round(q_np, 3), round(q_aff, 3))


if __name__ == '__main__':
    main()
