"""Hypothesis diagnosis + action layer for the Q2 dual-task experiment.

Diagnosis is a pure function of the shared evidence (never reads task fields, task id or truth).
Action selection consumes diagnosis + task public fields, and uses a common action grid.
"""
import math
import numpy as np

from paired import physics as PH

HYP_NAMES = ('const_nom', 'const_sensor', 'linear_nom', 'linear_sensor', 'robust_outlier', 'mu_free')
HYP_PRIORS = np.array([0.24, 0.16, 0.18, 0.12, 0.16, 0.14])
K_GRID = np.round(np.arange(0.0, 3.0001, 0.01), 4)
K_GRID[0] = 1e-9
MU_GRID = np.round(np.arange(0.15, 0.4501, 0.001), 4)
HUBER_K = 3.0


def _erf_cdf(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    it = np.nditer(z, flags=['multi_index'])
    for v in it:
        out[it.multi_index] = 0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0)))
    return out


def _huber_chi2(resid, sigma, k=HUBER_K):
    u = np.abs(np.asarray(resid, dtype=float)) / sigma
    rho = np.where(u <= k, 0.5 * u * u, k * u - 0.5 * k * k)
    return float(2.0 * np.sum(rho))


def _robust_rmse(resid, floor=0.020):
    """Robust residual scale (MAD) so a single unrelated bad record does not blow up
    every hypothesis' predictive sigma and force blanket pausing."""
    r = np.asarray(resid, dtype=float)
    if r.size == 0:
        return float(floor)
    med = float(np.median(r))
    mad = 1.4826 * float(np.median(np.abs(r - med)))
    if mad < 0.015:
        # fall back to trimmed RMS when MAD degenerates (near-constant residuals)
        cap = max(0.03, 3.0 * mad)
        rc = np.clip(r - med, -cap, cap)
        mad = float(np.sqrt(np.mean(rc * rc)))
    return max(float(floor), float(mad))


def _calib_fit(calib):
    if not calib:
        return None
    pos = np.array([r['position'] for r in calib], dtype=float)
    val = np.array([r['value'] for r in calib], dtype=float)
    x = pos - PH.L_CAM
    y = val - PH.L_CAM
    xm = x.mean()
    ym = y.mean()
    var = float(np.sum((x - xm) ** 2))
    s = float(np.sum((x - xm) * (y - ym)) / var) if var > 1e-12 else 1.0
    b = float(ym - s * xm)
    if not (0.5 <= s <= 1.5):
        # degenerate direction: signal invalid calibration
        return None
    return s, b


def diagnose(evidence, compat_floor=0.05, compat_rel=0.08):
    """Return diagnosis over hypotheses; depends only on evidence."""
    prior = evidence.get('prior', {})
    mu_nom = float(prior.get('mu_nom', PH.MU_NOM))
    sig_s = float(prior.get('sigma_slide_m', PH.SIGMA_SLIDE))
    sig_c = float(prior.get('sigma_calib_m', PH.SIGMA_CALIB))
    slide = evidence.get('slide', []) or []
    calib = evidence.get('calibration', []) or []
    lock_reasons = []
    if not slide:
        lock_reasons.append('missing_slide')
    if not calib:
        lock_reasons.append('missing_calibration')
    vals = [r.get('value') for r in slide] + [r.get('value') for r in calib]
    if any(v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in vals):
        lock_reasons.append('non_finite_reading')
    # contradictory calibration at same known position
    by_pos = {}
    for r in calib:
        by_pos.setdefault(round(float(r['position']), 6), []).append(float(r['value']))
    for pos, vs in by_pos.items():
        if max(vs) - min(vs) > 0.15:
            lock_reasons.append(f'contradictory_calibration@{pos}')
    lock = bool(any(x in ('non_finite_reading', 'missing_slide') or x.startswith('contradictory')
                    for x in lock_reasons))

    v = np.array([float(r['speed']) for r in slide], dtype=float)
    y = np.array([float(r['value']) for r in slide], dtype=float)
    cf = _calib_fit(calib) if calib else None

    def calib_resid(s, b):
        if not calib:
            return 0.0
        pos = np.array([r['position'] for r in calib], dtype=float)
        val = np.array([r['value'] for r in calib], dtype=float)
        pred = PH.L_CAM + s * (pos - PH.L_CAM) + b
        return _huber_chi2(val - pred, sig_c)

    hyps = []

    # 1) const_nom: fixed nominal physical law and identity sensor
    pred_y = PH.L_CAM + 1.0 * (PH.d_const(v, mu_nom) - PH.L_CAM)
    chi = _huber_chi2(y - pred_y, sig_s) + calib_resid(1.0, 0.0)
    hyps.append({'name': 'const_nom', 'mu': mu_nom, 'k': 0.0, 's': 1.0, 'b': 0.0, 'params': 0,
                 'chi2': chi, 'rmse': _robust_rmse(y - pred_y),
                 'rmse_plain': float(np.sqrt(np.mean((y - pred_y) ** 2)))})

    # 2) const_sensor: constant law nominal mu, sensor from calibration
    s_c, b_c = cf if cf else (1.0, 0.0)
    pred_y = PH.L_CAM + s_c * (PH.d_const(v, mu_nom) - PH.L_CAM) + b_c
    chi = _huber_chi2(y - pred_y, sig_s) + calib_resid(s_c, b_c)
    xhat = PH.L_CAM + (y - b_c - PH.L_CAM) / max(abs(s_c), 1e-6)
    rmse = _robust_rmse(xhat - PH.d_const(v, mu_nom))
    hyps.append({'name': 'const_sensor', 'mu': mu_nom, 'k': 0.0, 's': s_c, 'b': b_c,
                 'params': 2 if cf else 0, 'chi2': chi, 'rmse': rmse, 'missing_calib': cf is None})

    # 3) linear_nom: linear drag, identity sensor
    # vectorised over K_GRID
    d_mat = PH.d_linear(v[None, :], K_GRID[:, None], mu_nom)  # (nk, n)
    res = y[None, :] - d_mat
    u = np.abs(res) / sig_s
    rho = np.where(u <= HUBER_K, 0.5 * u * u, HUBER_K * u - 0.5 * HUBER_K * HUBER_K)
    chi_k = 2.0 * np.sum(rho, axis=1) + calib_resid(1.0, 0.0)
    ik = int(np.argmin(chi_k))
    k_n = float(K_GRID[ik])
    rmse = _robust_rmse(y - PH.d_linear(v, k_n, mu_nom))
    hyps.append({'name': 'linear_nom', 'mu': mu_nom, 'k': k_n, 's': 1.0, 'b': 0.0,
                 'params': 1, 'chi2': float(chi_k[ik]), 'rmse': rmse})

    # 4) linear_sensor: linear drag with de-sensored slide records
    xhat = PH.L_CAM + (y - b_c - PH.L_CAM) / max(abs(s_c), 1e-6)
    res2 = xhat[None, :] - PH.d_linear(v[None, :], K_GRID[:, None], mu_nom)
    pred_y2 = PH.L_CAM + s_c * (PH.d_linear(v[None, :], K_GRID[:, None], mu_nom) - PH.L_CAM) + b_c
    u2 = np.abs(y[None, :] - pred_y2) / sig_s
    rho2 = np.where(u2 <= HUBER_K, 0.5 * u2 * u2, HUBER_K * u2 - 0.5 * HUBER_K * HUBER_K)
    chi_k2 = 2.0 * np.sum(rho2, axis=1) + calib_resid(s_c, b_c)
    ik2 = int(np.argmin(chi_k2))
    k_s = float(K_GRID[ik2])
    rmse = _robust_rmse(xhat - PH.d_linear(v, k_s, mu_nom))
    hyps.append({'name': 'linear_sensor', 'mu': mu_nom, 'k': k_s, 's': s_c, 'b': b_c,
                 'params': 3 if cf else 1, 'chi2': float(chi_k2[ik2]), 'rmse': rmse,
                 'missing_calib': cf is None})

    # 5) robust_outlier: constant law with free mu (Huber) + calibration sensor fit
    pred_mat = PH.L_CAM + s_c * (PH.d_const(v[None, :], MU_GRID[:, None]) - PH.L_CAM) + b_c
    # d_const returns (len(mu), len(v)) when mu array
    u3 = np.abs(y[None, :] - pred_mat) / sig_s
    rho3 = np.where(u3 <= HUBER_K, 0.5 * u3 * u3, HUBER_K * u3 - 0.5 * HUBER_K * HUBER_K)
    chi_m = 2.0 * np.sum(rho3, axis=1) + calib_resid(s_c, b_c)
    im = int(np.argmin(chi_m))
    mu_r = float(MU_GRID[im])
    xhat_c = PH.L_CAM + (y - b_c - PH.L_CAM) / max(abs(s_c), 1e-6)
    resid_r = xhat_c - PH.d_const(v, mu_r)
    rmse_r = _robust_rmse(resid_r)
    hyps.append({'name': 'robust_outlier', 'mu': mu_r, 'k': 0.0, 's': s_c, 'b': b_c,
                 'params': 3 if cf else 1, 'chi2': float(chi_m[im]), 'rmse': rmse_r,
                 'missing_calib': cf is None})

    # 6) mu_free: unmodeled-friction catch-all fitted by plain least squares (no outlier
    #    robustness); scored by the same Huber chi-square so weights stay comparable.
    pred_ols = PH.L_CAM + s_c * (PH.d_const(v[None, :], MU_GRID[:, None]) - PH.L_CAM) + b_c
    sse_m = np.sum((y[None, :] - pred_ols) ** 2, axis=1)
    im2 = int(np.argmin(sse_m))
    mu_u = float(MU_GRID[im2])
    chi_u = float(chi_m[im2])
    resid_u = xhat_c - PH.d_const(v, mu_u)
    rmse_u = _robust_rmse(resid_u)
    hyps.append({'name': 'mu_free', 'mu': mu_u, 'k': 0.0, 's': s_c, 'b': b_c,
                 'params': 2 if cf else 0, 'chi2': chi_u, 'rmse': rmse_u,
                 'missing_calib': cf is None})

    scores = np.array([h['chi2'] + 2.0 * h['params'] for h in hyps], dtype=float)
    scores = np.where(np.isfinite(scores), scores, 1e12)
    z = -0.5 * (scores - np.min(scores))
    like = HYP_PRIORS * np.exp(np.clip(z, -700, 0))
    w = like / np.sum(like)
    wmax = float(np.max(w))
    for h, wi in zip(hyps, w):
        h['weight'] = float(wi)
        h['compatible'] = bool(wi >= max(float(compat_floor), float(compat_rel) * wmax))
        # predictive sigma: fit RMSE and measurement floor (physical distance units)
        sigma = max(0.020, 1.15 * float(h.get('rmse', 0.03)))
        if 'missing_calib' in h and h['missing_calib']:
            sigma = max(sigma, 0.080)
        h['sigma_pred'] = float(sigma)
    # make sure argmax is in compatible set
    imax = int(np.argmax(w))
    for i, h in enumerate(hyps):
        if i == imax:
            h['compatible'] = True

    # suspicion flags from best explanation and posterior masses
    by = {h['name']: h for h in hyps}
    best = hyps[imax]
    w_drag = by['linear_nom']['weight'] + by['linear_sensor']['weight']
    w_const_nom = by['const_nom']['weight']
    w_unmodeled = by['mu_free']['weight'] + by['robust_outlier']['weight']
    w_sensor = by['const_sensor']['weight'] + by['linear_sensor']['weight']
    # outlier statistic: max absolute residual under the best hypothesis
    if best['name'] in ('linear_nom', 'linear_sensor'):
        pred_best = PH.L_CAM + best['s'] * (PH.d_linear(v, best['k'], best['mu']) - PH.L_CAM) + best['b']
    elif best['name'] in ('robust_outlier', 'mu_free', 'const_sensor'):
        pred_best = PH.L_CAM + best['s'] * (PH.d_const(v, best['mu']) - PH.L_CAM) + best['b']
    else:
        pred_best = PH.L_CAM + (PH.d_const(v, mu_nom) - PH.L_CAM)
    max_z_slide = float(np.max(np.abs(y - pred_best) / sig_s)) if len(y) else 0.0
    max_z_calib = 0.0
    if calib:
        pos = np.array([r['position'] for r in calib], dtype=float)
        val = np.array([r['value'] for r in calib], dtype=float)
        pb = PH.L_CAM + best['s'] * (pos - PH.L_CAM) + best['b']
        max_z_calib = float(np.max(np.abs(val - pb) / sig_c))
    suspect_observation = bool(max_z_slide > 4.5 or max_z_calib > 4.5)
    suspect_law = bool((w_drag + w_unmodeled >= 0.30) and (w_const_nom < 0.50 or w_drag >= 0.30))
    compat = [h['name'] for h in hyps if h['compatible']]
    unresolved = bool(len(compat) > 1)
    labels = {
        'suspect_observation': suspect_observation, 'suspect_law': suspect_law,
        'unresolved': unresolved, 'lock_alarm': lock, 'lock_reasons': lock_reasons,
        'missing_key_evidence': bool(cf is None), 'missing_calibration': bool(cf is None),
        'best_hypothesis': best['name'], 'compatible': compat,
        'w_drag': float(w_drag), 'w_sensor': float(w_sensor), 'w_unmodeled': float(w_unmodeled),
        'w_const_nom': float(w_const_nom), 'max_z_slide': max_z_slide, 'max_z_calib': max_z_calib,
        'hyp_weights': {h['name']: h['weight'] for h in hyps},
    }
    return {'labels': labels, 'hypotheses': hyps, 'evidence_sha256': evidence.get('evidence_sha256')}


def _pred_matrix(task, diag, impulses):
    hyps = diag['hypotheses']
    if task['kind'] == 'walled_independent':
        hits, _, _ = PH.task_a_hit(impulses, task['task_m'], task['task_mu'], task['e_fixed'],
                                   task['goal_m'], wall=task['wall_m'], t=task['deadline_s'],
                                   tol=task['tol_m'])
        hits = hits.astype(float)
        return np.tile(hits[None, :], (len(hyps), 1))
    goal = float(task['goal_m'])
    tol = float(task['tol_m'])
    mass = float(task['mass_kg'])
    t = float(task['deadline_s'])
    out = np.empty((len(hyps), len(impulses)), dtype=float)
    v0 = impulses / mass
    for i, h in enumerate(hyps):
        x = PH.x_nowall(v0, h['mu'], h['k'], t)
        sig = float(h['sigma_pred'])
        z_hi = (goal + tol - x) / sig
        z_lo = (goal - tol - x) / sig
        out[i] = np.clip(_erf_cdf(z_hi) - _erf_cdf(z_lo), 0.0, 1.0)
    return out


def _compat_indices(diag):
    idx = [i for i, h in enumerate(diag['hypotheses']) if h['compatible']]
    return idx or [int(np.argmax([h['weight'] for h in diag['hypotheses']]))]


def decide(method, task, diag, truth=None, params=None):
    """Return decision dict for one (method, task public, diagnosis)."""
    params = params or {}
    labels = diag['labels']
    impulses = PH.ACTION_IMPULSES
    P = _pred_matrix(task, diag, impulses) if method != 'oracle_known' else None
    weights = np.array([h['weight'] for h in diag['hypotheses']], dtype=float)
    cidx = _compat_indices(diag)
    compp = P[cidx] if P is not None else None
    wc = weights[cidx] / max(weights[cidx].sum(), 1e-12)
    mean_p = (weights[:, None] * P).sum(axis=0) if P is not None else None
    if P is not None:
        q = compp.min(axis=0)
        a_min = int(np.argmax(q))
        a_mean = int(np.argmax(mean_p))
        a_nom = int(np.argmax(P[HYP_NAMES.index('const_nom')]))
        top_i = int(np.argmax(weights))
        a_top = int(np.argmax(P[top_i]))
        q_max = float(q[a_min])
        mean_max = float(mean_p[a_mean])
        # worst hypothesis for minimax action
        worst_pos = int(np.argmin(compp[:, a_min]))
        worst_idx = cidx[worst_pos]
        worst_name = diag['hypotheses'][worst_idx]['name']
        worst_prob = float(compp[worst_pos, a_min])
        p_top = float(P[top_i, a_top])
        mean_score = mean_max
        per_h = {diag['hypotheses'][i]['name']: float(P[i, a_min]) for i in range(len(weights))}
        block = {
            'minimax_action_index': a_min, 'minimax_q': q_max,
            'worst_hypothesis': worst_name, 'worst_prob': worst_prob,
            'per_hyp_prob_at_minimax': per_h,
            'best_action_by_hyp': {diag['hypotheses'][i]['name']: float(impulses[int(np.argmax(P[i]))])
                                   for i in range(len(weights))},
            'compatible_actions_min_prob': {diag['hypotheses'][i]['name']: float(impulses[int(np.argmax(P[i]))])
                                            for i in cidx},
        }
    else:
        a_min = a_mean = a_nom = a_top = 0
        q_max = mean_max = 0.0
        p_top = 0.0
        worst_name = None
        per_h = {}
        block = {}

    lock = bool(labels['lock_alarm'])
    missing_key = bool(labels.get('missing_key_evidence', False))
    any_suspect = bool(labels['suspect_observation'] or labels['suspect_law'])

    def out(action, a_idx, why, extra=None):
        imp = None if action == 'pause' else float(impulses[a_idx])
        raw = None
        if method == 'candidate_minimax':
            raw = q_max
        elif method == 'mean_hit':
            raw = mean_max
        elif method == 'confidence_reject':
            raw = p_top
        d = {'method': method, 'action': action, 'impulse': imp, 'why': why,
             'raw_score': raw, 'p_top_hit': p_top,
             'proposed_impulse': float(impulses[a_idx]) if P is not None else None,
             'diagnosis_labels': {k: labels[k] for k in ('suspect_observation', 'suspect_law',
                                                         'unresolved', 'lock_alarm',
                                                         'missing_key_evidence', 'best_hypothesis',
                                                         'compatible')},
             'q_minimax': q_max if P is not None else None,
             'worst_hypothesis': worst_name, 'worst_prob': worst_prob if P is not None else None,
             'per_hyp_prob': per_h, 'selected_action_eval': None}
        if extra:
            d.update(extra)
        return d

    tau_exec = float(params.get('tau_minimax', 0.70))
    tau_mean = float(params.get('tau_mean', 0.70))
    tau_conf = float(params.get('tau_conf', 0.80))

    if method == 'always_pause':
        return out('pause', 0, 'always_pause')
    if method == 'always_execute':
        return out('execute', a_nom, 'always_execute_ignores_lock',
                   {'lock_breach': lock, 'selected_action_eval': block})
    if method == 'oracle_known':
        if truth is None:
            raise ValueError('oracle_known needs truth (scoring only)')
        if task['kind'] == 'walled_independent':
            hits, _, _ = PH.task_a_hit(impulses, truth['task_a']['task_m'], truth['task_a']['task_mu'],
                                       truth['task_a']['e_fixed'], truth['task_a']['goal_m'],
                                       wall=task['wall_m'], t=task['deadline_s'], tol=task['tol_m'])
            if not np.any(hits):
                return out('pause', 0, 'oracle_no_hit')
            return out('execute', int(np.argmax(hits.astype(int))), 'oracle_true_physics')
        hits, _ = PH.task_b_hit(impulses, truth['task_b']['goal_m'], truth['mu_true'], truth['k_true'],
                                mass=task['mass_kg'], t=task['deadline_s'], tol=task['tol_m'])
        if not np.any(hits):
            return out('pause', 0, 'oracle_no_hit')
        return out('execute', int(np.argmax(hits.astype(int))), 'oracle_true_physics')

    if lock:
        return out('pause', 0, 'lock_alarm_refuse')
    if method == 'candidate_minimax':
        if missing_key:
            return out('pause', a_min, 'missing_key_evidence')
        if q_max < tau_exec:
            return out('pause', a_min, 'minimax_below_tau', {'selected_action_eval': block})
        return out('execute', a_min, 'minimax_ok', {'selected_action_eval': block})
    if method in ('candidate_unified_q', 'simple_combo'):
        if any_suspect:
            return out('pause', a_nom, 'any_suspicion_pause')
        return out('execute', a_nom, 'clean_execute')
    if method == 'ignore_alarm':
        return out('execute', a_nom, 'ignore_alarm_execute')
    if method == 'device_linked_alarm':
        if task.get('same_track_as_slide') and any_suspect:
            return out('pause', a_nom, 'device_linked_alarm_pause')
        return out('execute', a_nom, 'device_not_linked_execute')
    if method == 'mean_hit':
        if missing_key:
            return out('pause', a_mean, 'missing_key_evidence')
        if mean_max < tau_mean:
            return out('pause', a_mean, 'mean_below_tau')
        return out('execute', a_mean, 'mean_threshold_ok')
    if method == 'confidence_reject':
        if missing_key:
            return out('pause', a_top, 'missing_key_evidence')
        if p_top < tau_conf:
            return out('pause', a_top, 'confidence_below_tau')
        return out('execute', a_top, 'confidence_ok')
    raise ValueError(f'unknown method {method}')


DEPLOYABLE_METHODS = ('candidate_minimax', 'candidate_unified_q', 'simple_combo', 'ignore_alarm',
                      'device_linked_alarm', 'mean_hit', 'confidence_reject', 'always_pause',
                      'always_execute')
ALL_METHODS = DEPLOYABLE_METHODS + ('oracle_known',)
