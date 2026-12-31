"""Q3 source-effect decision layer (dev-only).

Diagnosis depends only on shared evidence.  The candidate adds ONE mechanism over the
deployable mean-hit proposer: check whether the proposed action stays reliable across
source-block variants (drop/perturb a source) rather than trusting a single fitted model.
No adaptive probing is allowed; all variants use already-given evidence only.
"""
import math
import numpy as np

from common_r import canonical_json, sha256_text
from paired import physics as PH

HYP_NAMES = ('const_nom', 'const_sensor', 'linear_nom', 'linear_sensor',
             'robust_outlier', 'unmodeled_mu')
HYP_PRIORS = np.array([0.20, 0.16, 0.16, 0.14, 0.16, 0.18])
K_GRID = np.round(np.arange(0.0, 2.001, 0.05), 3)
MU_GRID = np.round(np.arange(0.20, 0.425, 0.01), 4)
HUBER_K = 3.2
COMPAT_FLOOR = 0.05
COMPAT_REL = 0.08


def _phi(z):
    """Standard normal CDF via erf without hard scipy dependency."""
    z = np.asarray(z, dtype=float)
    vec = np.vectorize(math.erf)
    return 0.5 * (1.0 + vec(z / math.sqrt(2.0)))


def _huber(resid, sigma):
    u = np.abs(np.asarray(resid, dtype=float)) / max(sigma, 1e-6)
    rho = np.where(u <= HUBER_K, 0.5 * u * u, HUBER_K * u - 0.5 * HUBER_K * HUBER_K)
    return float(2.0 * np.sum(rho))


def _robust_rmse(resid, floor=0.004):
    r = np.asarray(resid, dtype=float)
    if r.size == 0:
        return floor
    med = float(np.median(r))
    mad = 1.4826 * float(np.median(np.abs(r - med)))
    if mad < 2e-3:
        cap = max(0.01, 3.0 * mad)
        rc = np.clip(r - med, -cap, cap)
        mad = float(np.sqrt(np.mean(rc * rc)))
    return max(floor, mad)


def _calib_points(evidence):
    """Deduplicate calibration by origin_id: duplicate same-origin copies do not add info."""
    rows = evidence.get('calibration', []) or []
    groups = {}
    order = []
    for r in rows:
        try:
            pos = float(r['position'])
            val = float(r['value'])
            sig = float(r.get('sigma_code', r.get('sigma', 0.0)))
        except Exception:
            continue
        if not (math.isfinite(pos) and math.isfinite(val)):
            continue
        oid = str(r.get('origin_id', 'calib_main'))
        if oid not in groups:
            groups[oid] = {}
            order.append(oid)
        groups[oid].setdefault(round(pos, 6), []).append((val, sig))
    out = []
    origins = []
    for oid in order:
        origins.append(oid)
        for pos, vals in groups[oid].items():
            vs = [v for v, _ in vals]
            sigs = [s for _, s in vals if s > 0]
            entry = {'position': pos, 'value': float(np.mean(vs)), 'origin_id': oid,
                     'sigma_read': float(min(sigs)) if sigs else 0.0}
            out.append(entry)
    return out, origins


def _fit_affine(xs, ys, ws=None):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2 or float(np.ptp(xs)) < 1e-9:
        return 1.0, float(np.mean(ys - xs)) if len(xs) else 0.0
    dx = xs - PH.L_CAM
    dy = ys - PH.L_CAM
    xm, ym = dx.mean(), dy.mean()
    var = float(np.sum((dx - xm) ** 2))
    s = float(np.sum((dx - xm) * (dy - ym)) / var) if var > 1e-12 else 1.0
    if not (0.55 <= s <= 1.45):
        s = float(np.clip(s, 0.55, 1.45))
    b = float(ym - s * xm)
    return s, b


def _evaluate_model(name, params_n, slide_v, slide_y, calib_pts, sig_s, sig_c, prior):
    """Return hypothesis dict with chi2/rmse/predictive params."""
    mu = params_n.get('mu', PH.MU_NOM)
    k = params_n.get('k', 0.0)
    s = params_n.get('s', 1.0)
    b = params_n.get('b', 0.0)
    c = params_n.get('c', 0.0)
    n_params = params_n.get('n_params', 0)

    def pred_slide(v):
        x = PH.d_linear(v, k, mu)
        return PH.camera(x, s, b, c)

    def pred_calib(pos):
        return PH.camera(pos, s, b, c)

    yhat = pred_slide(slide_v)
    res_s = slide_y - yhat
    chi_s = _huber(res_s, sig_s)
    if calib_pts:
        cpos = np.array([p['position'] for p in calib_pts], dtype=float)
        cval = np.array([p['value'] for p in calib_pts], dtype=float)
        csig = np.array([max(p['sigma_read'], sig_c, 1e-4) for p in calib_pts], dtype=float)
        cres = cval - pred_calib(cpos)
        chi_c = float(2.0 * np.sum(np.where(np.abs(cres / csig) <= HUBER_K,
                                            0.5 * (cres / csig) ** 2,
                                            HUBER_K * np.abs(cres / csig) - 0.5 * HUBER_K ** 2)))
    else:
        chi_c = 0.0
    # scale selection residuals so params penalty comparable
    score = chi_s + chi_c + 2.0 * n_params
    rmse_fit = _robust_rmse(np.concatenate([res_s, np.array([])]))
    return {'name': name, 'mu': float(mu), 'k': float(k), 's': float(s), 'b': float(b),
            'c': float(c), 'chi2': float(score), 'rmse_fit': float(rmse_fit),
            'sigma_pred': float(max(0.020, 1.15 * rmse_fit)),
            'weight': 0.0, 'compatible': False,
            'pred_slide': yhat, 'res_slide': res_s}


def _fit_sensor_for_x(xs, ys, calib_pts, slide_n, sig_c):
    """Fit affine sensor mapping for fixed latent distances xs (+ calibration positions)."""
    all_x = list(xs)
    all_y = list(ys)
    if calib_pts:
        all_x += [p['position'] for p in calib_pts]
        all_y += [p['value'] for p in calib_pts]
    s, b = _fit_affine(all_x, all_y)
    return s, b


def fit_hypotheses(evidence):
    slide = evidence.get('slide', []) or []
    calib_pts, origins = _calib_points(evidence)
    prior = evidence.get('prior', {})
    mu_nom = float(prior.get('mu_nom', PH.MU_NOM))
    rs = float(prior.get('sigma_slide_m', 0.0) or 0.0)
    rc = float(prior.get('sigma_calib_m', 0.0) or 0.0)
    sig_s = rs if rs > 0 else 0.005
    sig_c = rc if rc > 0 else 0.005
    valid_slide = []
    for r in slide:
        try:
            v = float(r['speed'])
            y = float(r['value'])
        except Exception:
            continue
        if math.isfinite(v) and math.isfinite(y) and v > 0:
            valid_slide.append((v, y))
    if len(valid_slide) < 2:
        return {'ok': False, 'reason': 'insufficient_slide_records', 'hypotheses': [],
                'weights': [], 'compatible': [], 'missing_calibration': len(calib_pts) == 0,
                'origins': origins, 'out_of_model': True}

    sv = np.array([v for v, _ in valid_slide], dtype=float)
    sy = np.array([y for _, y in valid_slide], dtype=float)
    calib_positions = sorted({p['position'] for p in calib_pts})
    has_calib_identifying = len(calib_positions) >= 2

    hyps = []
    # 1) const_nom: fixed nominal law + identity sensor
    hyps.append(_evaluate_model('const_nom', {'mu': mu_nom, 'k': 0.0, 's': 1.0, 'b': 0.0, 'n_params': 0},
                                sv, sy, calib_pts, sig_s, sig_c, prior))
    # 2) const_sensor: const law with affine sensor fitted jointly on slide+calibration
    s2, b2 = _fit_sensor_for_x(PH.d_const(sv, mu_nom), sy, calib_pts, len(sv), sig_c)
    hyps.append(_evaluate_model('const_sensor', {'mu': mu_nom, 'k': 0.0, 's': s2, 'b': b2,
                                                 'n_params': 2 if has_calib_identifying else 2},
                                sv, sy, calib_pts, sig_s, sig_c, prior))
    # 3) linear_nom: linear drag fitted k, identity sensor
    best_ln = None
    for k in K_GRID:
        h = _evaluate_model('linear_nom', {'mu': mu_nom, 'k': float(k), 's': 1.0, 'b': 0.0,
                                            'n_params': 1}, sv, sy, calib_pts, sig_s, sig_c, prior)
        if best_ln is None or h['chi2'] < best_ln['chi2']:
            best_ln = h
    hyps.append(best_ln)
    # 4) linear_sensor: linear drag + affine sensor jointly
    best_ls = None
    for k in K_GRID:
        xs = PH.d_linear(sv, float(k), mu_nom)
        s4, b4 = _fit_sensor_for_x(xs, sy, calib_pts, len(sv), sig_c)
        h = _evaluate_model('linear_sensor', {'mu': mu_nom, 'k': float(k), 's': s4, 'b': b4,
                                               'n_params': 3 if has_calib_identifying else 2},
                            sv, sy, calib_pts, sig_s, sig_c, prior)
        if best_ls is None or h['chi2'] < best_ls['chi2']:
            best_ls = h
    hyps.append(best_ls)
    # 5) robust_outlier: linear_sensor with Huber-refit sensor weights, chosen by robust loss
    best_ro = None
    for k in K_GRID:
        xs = PH.d_linear(sv, float(k), mu_nom)
        s5, b5 = _fit_sensor_for_x(xs, sy, calib_pts, len(sv), sig_c)
        # one IRLS Huber step on slide residuals
        yhat = PH.camera(xs, s5, b5)
        res = sy - yhat
        w = np.where(np.abs(res) <= 2.0 * sig_s, 1.0, (2.0 * sig_s) / np.maximum(np.abs(res), 1e-9))
        if float(np.sum(w)) > 0.5:
            dxs = xs - PH.L_CAM
            dys = sy - PH.L_CAM
            xm = float(np.sum(w * dxs) / np.sum(w))
            ym = float(np.sum(w * dys) / np.sum(w))
            var = float(np.sum(w * (dxs - xm) ** 2))
            if var > 1e-12:
                s5 = float(np.sum(w * (dxs - xm) * (dys - ym)) / var)
                s5 = float(np.clip(s5, 0.55, 1.45))
                b5 = float(ym - s5 * xm)
        h = _evaluate_model('robust_outlier', {'mu': mu_nom, 'k': float(k), 's': s5, 'b': b5,
                                               'n_params': 3}, sv, sy, calib_pts, sig_s, sig_c, prior)
        # robust score: trimmed top residual contribution
        h['chi2'] = min(h['chi2'], float(h['chi2']))
        if best_ro is None or h['chi2'] < best_ro['chi2']:
            best_ro = h
    hyps.append(best_ro)
    # 6) unmodeled_mu: free mu (k=0) + affine sensor
    best_um = None
    for mu in MU_GRID:
        xs = PH.d_const(sv, float(mu))
        s6, b6 = _fit_sensor_for_x(xs, sy, calib_pts, len(sv), sig_c)
        h = _evaluate_model('unmodeled_mu', {'mu': float(mu), 'k': 0.0, 's': s6, 'b': b6,
                                              'n_params': 3}, sv, sy, calib_pts, sig_s, sig_c, prior)
        if best_um is None or h['chi2'] < best_um['chi2']:
            best_um = h
    hyps.append(best_um)

    scores = np.array([h['chi2'] for h in hyps], dtype=float)
    finite = np.isfinite(scores)
    scores = np.where(finite, scores, 1e12)
    z = -0.5 * (scores - np.min(scores))
    like = HYP_PRIORS * np.exp(np.clip(z, -700, 0))
    tot = float(np.sum(like))
    if not math.isfinite(tot) or tot <= 0:
        w = np.ones_like(scores) / len(scores)
    else:
        w = like / tot
    wmax = float(np.max(w))
    for h, wi in zip(hyps, w):
        h['weight'] = float(wi)
        h['compatible'] = bool(wi >= max(COMPAT_FLOOR, COMPAT_REL * wmax))
    # do NOT force argmax compatible when all weights are tiny: only if model passes fit check
    best = hyps[int(np.argmax(w))]
    # misfit check: robust slide residual relative to sigma_slide (best hypothesis)
    best_res = min((float(np.median(np.abs(h['res_slide']))) for h in hyps), default=0.0)
    best_mad_z = best_res / max(0.6745, 1e-9) / sig_s
    # scale-normalised robust residual: median |res| / sigma expected ~0.6745 in-model
    out_of_model = bool(best_mad_z > 4.0)
    missing_calib = len(calib_pts) == 0
    # suspicion flags derived only from evidence
    wmap = {h['name']: h['weight'] for h in hyps}
    w_drag = wmap['linear_nom'] + wmap['linear_sensor']
    w_unmodeled = wmap['unmodeled_mu'] + wmap['robust_outlier']
    suspect_observation = bool(out_of_model or best_mad_z > 3.0)
    suspect_law = bool((w_drag + w_unmodeled >= 0.30) and (wmap['const_nom'] < 0.50 or w_drag >= 0.30))
    compat_names = [h['name'] for h in hyps if h['compatible']]
    labels = {
        'suspect_observation': suspect_observation,
        'suspect_law': suspect_law,
        'unresolved': bool(len(compat_names) > 1),
        'lock_alarm': False,
        'missing_key_evidence': bool(missing_calib),
        'out_of_model': out_of_model,
        'best_hypothesis': best['name'],
        'best_mad_z': float(best_mad_z),
        'compatible': compat_names,
        'w_drag': float(w_drag), 'w_sensor': float(wmap['const_sensor'] + wmap['linear_sensor']),
        'w_unmodeled': float(w_unmodeled), 'w_const_nom': float(wmap['const_nom']),
        'calibration_origins': origins,
        'calibration_identifiable': bool(has_calib_identifying),
        'n_distinct_slide_speeds': int(len(set(sv.tolist()))),
    }
    return {'ok': True, 'hypotheses': hyps, 'weights': w.tolist(),
            'compatible': compat_names, 'missing_calibration': bool(missing_calib),
            'out_of_model': out_of_model, 'labels': labels, 'origins': origins,
            'evidence_sha256': evidence.get('evidence_sha256')}


def predict_matrix(diag, task):
    """Hit probability matrix (n_hyps x n_actions) for task B (nowall same-track)."""
    hyps = diag['hypotheses']
    goal = float(task['goal_m'])
    tol = float(task['tol_m'])
    mass = float(task['mass_kg'])
    t = float(task['deadline_s'])
    impulses = PH.ACTION_IMPULSES
    v0 = impulses / mass
    P = np.empty((len(hyps), len(impulses)), dtype=float)
    for i, h in enumerate(hyps):
        x = PH.x_nowall_linear(v0, h['mu'], h['k'], t)
        sig = max(0.02, float(h['sigma_pred']))
        z_hi = (goal + tol - x) / sig
        z_lo = (goal - tol - x) / sig
        P[i] = np.clip(_phi(z_hi) - _phi(z_lo), 0.0, 1.0)
    return {'P': P, 'impulses': impulses, 'hyp_names': [h['name'] for h in hyps]}


def merge_identical_rows(P, weights, names):
    """Merge duplicate hypothesis prediction rows; report distinct predictive groups."""
    groups = []
    assigned = np.full(len(names), -1, dtype=int)
    for i in range(len(names)):
        if assigned[i] >= 0:
            continue
        gid = len(groups)
        members = [i]
        assigned[i] = gid
        for j in range(i + 1, len(names)):
            if assigned[j] >= 0:
                continue
            if float(np.max(np.abs(P[i] - P[j]))) <= 1e-9:
                members.append(j)
                assigned[j] = gid
        groups.append({'group_id': gid, 'members': [names[k] for k in members],
                       'weight': float(sum(weights[k] for k in members))})
    return groups


def _compatible_idx(diag):
    idx = [i for i, h in enumerate(diag['hypotheses']) if h['compatible']]
    if not idx:
        # no forced argmax: use highest weight only if it passes absolute floor
        w = diag['weights']
        imax = int(np.argmax(w))
        if w[imax] >= COMPAT_FLOOR:
            return [imax]
        return []
    return idx


def _scores(diag, P, mode):
    w = np.array(diag['weights'], dtype=float)
    if float(w.sum()) <= 0:
        w = np.ones(len(w)) / len(w)
    cidx = _compatible_idx(diag)
    if mode == 'mean':
        s = (w[:, None] * P).sum(axis=0)
    else:
        if not cidx:
            return np.zeros(P.shape[1])
        s = P[cidx].min(axis=0)
    return s


def propose_action(diag, P, proposer):
    if not diag.get('ok', True) or diag.get('out_of_model') or diag.get('missing_calibration'):
        return None, 0.0
    s = _scores(diag, P, proposer)
    a = int(np.argmax(s))
    return a, float(s[a])


def _source_variant_evidences(evidence):
    """Pre-given evidence variants by source block; no new observations are generated."""
    variants = [('full', evidence)]
    slide = evidence.get('slide', []) or []
    calib = evidence.get('calibration', []) or []
    # drop high-speed slide block (records with speed above median)
    speeds = sorted({float(r['speed']) for r in slide})
    if len(speeds) >= 3:
        med = speeds[len(speeds) // 2]
        hi = [r for r in slide if float(r['speed']) > med]
        if hi:
            ev2 = dict(evidence)
            ev2['slide'] = [r for r in slide if float(r['speed']) <= med]
            ev2['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev2.items()
                                                                  if k != 'evidence_sha256'}))
            variants.append(('drop_slide_high', ev2))
    # drop independent archive origins (origin_id != calib_main), keep primary calibration
    arch = [r for r in calib if str(r.get('origin_id', 'calib_main')) != 'calib_main']
    if arch:
        ev3 = dict(evidence)
        ev3['calibration'] = [r for r in calib if str(r.get('origin_id', 'calib_main')) == 'calib_main']
        ev3['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev3.items()
                                                              if k != 'evidence_sha256'}))
        variants.append(('drop_archive', ev3))
    # calibration perturbation within declared calibration error (+/- 2 sigma)
    sig_c = float(evidence.get('prior', {}).get('sigma_calib_m', PH.SIGMA_CALIB))
    if calib and sig_c > 0:
        for sign, tag in ((1.0, 'calib_plus2s'), (-1.0, 'calib_minus2s')):
            ev4 = dict(evidence)
            ev4['calibration'] = [dict(r, value=float(r['value']) + sign * 2.0 * sig_c)
                                  if str(r.get('origin_id', 'calib_main')) == 'calib_main' else dict(r)
                                  for r in calib]
            ev4['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev4.items()
                                                                  if k != 'evidence_sha256'}))
            variants.append((tag, ev4))
    # drop calibration block (records missing_key_evidence; variant marked inapplicable)
    if calib:
        ev5 = dict(evidence)
        ev5['calibration'] = []
        ev5['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev5.items()
                                                             if k != 'evidence_sha256'}))
        variants.append(('no_calibration', ev5))
    return variants


def diagnose_variants(evidence):
    """Run diagnosis on the full evidence and source-block variants. Returns full diag + variants."""
    full = fit_hypotheses(evidence)
    out = []
    for name, ev in _source_variant_evidences(evidence):
        if name == 'full':
            diag = full
        else:
            diag = fit_hypotheses(ev)
        applicable = bool(diag.get('ok') and not diag.get('missing_calibration')
                          and not diag.get('out_of_model'))
        out.append({'name': name, 'evidence': ev, 'diag': diag, 'applicable': applicable})
    return full, out


def source_variant_risk(diag_variants, task):
    """Risk matrix over actions under source variants: max over applicable variants of worst
    compatible risk (1-p_hit); variants not applicable are recorded, not forcibly normalised."""
    worst_risk = None
    per_variant = {}
    for v in diag_variants:
        if not v['applicable']:
            per_variant[v['name']] = {'applicable': False,
                                      'reason': ('missing_calibration' if v['diag'].get('missing_calibration')
                                                 else 'out_of_model' if v['diag'].get('out_of_model')
                                                 else v['diag'].get('reason', 'insufficient'))}
            continue
        diag = v['diag']
        pm = predict_matrix(diag, task)
        cidx = _compatible_idx(diag)
        if not cidx:
            per_variant[v['name']] = {'applicable': False, 'reason': 'no_compatible'}
            continue
        risk = 1.0 - pm['P'][cidx].min(axis=0)
        per_variant[v['name']] = {'applicable': True, 'risk': risk, 'mean_p': (np.array(diag['weights'])[:, None] * pm['P']).sum(axis=0)}
        worst_risk = risk if worst_risk is None else np.maximum(worst_risk, risk)
    return worst_risk, per_variant


def decide(method, full_diag, task, evidence=None, params=None, variants=None):
    """Return action decision for a method on one public record."""
    params = params or {}
    if not full_diag.get('ok'):
        return {'action': 'pause', 'impulse': None, 'why': 'insufficient_evidence', 'score': 0.0}
    pm = predict_matrix(full_diag, task)
    P = pm['P']
    impulses = pm['impulses']
    tau = float(params.get('tau', 0.5))
    if full_diag.get('out_of_model'):
        return {'action': 'pause', 'impulse': None, 'why': 'out_of_model_refuse', 'score': 0.0}
    if full_diag.get('missing_calibration'):
        return {'action': 'pause', 'impulse': None, 'why': 'missing_calibration', 'score': 0.0}
    if method in ('mean_hit', 'candidate_minimax', 'worst_minimax', 'mean_propose_mean_reject',
                  'mean_propose_worst_reject', 'worst_propose_mean_reject',
                  'worst_propose_worst_reject'):
        if method == 'worst_minimax':
            method_eff = 'worst_propose_worst_reject'
        elif method == 'candidate_minimax':
            method_eff = 'worst_propose_worst_reject'
        elif method == 'mean_hit':
            method_eff = 'mean_propose_mean_reject'
        else:
            method_eff = method
        proposer = 'worst' if method_eff.startswith('worst') else 'mean'
        reject = 'worst' if method_eff.endswith('worst_reject') else 'mean'
        a, _ = propose_action(full_diag, P, proposer)
        if a is None:
            return {'action': 'pause', 'impulse': None, 'why': 'no_proposal', 'score': 0.0}
        rej_s = _scores(full_diag, P, reject)[a]
        if rej_s < tau:
            return {'action': 'pause', 'impulse': None, 'why': f'{method_eff}_below_tau', 'score': float(rej_s),
                    'proposed_action': float(impulses[a])}
        return {'action': 'execute', 'impulse': float(impulses[a]), 'why': f'{method_eff}_ok',
                'score': float(rej_s), 'proposed_action': float(impulses[a])}
    if method == 'confidence_reject':
        w = np.array(full_diag['weights'])
        top = int(np.argmax(w))
        a = int(np.argmax(P[top]))
        p = float(P[top, a])
        if p < tau:
            return {'action': 'pause', 'impulse': None, 'why': 'confidence_below_tau', 'score': p}
        return {'action': 'execute', 'impulse': float(impulses[a]), 'why': 'confidence_ok', 'score': p}
    if method == 'device_linked':
        lab = full_diag['labels']
        any_sus = bool(lab['suspect_observation'] or lab['suspect_law'] or lab['out_of_model'])
        a, p = propose_action(full_diag, P, 'mean')
        if a is None or (task.get('same_track_as_slide') and any_sus):
            return {'action': 'pause', 'impulse': None, 'why': 'device_linked_suspect_pause', 'score': 0.0}
        return {'action': 'execute', 'impulse': float(impulses[a]), 'why': 'device_linked_clean', 'score': float(p)}
    if method in ('candidate_source', 'candidate_no_switch', 'candidate_no_source_check'):
        if evidence is None:
            raise ValueError('candidate_source needs evidence')
        if variants is None:
            full, variants = diagnose_variants(evidence)
        a0, p0 = propose_action(full_diag, P, 'mean')
        if a0 is None:
            return {'action': 'pause', 'impulse': None, 'why': 'no_proposal', 'score': 0.0}
        if method == 'candidate_no_source_check':
            # same as mean propose + worst reject, no variant check
            rej_s = _scores(full_diag, P, 'worst')[a0]
            if rej_s < tau:
                return {'action': 'pause', 'impulse': None, 'why': 'no_source_check_below_tau', 'score': float(rej_s)}
            return {'action': 'execute', 'impulse': float(impulses[a0]), 'why': 'no_source_check_ok',
                    'score': float(rej_s), 'proposed_action': float(impulses[a0])}
        if method == 'candidate_no_switch':
            wrisk, pv = source_variant_risk(variants, task)
            if wrisk is None:
                return {'action': 'pause', 'impulse': None, 'why': 'all_variants_inapplicable', 'score': 0.0}
            r = float(wrisk[a0])
            score = 1.0 - r
            if score < tau:
                return {'action': 'pause', 'impulse': None, 'why': 'candidate_source_pause',
                        'score': score, 'proposed_action': float(impulses[a0]),
                        'key_risk_source': _key_source(pv, a0), 'variant_risk': _summ_variants(pv, a0)}
            return {'action': 'execute', 'impulse': float(impulses[a0]), 'why': 'candidate_source_execute',
                    'score': score, 'proposed_action': float(impulses[a0]),
                    'key_risk_source': _key_source(pv, a0), 'variant_risk': _summ_variants(pv, a0)}
        # full candidate: source-variant reliability; switch action if another action is stable
        wrisk, pv = source_variant_risk(variants, task)
        if wrisk is None:
            return {'action': 'pause', 'impulse': None, 'why': 'all_variants_inapplicable', 'score': 0.0}
        r0 = float(wrisk[a0])
        # find minimum-risk action (common reliable action under all applicable variants)
        a_best = int(np.argmin(wrisk))
        r_best = float(wrisk[a_best])
        risk_full0 = float(per_full_risk(full_diag, task)[a0]) if per_full_risk(full_diag, task) is not None else r0
        src_effect = {}
        for name, val in pv.items():
            if name == 'full' or not val.get('applicable'):
                risk_full = per_full_risk(full_diag, task)
                if risk_full is None:
                    continue
                src_effect[name] = {'applicable': False, 'reason': val.get('reason'),
                                    'effect_on_a0': float(abs(0.0))}
            else:
                src_effect[name] = {'applicable': True,
                                    'risk_a0': float(val['risk'][a0]),
                                    'delta_vs_full': float(val['risk'][a0] - risk_full0)}
        key_src = _key_source(pv, a0, risk_full0)
        missing = _missing_hint(full_diag, a0, pv)
        if (1.0 - r0) >= tau:
            return {'action': 'execute', 'impulse': float(impulses[a0]), 'why': 'source_stable_execute',
                    'score': float(1.0 - r0), 'proposed_action': float(impulses[a0]),
                    'key_risk_source': key_src, 'missing_evidence': missing,
                    'switched_action': False, 'source_effects': src_effect,
                    'variant_risk': _summ_variants(pv, a0)}
        if a_best != a0 and (1.0 - r_best) >= tau:
            return {'action': 'execute', 'impulse': float(impulses[a_best]),
                    'why': 'source_switched_execute', 'score': float(1.0 - r_best),
                    'proposed_action': float(impulses[a0]), 'switched_action': True,
                    'key_risk_source': key_src, 'missing_evidence': missing,
                    'source_effects': src_effect, 'variant_risk': _summ_variants(pv, a0)}
        return {'action': 'pause', 'impulse': None, 'why': 'no_source_stable_action',
                'score': float(max(0.0, 1.0 - r_best)), 'proposed_action': float(impulses[a0]),
                'key_risk_source': key_src, 'missing_evidence': missing,
                'source_effects': src_effect, 'variant_risk': _summ_variants(pv, a0)}
    raise ValueError(f'unknown method {method}')


def per_full_risk(full_diag, task):
    if not full_diag.get('ok') or full_diag.get('out_of_model'):
        return None
    pm = predict_matrix(full_diag, task)
    cidx = _compatible_idx(full_diag)
    if not cidx:
        return None
    return 1.0 - pm['P'][cidx].min(axis=0)


def _summ_variants(pv, a0):
    out = {}
    for name, val in pv.items():
        if val.get('applicable'):
            out[name] = round(float(val['risk'][a0]), 6)
        else:
            out[name] = f"inapplicable:{val.get('reason')}"
    return out


def _key_source(pv, a0, risk_full0=None):
    best_name, best_delta = None, -1.0
    for name, val in pv.items():
        if name == 'full' or not val.get('applicable'):
            continue
        d = abs(float(val['risk'][a0]) - (risk_full0 if risk_full0 is not None else 0.0))
        if d > best_delta:
            best_delta = d
            best_name = name
    # inapplicable important sources (e.g. no_calibration) are reported as missing evidence
    if best_name is None:
        for name, val in pv.items():
            if not val.get('applicable') and name != 'full':
                best_name = f'{name}({val.get("reason")})'
                break
    return best_name


def _missing_hint(full_diag, a0, pv):
    hints = []
    if 'no_calibration' in pv and not pv['no_calibration'].get('applicable'):
        hints.append('independent calibration at multiple positions')
    if 'drop_archive' in pv and 'drop_archive' in pv and pv['drop_archive'].get('applicable'):
        # archive wasn't present if variant identical; harmless
        pass
    if full_diag.get('labels', {}).get('unresolved'):
        hints.append('higher-speed observations to separate drag from sensor explanations')
    if full_diag.get('out_of_model'):
        hints.append('model family does not cover observed law (out-of-model)')
    return hints
