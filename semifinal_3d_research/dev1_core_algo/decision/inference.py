"""Q4/01 weighted robust nonlinear inference (SciPy least_squares), nested-effect guards and
multi-signal OOD detection.  Pure fixed-evidence; diagnosis depends only on the evidence dict."""
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist, f as f_dist

from paired import physics as PH

HYP_NAMES = ('const_nom', 'const_sensor', 'linear_nom', 'linear_sensor',
             'robust_outlier', 'unmodeled_mu')
HYP_PRIORS = np.array([0.20, 0.16, 0.16, 0.14, 0.16, 0.18])
COMPAT_FLOOR = 0.05
COMPAT_REL = 0.08
K_MIN = 0.04
MU_MIN = 0.02
HUBER_K = 3.0
# OOD thresholds (pre-registered from dev; frozen before select)
OOD_CHI2_P = 1e-3
OOD_CURV_P = 0.01
OOD_CURV_AMP = 0.020
OOD_TREND_P = 0.02
OOD_TREND_AMP = 0.035


class EvidenceData:
    def __init__(self, evidence):
        prior = evidence.get('prior', {}) or {}
        self.mu_nom = float(prior.get('mu_nom', PH.MU_NOM))
        rs = float(prior.get('sigma_slide_m', 0.0) or 0.0)
        rc = float(prior.get('sigma_calib_m', 0.0) or 0.0)
        self.sig_s = rs if rs > 0 else 0.005
        self.sig_c_prior = rc if rc > 0 else 0.005
        sv, sy = [], []
        for r in evidence.get('slide', []) or []:
            try:
                v, y = float(r['speed']), float(r['value'])
            except Exception:
                continue
            if math.isfinite(v) and math.isfinite(y) and v > 0:
                sv.append(v); sy.append(y)
        self.sv = np.array(sv, dtype=float)
        self.sy = np.array(sy, dtype=float)
        # calibration dedupe by (origin_id, position): same-origin copies add no precision
        groups = {}
        for r in evidence.get('calibration', []) or []:
            try:
                pos = float(r['position']); val = float(r['value'])
            except Exception:
                continue
            if not (math.isfinite(pos) and math.isfinite(val)):
                continue
            oid = str(r.get('origin_id', 'calib_main'))
            sig = r.get('sigma')
            try:
                sig = float(sig) if sig is not None else self.sig_c_prior
            except Exception:
                sig = self.sig_c_prior
            if not math.isfinite(sig) or sig <= 0:
                sig = self.sig_c_prior
            key = (oid, round(pos, 6))
            groups.setdefault(key, []).append((val, sig, pos, oid))
        cpos, cval, csig, corigin = [], [], [], []
        for key, vals in groups.items():
            # exact/near-identical duplicates from the same origin must not change the input
            uniq = {}
            for x in vals:
                uniq.setdefault(round(x[0], 9), x)
            uv = list(uniq.values())
            val = float(np.mean([x[0] for x in uv]))
            sig = float(np.mean([x[1] for x in uv]))
            cpos.append(vals[0][2]); cval.append(val); csig.append(sig); corigin.append(vals[0][3])
        self.cpos = np.array(cpos, dtype=float)
        self.cval = np.array(cval, dtype=float)
        self.csig = np.array(csig, dtype=float)
        self.corigin = corigin
        self.n_obs = len(self.sv) + len(self.cpos)

    def residuals(self, model, theta):
        """Standardized residual vector [slide..., calib...]."""
        if model == 'const_nom':
            x = PH.d_const(self.sv, self.mu_nom)
            ps = PH.camera(x, 1.0, 0.0, 0.0)
            pc = PH.camera(self.cpos, 1.0, 0.0, 0.0)
        elif model == 'const_sensor':
            s, b = theta
            x = PH.d_const(self.sv, self.mu_nom)
            ps = PH.camera(x, s, b, 0.0)
            pc = PH.camera(self.cpos, s, b, 0.0)
        elif model == 'linear_nom':
            k = theta[0]
            x = PH.d_linear(self.sv, k, self.mu_nom)
            ps = PH.camera(x, 1.0, 0.0, 0.0)
            pc = PH.camera(self.cpos, 1.0, 0.0, 0.0)
        elif model in ('linear_sensor', 'robust_outlier'):
            k, s, b = theta
            x = PH.d_linear(self.sv, k, self.mu_nom)
            ps = PH.camera(x, s, b, 0.0)
            pc = PH.camera(self.cpos, s, b, 0.0)
        elif model == 'unmodeled_mu':
            mu, s, b = theta
            x = PH.d_const(self.sv, mu)
            ps = PH.camera(x, s, b, 0.0)
            pc = PH.camera(self.cpos, s, b, 0.0)
        else:
            raise ValueError(model)
        rs = (self.sy - ps) / self.sig_s
        rc = (self.cval - pc) / np.maximum(self.csig, 1e-4)
        return np.concatenate([rs, rc])


def _huber_cost(z, k=HUBER_K):
    u = np.abs(z)
    return float(2.0 * np.sum(np.where(u <= k, 0.5 * u * u, k * u - 0.5 * k * k)))


def _fit_affine_weighted(xs, ys, ws):
    """Weighted affine sensor fit centered at L_CAM: y = L + s*(x-L) + b. Uses weights ws."""
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    ws = np.asarray(ws, dtype=float) if ws is not None else np.ones_like(xs)
    if len(xs) < 2 or float(np.ptp(xs)) < 1e-9:
        return 1.0, float(np.average(ys - xs, weights=ws)) if len(xs) else 0.0
    dx = xs - PH.L_CAM; dy = ys - PH.L_CAM
    xm = float(np.average(dx, weights=ws)); ym = float(np.average(dy, weights=ws))
    var = float(np.sum(ws * (dx - xm) ** 2))
    s = float(np.sum(ws * (dx - xm) * (dy - ym)) / var) if var > 1e-12 else 1.0
    s = float(np.clip(s, 0.5, 1.5))
    b = float(ym - s * xm)
    return s, b


def _init_sensor(data):
    xs = list(PH.d_const(data.sv, data.mu_nom)) + list(data.cpos)
    ys = list(data.sy) + list(data.cval)
    ws = [1.0 / data.sig_s ** 2] * len(data.sv) + [1.0 / max(s, 1e-4) ** 2 for s in data.csig]
    return _fit_affine_weighted(xs, ys, ws)


def _fit_model(data, model):
    if model == 'const_nom':
        z = data.residuals('const_nom', ())
        return {'model': model, 'theta': (), 'params_n': 0, 'z': z, 'success': True,
                'cov': None, 'n_outliers_removed': 0}
    s0, b0 = _init_sensor(data)
    if model == 'const_sensor':
        x0 = np.array([s0, b0]); lb = np.array([0.4, -0.4]); ub = np.array([1.6, 0.4])
        loss = 'linear'
    elif model == 'linear_nom':
        x0 = np.array([0.08]); lb = np.array([0.0]); ub = np.array([2.5])
        loss = 'linear'
    elif model == 'linear_sensor':
        x0 = np.array([0.08, s0, b0]); lb = np.array([0.0, 0.4, -0.4]); ub = np.array([2.5, 1.6, 0.4])
        loss = 'linear'
    elif model == 'robust_outlier':
        x0 = np.array([0.08, s0, b0]); lb = np.array([0.0, 0.4, -0.4]); ub = np.array([2.5, 1.6, 0.4])
        loss = 'cauchy'
    elif model == 'unmodeled_mu':
        x0 = np.array([data.mu_nom, s0, b0]); lb = np.array([0.15, 0.4, -0.4]); ub = np.array([0.45, 1.6, 0.4])
        loss = 'linear'
    else:
        raise ValueError(model)
    x0 = np.minimum(np.maximum(x0, lb + 1e-6), ub - 1e-6)
    fun = lambda th: data.residuals(model, th)
    try:
        res = least_squares(fun, x0, bounds=(lb, ub), loss=loss, f_scale=1.5,
                            max_nfev=40, xtol=1e-6, ftol=1e-6, gtol=1e-6)
        th = res.x; z = res.fun; cov = None
        n_removed = 0
        mask = np.ones(len(z), dtype=bool)
        if model == 'robust_outlier':
            # studentized residual trim: remove up to 2 isolated outliers beyond 3.5 sigma
            absz = np.abs(z)
            order = np.argsort(-absz)
            for idx in order[:2]:
                if absz[idx] > 3.5:
                    mask[idx] = False
                    n_removed += 1
            if n_removed:
                res2 = least_squares(lambda t: fun(t)[mask], th, bounds=(lb, ub), loss='linear',
                                     max_nfev=40, xtol=1e-6, ftol=1e-6)
                th = res2.x; z = fun(th); cov = _cov_from_jac(res2.jac, len(th))
        if cov is None:
            cov = _cov_from_jac(res.jac, len(th))
        return {'model': model, 'theta': th, 'params_n': len(th), 'z': z, 'success': bool(res.success),
                'cov': cov, 'n_outliers_removed': n_removed}
    except Exception:
        th = x0
        z = fun(th)
        return {'model': model, 'theta': th, 'params_n': len(x0), 'z': z, 'success': False,
                'cov': None, 'n_outliers_removed': 0}


def _cov_from_jac(jac, p):
    if jac is None or jac.size == 0:
        return None
    JtJ = jac.T @ jac
    dof = max(1, jac.shape[0] - p)
    try:
        cov = np.linalg.pinv(JtJ) * max(1.0, dof)  # scale per dof unit; conservative
    except Exception:
        return None
    return cov


def _params_dict(model, theta, mu_nom):
    if model == 'const_nom':
        return {'mu': mu_nom, 'k': 0.0, 's': 1.0, 'b': 0.0}
    if model == 'const_sensor':
        return {'mu': mu_nom, 'k': 0.0, 's': float(theta[0]), 'b': float(theta[1])}
    if model == 'linear_nom':
        return {'mu': mu_nom, 'k': float(theta[0]), 's': 1.0, 'b': 0.0}
    if model in ('linear_sensor', 'robust_outlier'):
        return {'mu': mu_nom, 'k': float(theta[0]), 's': float(theta[1]), 'b': float(theta[2])}
    if model == 'unmodeled_mu':
        return {'mu': float(theta[0]), 'k': 0.0, 's': float(theta[1]), 'b': float(theta[2])}
    raise ValueError(model)


def predict_distance_sigma(hyp, speed):
    """Latent stop distance x(speed) under hypothesis and Jacobian-propagated model sigma."""
    p = hyp
    v = float(speed)
    if p['name'] in ('const_nom', 'const_sensor'):
        x = float(PH.d_const(v, PH.MU_NOM))
    elif p['name'] in ('linear_nom', 'linear_sensor', 'robust_outlier'):
        x = float(PH.d_linear(v, p['k'], PH.MU_NOM))
    else:
        x = float(PH.d_const(v, p['mu']))
    # numeric gradient of x wrt theta components associated with stored covariance
    cov = p.get('cov')
    theta = p.get('theta', ())
    if cov is None or len(theta) == 0:
        return x, 0.0
    model = p['name']
    def x_of(th):
        if model == 'const_sensor':
            return float(PH.d_const(v, PH.MU_NOM))
        if model == 'linear_nom':
            return float(PH.d_linear(v, th[0], PH.MU_NOM))
        if model in ('linear_sensor', 'robust_outlier'):
            return float(PH.d_linear(v, th[0], PH.MU_NOM))
        if model == 'unmodeled_mu':
            return float(PH.d_const(v, th[0]))
        return x
    base = np.array(theta, dtype=float)
    grad = np.zeros(len(base))
    for i in range(len(base)):
        h = max(1e-6, 1e-4 * abs(base[i]) + 1e-6)
        tp = base.copy(); tm = base.copy()
        tp[i] += h; tm[i] -= h
        grad[i] = (x_of(tp) - x_of(tm)) / (2.0 * h)
    try:
        var = float(grad @ cov @ grad)
        var = max(0.0, var)
    except Exception:
        var = 0.0
    return x, math.sqrt(var)


def _calibration_curvature(data):
    if len(data.cpos) < 3 or len({round(p, 6) for p in data.cpos}) < 3:
        return 0.0, 1.0
    pos = data.cpos; val = data.cval; w = 1.0 / np.maximum(data.csig, 1e-4) ** 2
    dx = pos - PH.L_CAM
    # affine weighted
    X1 = np.vstack([np.ones_like(dx), dx]).T
    W = np.diag(w)
    beta1 = np.linalg.lstsq(X1.T @ W @ X1, X1.T @ W @ val, rcond=None)[0]
    r1 = val - X1 @ beta1
    ssr1 = float(np.sum(w * r1 * r1))
    X2 = np.vstack([np.ones_like(dx), dx, dx * dx]).T
    beta2 = np.linalg.lstsq(X2.T @ W @ X2, X2.T @ W @ val, rcond=None)[0]
    r2 = val - X2 @ beta2
    ssr2 = float(np.sum(w * r2 * r2))
    delta = max(0.0, ssr1 - ssr2)
    p = float(chi2_dist.sf(delta, 1))
    c_hat = float(beta2[2])
    amp = abs(c_hat) * float(np.max(dx * dx))
    return amp, p


def _slide_trend(data, best_resid_slide):
    """Weighted quadratic trend test on slide residuals sorted by speed."""
    if len(data.sv) < 5 or len({round(v, 6) for v in data.sv}) < 3:
        return 0.0, 1.0
    order = np.argsort(data.sv, kind='stable')
    v = data.sv[order]; e = np.asarray(best_resid_slide)[order]
    # standardized residual e already in sigma units; weighted regression with w=1
    vs = (v - v.mean()) / max(1e-9, (v.std() or 1.0))
    X1 = np.ones((len(v), 1))
    X2 = np.vstack([np.ones(len(v)), vs, vs * vs]).T
    b1 = np.linalg.lstsq(X1, e, rcond=None)[0]
    r1 = e - X1 @ b1
    b2 = np.linalg.lstsq(X2, e, rcond=None)[0]
    r2 = e - X2 @ b2
    ssr1 = float(np.sum(r1 * r1)); ssr2 = float(np.sum(r2 * r2))
    dof2 = len(v) - 3
    if dof2 <= 0 or ssr2 <= 1e-12:
        return 0.0, 1.0
    F = max(0.0, ((ssr1 - ssr2) / 2.0) / (ssr2 / dof2))
    p = float(f_dist.sf(F, 2, dof2))
    trend = X2[:, 1:] @ b2[1:]
    amp = float(np.max(np.abs(trend))) * data.sig_s
    return amp, p


def fit_hypotheses(evidence):
    data = EvidenceData(evidence)
    if len(data.sv) < 2:
        return {'ok': False, 'reason': 'insufficient_slide_records', 'hypotheses': [],
                'weights': [], 'compatible': [], 'missing_calibration': len(data.cpos) == 0,
                'out_of_model': True, 'labels': {'out_of_model': True}}
    fits = {}
    for model in HYP_NAMES:
        fits[model] = _fit_model(data, model)
    n_eff = max(1, data.n_obs)
    hyps = []
    for model in HYP_NAMES:
        f = fits[model]
        p = _params_dict(model, f['theta'], data.mu_nom)
        z = f['z']
        # robust/inlier mask for robust_outlier: recompute z from theta already includes all
        huber = _huber_cost(z, HUBER_K)
        bic = huber + f['params_n'] * math.log(n_eff)
        rmse = float(np.median(np.abs(z))) / 0.6745 * data.sig_s
        rmse = max(0.002, rmse)
        cov = f['cov']
        max_se = 0.0
        if cov is not None:
            try:
                max_se = float(np.sqrt(np.max(np.diag(cov))))
            except Exception:
                max_se = 0.0
        thesis = {
            'name': model, 'mu': p['mu'], 'k': p['k'], 's': p['s'], 'b': p['b'],
            'params_n': f['params_n'], 'theta': tuple(float(x) for x in f['theta']),
            'cov': (cov.tolist() if cov is not None else None),
            'huber_cost': float(huber), 'bic': float(bic), 'chi2': float(huber),
            'rmse_fit': float(rmse), 'max_param_se': max_se,
            'sigma_pred': float(max(0.020, 1.15 * rmse)),
            'n_outliers_removed': f.get('n_outliers_removed', 0),
            'weight': 0.0, 'compatible': False, 'law_effect': False,
            'res_slide': ((data.sy - (data.sy - z[:len(data.sv)] * data.sig_s))).tolist(),
            'z_slide': z[:len(data.sv)].tolist(), 'z_calib': z[len(data.sv):].tolist(),
        }
        # residual slide actual: y - pred = - z_sig? residual defined y-pred, so pred=y - z*sig
        thesis['res_slide'] = (data.sy - (data.sy - z[:len(data.sv)] * data.sig_s)).tolist()
        hyps.append(thesis)
    by = {h['name']: h for h in hyps}
    # ---- nested effect guards (GLRT + BIC improvement + effect size)
    delta_k = max(0.0, by['const_sensor']['huber_cost'] - by['linear_sensor']['huber_cost'])
    p_k = float(chi2_dist.sf(delta_k, 1)) if delta_k > 0 else 1.0
    k_hat = float(by['linear_sensor']['k'])
    linear_significant = bool(abs(k_hat) >= K_MIN and delta_k > math.log(n_eff) and p_k < 0.01)
    delta_mu = max(0.0, by['const_sensor']['huber_cost'] - by['unmodeled_mu']['huber_cost'])
    p_mu = float(chi2_dist.sf(delta_mu, 1)) if delta_mu > 0 else 1.0
    mu_hat = float(by['unmodeled_mu']['mu'])
    mu_significant = bool(abs(mu_hat - data.mu_nom) >= MU_MIN and delta_mu > math.log(n_eff) and p_mu < 0.01)
    for h in hyps:
        if h['name'] in ('linear_nom', 'linear_sensor', 'robust_outlier'):
            h['law_effect'] = bool(linear_significant and abs(h['k']) >= K_MIN)
        elif h['name'] == 'unmodeled_mu':
            h['law_effect'] = bool(mu_significant and abs(h['mu'] - data.mu_nom) >= MU_MIN)
        else:
            h['law_effect'] = False
    bics = np.array([h['bic'] for h in hyps], dtype=float)
    bics = np.where(np.isfinite(bics), bics, 1e12)
    zz = -0.5 * (bics - np.min(bics))
    like = HYP_PRIORS * np.exp(np.clip(zz, -700, 0))
    if float(like.sum()) <= 0 or not math.isfinite(float(like.sum())):
        w = np.ones_like(bics) / len(bics)
    else:
        w = like / float(like.sum())
    wmax = float(max(w))
    for h, wi in zip(hyps, w):
        h['weight'] = float(wi)
        h['compatible'] = bool(wi >= max(COMPAT_FLOOR, COMPAT_REL * wmax))
    # ---- multi-signal OOD detection using best in-model fit (lowest BIC)
    best = hyps[int(np.argmin(bics))]
    z_slide = np.array(best['z_slide']); z_calib = np.array(best['z_calib'])
    z_all = np.concatenate([z_slide, z_calib])
    n_rm = 0
    z_trim = z_all.copy()
    if len(z_trim) >= 5:
        order = np.argsort(-np.abs(z_trim))
        keep = np.ones(len(z_trim), dtype=bool)
        for idx in order[:2]:
            if abs(z_trim[idx]) > 3.5:
                keep[idx] = False; n_rm += 1
        z_trim = z_trim[keep]
    dof = max(1, len(z_trim) - best['params_n'])
    chi2_val = float(np.sum(z_trim ** 2))
    p_joint = float(chi2_dist.sf(chi2_val, dof))
    misfit_chi2 = bool(p_joint < OOD_CHI2_P and chi2_val / dof > 2.0)
    curv_amp, curv_p = _calibration_curvature(data)
    curv_ood = bool(curv_p < OOD_CURV_P and curv_amp > OOD_CURV_AMP)
    trend_amp, trend_p = _slide_trend(data, z_slide)
    trend_ood = bool(trend_p < OOD_TREND_P and trend_amp > OOD_TREND_AMP)
    out_of_model = bool(misfit_chi2 or curv_ood or trend_ood)
    missing_calib = len(data.cpos) == 0
    w_law = float(sum(h['weight'] for h in hyps if h['law_effect']))
    suspect_law = bool(w_law >= 0.50)
    max_abs_z = float(np.max(np.abs(z_slide))) if len(z_slide) else 0.0
    suspect_obs = bool(out_of_model or max_abs_z > 4.5)
    if out_of_model:
        # forbid single high-confidence explanation and clear compatible set
        w = np.ones(len(hyps)) / len(hyps)
        for h, wi in zip(hyps, w):
            h['weight'] = float(wi)
            h['compatible'] = False
        compatible = []
    else:
        compatible = [h['name'] for h in hyps if h['compatible']]
    labels = {
        'suspect_observation': suspect_obs, 'suspect_law': suspect_law,
        'unresolved': bool(len(compatible) > 1),
        'lock_alarm': False, 'missing_key_evidence': bool(missing_calib),
        'out_of_model': out_of_model,
        'best_hypothesis': 'out_of_model' if out_of_model else best['name'],
        'compatible': compatible,
        'w_law': w_law, 'w_drag': float(by['linear_nom']['weight'] + by['linear_sensor']['weight']),
        'w_sensor': float(by['const_sensor']['weight'] + by['linear_sensor']['weight']),
        'w_unmodeled': float(by['unmodeled_mu']['weight'] + by['robust_outlier']['weight']),
        'w_const_nom': float(by['const_nom']['weight']),
        'linear_significant': linear_significant, 'mu_significant': mu_significant,
        'k_hat': k_hat, 'mu_hat': mu_hat,
        'ood_checks': {'p_joint': p_joint, 'chi2_joint': chi2_val, 'dof_joint': dof,
                       'misfit_chi2': misfit_chi2, 'curv_amp': curv_amp, 'curv_p': curv_p,
                       'curv_ood': curv_ood, 'trend_amp': trend_amp, 'trend_p': trend_p,
                       'trend_ood': trend_ood, 'n_trimmed': n_rm},
        'labels_extra': {'n_distinct_slide_speeds': int(len(set(data.sv.tolist()))),
                         'calibration_origins': list(dict.fromkeys(data.corigin)),
                         'n_obs': data.n_obs},
    }
    return {'ok': True, 'hypotheses': hyps, 'weights': [h['weight'] for h in hyps],
            'compatible': compatible, 'missing_calibration': bool(missing_calib),
            'out_of_model': out_of_model, 'labels': labels,
            'evidence_sha256': evidence.get('evidence_sha256'),
            'data': {'sv': data.sv.tolist(), 'sy': data.sy.tolist(), 'sig_s': data.sig_s,
                     'cpos': data.cpos.tolist(), 'cval': data.cval.tolist(),
                     'csig': data.csig.tolist(), 'mu_nom': data.mu_nom}}
