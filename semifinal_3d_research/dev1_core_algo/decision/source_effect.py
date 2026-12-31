"""Q4/02 source-effect decision layer (fixed evidence only; no adaptive probing).

Fixes vs Q3: mean-standard-error calibration perturbation, leave-one-speed jackknife,
weighted/OOD-aware inference, deterministic tie-break using mean-hit score and distance to a0,
decide() implements keep a0 / switch / pause (experiment never re-implements argmin)."""
import math
import numpy as np

from common_r import canonical_json, sha256_text
from paired import physics as PH
from decision import inference as INF

COMPAT_FLOOR = INF.COMPAT_FLOOR
COMPAT_REL = INF.COMPAT_REL


def _phi(z):
    z = np.asarray(z, dtype=float)
    vec = np.vectorize(math.erf)
    return 0.5 * (1.0 + vec(z / math.sqrt(2.0)))


def predict_matrix(diag, task):
    hyps = diag.get('hypotheses', [])
    goal = float(task['goal_m']); tol = float(task['tol_m'])
    mass = float(task['mass_kg']); t = float(task['deadline_s'])
    impulses = PH.ACTION_IMPULSES
    v0 = impulses / mass
    P = np.empty((len(hyps), len(impulses)), dtype=float)
    for i, h in enumerate(hyps):
        x = PH.x_nowall_linear(v0, h['mu'], h['k'], t)
        sig = max(0.02, float(h.get('sigma_pred', 0.03)))
        zi = (goal + tol - x) / sig
        zl = (goal - tol - x) / sig
        P[i] = np.clip(_phi(zi) - _phi(zl), 0.0, 1.0)
    return {'P': P, 'impulses': impulses, 'hyp_names': [h['name'] for h in hyps]}


def _compat_idx(diag):
    if diag.get('out_of_model'):
        return []
    idx = [i for i, h in enumerate(diag.get('hypotheses', [])) if h.get('compatible')]
    if idx:
        return idx
    w = diag.get('weights', [])
    if w and max(w) >= COMPAT_FLOOR:
        return [int(np.argmax(w))]
    return []


def _weighted_mean_scores(diag, P):
    w = np.asarray(diag.get('weights', []), dtype=float)
    if len(w) != P.shape[0] or w.sum() <= 0:
        return P.mean(axis=0) if P.size else np.zeros(P.shape[1])
    return (w[:, None] * P).sum(axis=0)


def _source_variants(evidence):
    """Pre-given evidence variants only. Returns list of (name, group, evidence)."""
    variants = [('full', 'full', evidence)]
    slide = evidence.get('slide', []) or []
    calib = evidence.get('calibration', []) or []
    # leave-one-speed-block jackknife (remove each distinct speed, keep >=2 speed blocks)
    speeds = sorted({round(float(r['speed']), 6) for r in slide})
    if len(speeds) >= 3:
        for sp in speeds:
            kept = [r for r in slide if abs(float(r['speed']) - sp) > 1e-9]
            if len({round(float(r['speed']), 6) for r in kept}) >= 2 and len(kept) >= 3:
                ev = dict(evidence); ev['slide'] = kept
                ev['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev.items()
                                                                     if k != 'evidence_sha256'}))
                variants.append((f'jackknife_speed_{sp:g}', 'slide', ev))
    # drop independent archive origins (origin_id != calib_main)
    arch = [r for r in calib if str(r.get('origin_id', 'calib_main')) != 'calib_main']
    if arch:
        ev = dict(evidence)
        ev['calibration'] = [r for r in calib if str(r.get('origin_id', 'calib_main')) == 'calib_main']
        ev['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev.items()
                                                             if k != 'evidence_sha256'}))
        variants.append(('drop_archive', 'archive', ev))
    # calibration block mean standard error perturbation (+/- 1.96 * sigma / sqrt(n_unique))
    sig_c_decl = float(evidence.get('prior', {}).get('sigma_calib_m', 0.0) or 0.0)
    main_cal = [r for r in calib if str(r.get('origin_id', 'calib_main')) == 'calib_main']
    n_unique = len({round(float(r['position']), 6) for r in main_cal})
    if main_cal and n_unique > 0 and sig_c_decl > 1e-6:
        sig_c = sig_c_decl
        se_block = sig_c / math.sqrt(n_unique)
        for sign, tag in ((1.0, 'calib_plus_se'), (-1.0, 'calib_minus_se')):
            ev = dict(evidence)
            ev['calibration'] = [
                dict(r, value=float(r['value']) + sign * 1.96 * se_block)
                if str(r.get('origin_id', 'calib_main')) == 'calib_main' else dict(r)
                for r in calib]
            ev['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev.items()
                                                                 if k != 'evidence_sha256'}))
            variants.append((tag, 'calibration', ev))
    # missing calibration block -> inapplicable variant
    if calib:
        ev = dict(evidence); ev['calibration'] = []
        ev['evidence_sha256'] = sha256_text(canonical_json({k: v for k, v in ev.items()
                                                             if k != 'evidence_sha256'}))
        variants.append(('no_calibration', 'calibration', ev))
    return variants


def diagnose_variants(evidence):
    full = INF.fit_hypotheses(evidence)
    out = []
    for name, grp, ev in _source_variants(evidence):
        diag = full if name == 'full' else INF.fit_hypotheses(ev)
        applicable = bool(diag.get('ok') and not diag.get('missing_calibration')
                          and not diag.get('out_of_model') and diag.get('compatible'))
        out.append({'name': name, 'group': grp, 'evidence': ev, 'diag': diag,
                    'applicable': applicable})
    return full, out


def prepare(diag, task, variants):
    """Cache all action probability/risk matrices needed by decide()."""
    prep = {'diag': diag, 'task': task, 'variants': variants}
    if not diag.get('ok'):
        return prep
    pm = predict_matrix(diag, task)
    P = pm['P']; impulses = pm['impulses']; prep.update(pm)
    mean_s = _weighted_mean_scores(diag, P)
    cidx = _compat_idx(diag)
    if diag.get('out_of_model'):
        worst_s = np.zeros(P.shape[1]); q_max = 0.0
    elif cidx:
        worst_s = P[cidx].min(axis=0)
    else:
        worst_s = np.zeros(P.shape[1])
    prep['mean_s'] = mean_s
    prep['worst_s'] = worst_s
    prep['a_mean'] = int(np.argmax(mean_s)) if len(mean_s) else 0
    prep['a_worst'] = int(np.argmax(worst_s)) if len(worst_s) else 0
    prep['full_risk'] = (1.0 - worst_s) if cidx else np.ones(len(impulses))
    prep['mean_at_a_mean'] = float(mean_s[prep['a_mean']])
    prep['worst_at_a_worst'] = float(worst_s[prep['a_worst']])
    prep['worst_at_a_mean'] = float(worst_s[prep['a_mean']])
    prep['mean_at_a_worst'] = float(mean_s[prep['a_worst']])
    # variant risks
    per_variant = {}
    wrisk = None
    for v in variants or []:
        if v['name'] == 'full':
            per_variant['full'] = {'applicable': True, 'group': 'full',
                                   'risk': prep['full_risk'].copy()}
            continue
        if not v['applicable']:
            reason = ('out_of_model' if v['diag'].get('out_of_model') else
                      'missing_calibration' if v['diag'].get('missing_calibration') else
                      v['diag'].get('reason', 'not_applicable'))
            per_variant[v['name']] = {'applicable': False, 'group': v['group'], 'reason': reason}
            continue
        pmv = predict_matrix(v['diag'], task)
        cidxv = _compat_idx(v['diag'])
        if not cidxv:
            per_variant[v['name']] = {'applicable': False, 'group': v['group'], 'reason': 'no_compatible'}
            continue
        rv = 1.0 - pmv['P'][cidxv].min(axis=0)
        per_variant[v['name']] = {'applicable': True, 'group': v['group'], 'risk': rv}
        wrisk = rv.copy() if wrisk is None else np.maximum(wrisk, rv)
    if wrisk is None:
        wrisk = prep['full_risk']
    prep['variant_risk'] = wrisk
    prep['per_variant'] = per_variant
    # source effects on a0 per group (max applicable difference from full risk), plus inapplicable flags
    src_eff = {}
    for vn, vd in per_variant.items():
        if vn == 'full':
            continue
        if vd.get('applicable'):
            src_eff[vn] = float(abs(vd['risk'][prep['a_mean']] - prep['full_risk'][prep['a_mean']]))
        else:
            src_eff[vn] = None
    prep['source_effects'] = src_eff
    # best action with deterministic tie-break: min worst variant risk; ties -> mean hit; then closeness to a0
    prep['a_best'] = decide_best_action(prep, wrisk, prep['a_mean'])
    prep['risk_best'] = float(wrisk[prep['a_best']])
    prep['risk_a0'] = float(wrisk[prep['a_mean']])
    prep['key_risk_source'] = key_risk_source(prep)
    prep['missing_hint'] = missing_hint(prep)
    return prep


def decide_best_action(prep, risk, a0):
    if risk is None or len(risk) == 0:
        return a0
    rmin = float(np.min(risk))
    if not math.isfinite(rmin):
        return a0
    tol = 1e-12
    ties = [int(i) for i in range(len(risk)) if risk[i] <= rmin + tol]
    mean_s = prep['mean_s']
    # max mean hit score among tied actions, then closest action index to a0
    ties.sort(key=lambda i: (-float(mean_s[i]), abs(i - a0), i))
    return int(ties[0])


def key_risk_source(prep):
    best = None; best_d = -1.0
    for vn, d in prep.get('source_effects', {}).items():
        if d is None:
            continue
        if d > best_d:
            best_d = d; best = vn
    if best is None:
        for vn, vd in prep.get('per_variant', {}).items():
            if vn != 'full' and not vd.get('applicable'):
                return f"{vn}({vd.get('reason')})"
    return best


def missing_hint(prep):
    hints = []
    for vn, vd in prep.get('per_variant', {}).items():
        if not vd.get('applicable') and vn == 'no_calibration':
            hints.append('independent calibration at multiple positions')
    if prep['diag'].get('labels', {}).get('unresolved'):
        hints.append('additional speed observations to separate drag from sensor')
    if prep['diag'].get('out_of_model'):
        hints.append('out-of-model: evidence outside hypothesis family')
    return hints


def apply_candidate_rule(prep, tau, risk_override=None, action_for_risk=None):
    """Shared candidate rule: keep a0 if reliable, else switch to a best reliable action, else pause."""
    diag = prep['diag']
    if not diag.get('ok'):
        return {'action': 'pause', 'impulse': None, 'why': 'insufficient_evidence', 'score': 0.0}
    if diag.get('out_of_model'):
        return {'action': 'pause', 'impulse': None, 'why': 'out_of_model_refuse', 'score': 0.0}
    if diag.get('missing_calibration'):
        return {'action': 'pause', 'impulse': None, 'why': 'missing_calibration', 'score': 0.0}
    impulses = prep['impulses']
    a0 = prep['a_mean']
    risk = prep['variant_risk'] if risk_override is None else risk_override
    r0 = float(risk[a0])
    a_best = decide_best_action(prep, risk, a0)
    r_best = float(risk[a_best])
    score = 1.0 - r_best
    base = {'score': float(score), 'proposed_impulse': float(impulses[a0]),
            'key_risk_source': prep.get('key_risk_source'),
            'missing_evidence': prep.get('missing_hint'),
            'risk_a0': r0, 'risk_best': r_best,
            'source_effects': prep.get('source_effects'),
            'variant_risk_a0': {k: (round(float(v['risk'][a0]), 6) if v.get('applicable') else
                                    f"inapplicable:{v.get('reason')}")
                                for k, v in prep.get('per_variant', {}).items()}}
    if score < tau:
        return dict(base, action='pause', impulse=None, why='no_source_stable_action', switched_action=False)
    if (1.0 - r0) >= tau:
        return dict(base, action='execute', impulse=float(impulses[a0]), why='source_stable_execute',
                    switched_action=False)
    if a_best != a0 and (1.0 - r_best) >= tau:
        return dict(base, action='execute', impulse=float(impulses[a_best]), why='source_switched_execute',
                    switched_action=True)
    return dict(base, action='pause', impulse=None, why='no_source_stable_action', switched_action=False)


def decide(method, diag_or_prep, task=None, evidence=None, params=None, variants=None, prep=None, risk_override=None):
    """Decision entry for all Q4 methods.  If prep is absent it is built from diag/evidence."""
    params = params or {}
    tau = float(params.get('tau', 0.5))
    if prep is None:
        if diag_or_prep is not None and 'hypotheses' in diag_or_prep:
            diag = diag_or_prep
        else:
            diag = INF.fit_hypotheses(evidence)
        if variants is None:
            full, variants = diagnose_variants(evidence)
            diag = full
        prep = prepare(diag, task, variants)
    diag = prep['diag']
    if method == 'always_pause':
        return {'action': 'pause', 'impulse': None, 'why': 'always_pause', 'score': -1.0}
    if not diag.get('ok'):
        return {'action': 'pause', 'impulse': None, 'why': 'insufficient_evidence', 'score': 0.0}
    if diag.get('out_of_model'):
        if method == 'always_pause':
            return {'action': 'pause', 'impulse': None, 'why': 'always_pause', 'score': -1.0}
        return {'action': 'pause', 'impulse': None, 'why': 'out_of_model_refuse', 'score': 0.0}
    if diag.get('missing_calibration'):
        return {'action': 'pause', 'impulse': None, 'why': 'missing_calibration', 'score': 0.0}
    impulses = prep['impulses']
    if method == 'candidate_source':
        return apply_candidate_rule(prep, tau)
    if method == 'shuffled_source':
        return apply_candidate_rule(prep, tau, risk_override=risk_override)
    if method == 'candidate_no_switch':
        a0 = prep['a_mean']
        score = 1.0 - float(prep['risk_a0'])
        if score < tau:
            return {'action': 'pause', 'impulse': None, 'why': 'candidate_no_switch_pause', 'score': score,
                    'proposed_impulse': float(impulses[a0]), 'key_risk_source': prep.get('key_risk_source')}
        return {'action': 'execute', 'impulse': float(impulses[a0]), 'why': 'candidate_no_switch_ok',
                'score': score, 'proposed_impulse': float(impulses[a0])}
    if method == 'mean_hit':
        a = prep['a_mean']; s = float(prep['mean_at_a_mean'])
    elif method == 'worst_minimax':
        a = prep['a_worst']; s = float(prep['worst_at_a_worst'])
    elif method == 'mean_propose_worst_reject':
        a = prep['a_mean']; s = float(prep['worst_at_a_mean'])
    elif method == 'worst_propose_mean_reject':
        a = prep['a_worst']; s = float(prep['mean_at_a_worst'])
    elif method == 'confidence_reject':
        w = np.asarray(diag.get('weights', []), dtype=float)
        top = int(np.argmax(w)) if len(w) else 0
        a = int(np.argmax(prep['P'][top])) if prep['P'].size else 0
        s = float(prep['P'][top, a]) if prep['P'].size else 0.0
    elif method == 'device_linked':
        lab = diag.get('labels', {})
        any_sus = bool(lab.get('suspect_observation') or lab.get('suspect_law') or lab.get('out_of_model'))
        if task is not None and task.get('same_track_as_slide') and any_sus:
            return {'action': 'pause', 'impulse': None, 'why': 'device_linked_pause', 'score': 0.0}
        a = prep['a_mean']; s = float(prep['mean_at_a_mean'])
    else:
        raise ValueError(f'unknown method {method}')
    if s < tau:
        return {'action': 'pause', 'impulse': None, 'why': f'{method}_below_tau', 'score': float(s),
                'proposed_impulse': float(impulses[a])}
    return {'action': 'execute', 'impulse': float(impulses[a]), 'why': f'{method}_ok',
            'score': float(s), 'proposed_impulse': float(impulses[a])}
