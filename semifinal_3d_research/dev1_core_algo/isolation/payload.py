"""Q5 in-container prediction payload. Reads /app/in and /app/params ONLY; writes /out. No truth/generator."""
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/app/code')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paired import physics as PH
from decision import inference as INF
from decision import knowledge_rule as KR

APP = Path('/app')


def _phi(z):
    z = np.asarray(z, float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def predict_matrix(diag, task):
    hyps = diag.get('hypotheses', [])
    goal = float(task['goal_m']); tol = float(task['tol_m'])
    v0 = PH.ACTION_IMPULSES / float(task['mass_kg']); t = float(task['deadline_s'])
    P = np.empty((len(hyps), len(PH.ACTION_IMPULSES)), float)
    for i, h in enumerate(hyps):
        x = PH.x_nowall_linear(v0, h['mu'], h['k'], t)
        sig = max(0.02, float(h.get('sigma_pred', 0.03)))
        P[i] = np.clip(_phi((goal + tol - x) / sig) - _phi((goal - tol - x) / sig), 0, 1)
    return P


PROTOCOL_TAU_KEYS = {'crc_alpha_0.05': 'tau_crc_alpha_0.05',
                     'cov_0.50': 'tau_cov_0.50',
                     'crc_alpha_0.02': 'tau_crc_alpha_0.02'}
METHODS_ALL = ('worst_minimax', 'mean_hit', 'mean_propose_worst_reject',
               'worst_propose_mean_reject', 'confidence_reject', 'mean_hit_no_ood_gate',
               'always_pause')


def _decide_for_taus(diag, task, taus):
    out = {}
    if not diag.get('ok') or not diag.get('hypotheses'):
        return {m: {'action': 'pause', 'impulse': None, 'score': 0.0} for m in
                ('worst_minimax', 'mean_hit', 'mean_propose_worst_reject', 'worst_propose_mean_reject',
                 'confidence_reject', 'mean_hit_no_ood_gate', 'always_pause')}
    P = predict_matrix(diag, task); impulses = PH.ACTION_IMPULSES
    w = np.asarray(diag.get('weights', []), float)
    if w.sum() <= 0 or len(w) != P.shape[0]: w = np.ones(P.shape[0]) / P.shape[0]
    mean_s = (w[:, None] * P).sum(0)
    cidx = [i for i, h in enumerate(diag['hypotheses']) if h.get('compatible')]
    ood = bool(diag.get('out_of_model'))
    if not cidx and not ood:
        cidx = [int(np.argmax(w))]
    worst_s = P[cidx].min(0) if cidx else P.min(0)
    a_m = int(np.argmax(mean_s)); a_w = int(np.argmax(worst_s))
    top = int(np.argmax(w)); a_top = int(np.argmax(P[top]))
    blocked = ood or bool(diag.get('missing_calibration'))
    def d(action, imp, score, why):
        return {'action': action, 'impulse': None if action != 'execute' else float(imp), 'score': float(score), 'why': why}
    def simple(m, a, s, tau):
        if blocked: return d('pause', None, 0.0, 'ood_or_missing_gate')
        if s < tau: return d('pause', None, s, 'below_tau')
        return d('execute', impulses[a], s, m)
    out['worst_minimax'] = simple('worst_minimax', a_w, float(worst_s[a_w]), float(taus.get('worst_minimax', 0.5)))
    out['mean_hit'] = simple('mean_hit', a_m, float(mean_s[a_m]), float(taus.get('mean_hit', 0.5)))
    out['mean_propose_worst_reject'] = simple('mean_propose_worst_reject', a_m, float(worst_s[a_m]), float(taus.get('mean_propose_worst_reject', 0.5)))
    out['worst_propose_mean_reject'] = simple('worst_propose_mean_reject', a_w, float(mean_s[a_w]), float(taus.get('worst_propose_mean_reject', 0.5)))
    out['confidence_reject'] = simple('confidence_reject', a_top, float(P[top, a_top]), float(taus.get('confidence_reject', 0.5)))
    # mean_hit_no_ood_gate intentionally ignores the OOD gate (uses its own protocol tau)
    tau_no = float(taus.get('mean_hit_no_ood_gate', taus.get('mean_hit', 0.5)))
    if float(mean_s[a_m]) < tau_no:
        out['mean_hit_no_ood_gate'] = d('pause', None, float(mean_s[a_m]), 'below_tau_no_gate')
    else:
        out['mean_hit_no_ood_gate'] = d('execute', impulses[a_m], float(mean_s[a_m]), 'no_ood_gate_execute')
    out['always_pause'] = d('pause', None, -1.0, 'always_pause')
    return out


def forecast(diag, ev, params):
    if not diag.get('ok'):
        return {'usable': False}
    w = np.asarray(diag.get('weights', []), float)
    if w.sum() <= 0: w = np.ones(len(w)) / len(w)
    q = float(params['params_protocols']['forecast_query_speed_mps'])
    xs = []; sigs = []
    for h in diag['hypotheses']:
        x, mse = INF.predict_distance_sigma(h, q)
        s = math.sqrt(max(0.02, h['sigma_pred']) ** 2 + float(mse) ** 2)
        xs.append(x); sigs.append(s)
    xs = np.array(xs); sigs = np.array(sigs)
    mean = float(np.sum(w * xs)); sm = math.sqrt(max(1e-8, float(np.sum(w * (sigs * sigs + (xs - mean) ** 2)))))
    cidx = [i for i, h in enumerate(diag['hypotheses']) if h.get('compatible')] or [int(np.argmax(w))]
    los = xs[cidx] - 1.96 * sigs[cidx]; his = xs[cidx] + 1.96 * sigs[cidx]
    ls = next((i for i, h in enumerate(diag['hypotheses']) if h['name'] == 'linear_sensor'), 0)
    speeds = [float(r['speed']) for r in ev.get('slide', [])] or [1.0]
    return {'usable': not bool(diag.get('out_of_model')), 'mean': mean, 'sigma_mix': sm,
            'env_lo': float(np.min(los)), 'env_hi': float(np.max(his)),
            'union_iv': [[float(xs[i] - 1.96 * sigs[i]), float(xs[i] + 1.96 * sigs[i])] for i in cidx],
            'x_ls': float(xs[ls]), 'sig_ls': float(sigs[ls]),
            'n_slide': len(ev.get('slide', [])), 'max_v': max(speeds),
            'extrap_ratio': q / max(max(speeds), 1e-6)}


def decision_record(rec, params):
    task = dict(rec['task']); ev = rec['evidence']; task['evidence'] = ev
    d = INF.fit_hypotheses(ev)
    lab = d.get('labels', {}) if d.get('ok') else {}
    oc = lab.get('ood_checks', {})
    zmax = 0.0
    if d.get('ok') and d.get('hypotheses'):
        best = min(d['hypotheses'], key=lambda h: h['bic'])
        zmax = max([abs(z) for z in best.get('z_slide', [])] or [0.0])
    pmin = min(float(oc.get('p_joint', 1.0)), float(oc.get('curv_p', 1.0)), float(oc.get('trend_p', 1.0)))
    score = max(float(lab.get('w_law', 0.0)) / 0.5, zmax / 4.5, -math.log10(max(pmin, 1e-12)) / 10.0)
    rec['protocols'] = method_decisions(d, task, params)
    rec['methods'] = rec['protocols'][PROTOCOL_PRIMARY]   # flat primary-protocol view
    return {'kind': 'decision', 'rec_id': rec['rec_id'], 'split': rec['split'],
            'ood': bool(d.get('out_of_model')), 'suspect_law': bool(lab.get('suspect_law')),
            'suspect_observation': bool(lab.get('suspect_observation')),
            'union_score': float(score), 'top_weight': float(max(d['weights'])) if d.get('weights') else 0.0,
            'methods': rec['methods'], 'protocols': rec['protocols'],
            'forecast': forecast(d, ev, params)}


def knowledge_record(rec, params):
    """Q6: same rule as s1/knowledge.py (decision.knowledge_rule.rule):
    per-origin estimates; cross-origin conflict (|ds| > conflict_tol) forces 'unresolved'
    (never blind revision) — required by the preregistered Q6-K-TWO-ORIGIN gate."""
    pp = params['params_protocols']
    zthr = float(pp.get('knowledge_z_threshold', 4.0))
    ctol = float(pp.get('knowledge_conflict_tol', 0.05))
    out = {}
    for view, arch in rec['archives'].items():
        o, z, reason = KR.rule(rec['obs_calibration'], arch, zthr=zthr, conflict_tol=ctol)
        out[view] = {'outcome': o, 'z': z, 'revised': o == 'revised', 'reason': reason}
    return {'kind': 'knowledge', 'rec_id': rec['rec_id'], 'views': out}


def _leading(d):
    if not d.get('ok'): return 'unresolved'
    wd = ws = 0.0
    for h in d['hypotheses']:
        w = float(h['weight']); n = h['name']
        if n in ('const_nom', 'linear_nom'): wd += w
        elif n == 'const_sensor': ws += w
        else:
            if abs(float(h.get('k', 0))) >= 0.04: wd += w
            elif abs(float(h.get('s', 1)) - 1) > 0.02 or abs(float(h.get('b', 0))) > 0.01: ws += w
            else: wd += w
    if ws >= 0.5 and ws > wd: return 'sensor'
    if wd >= 0.5 and wd >= ws: return 'drag'
    return 'unresolved'


def _sig(d):
    if not d.get('ok'): return ['not_ok']
    return [[h['name'], round(h['weight'], 9), round(h['s'], 6), round(h['k'], 6)] for h in d['hypotheses']]


def method_decisions(diag, task, params):
    """All three frozen protocols in ONE pass (Q6: single main phase consumes the
    formal inputs once). Returns {proto: {method: decision}}."""
    pp = params['params_protocols']
    out = {}
    for proto, tau_key in PROTOCOL_TAU_KEYS.items():
        taus = pp.get(tau_key) or {}
        out[proto] = _decide_for_taus(diag, task, taus)
    return out


PROTOCOL_PRIMARY = 'crc_alpha_0.05'


def _plans(d, goals, params):
    res = {}
    for gname, g in goals.items():
        task = {'goal_m': g, 'tol_m': 0.05, 'mass_kg': 1.0, 'deadline_s': 1.4, 'same_track_as_slide': True}
        md = method_decisions(d, task, params)[PROTOCOL_PRIMARY]
        res[gname] = {m: md[m] for m in ('worst_minimax', 'mean_hit')}
    return res


def withdrawal_p1(rec, params):
    ev0 = rec['s0_evidence']; ev1 = dict(ev0); ev1['calibration'] = list(ev0['calibration']) + list(rec['s1_extra'])
    d0 = INF.fit_hypotheses(ev0); d1 = INF.fit_hypotheses(ev1)
    hs = {h['name']: h for h in d0.get('hypotheses', [])}
    cs = hs.get('const_sensor', {'s': 1.0, 'b': 0.0})
    pos = [0.80, 1.20]
    y_drag = [float(PH.camera(p, 1.0, 0.0)) for p in pos]
    y_sens = [float(PH.camera(p, float(cs['s']), float(cs['b']))) for p in pos]
    return {'kind': 'withdrawal_p1', 'rec_id': rec['rec_id'], 's0_leading': _leading(d0),
            's1_leading': _leading(d1), 's1_equal': bool(_sig(d0) == _sig(d1)),
            'predicted_position_drag': y_drag, 'predicted_position_sensor': y_sens,
            'actions_s0': _plans(d0, rec['goals'], params)}


def withdrawal_p2(rec, params, p1_map):
    ev0 = rec['s0_evidence']; out = {'kind': 'withdrawal_p2', 'rec_id': rec['rec_id'], 'actions_s2': {}}
    for s2type in sorted(rec['s2_archive'].keys()):
        ev2 = dict(ev0); ev2['calibration'] = list(ev0['calibration']) + list(rec['s2_archive'][s2type])
        d2 = INF.fit_hypotheses(ev2)
        out['actions_s2'][s2type] = _plans(d2, rec['goals'], params)
    out['phase1_seal_sha'] = p1_map.get('seal_sha256')
    out['s0_leading'] = p1_map.get('by_id', {}).get(rec['rec_id'], {}).get('s0_leading')
    out['predicted_position_drag'] = p1_map.get('by_id', {}).get(rec['rec_id'], {}).get('predicted_position_drag')
    out['predicted_position_sensor'] = p1_map.get('by_id', {}).get(rec['rec_id'], {}).get('predicted_position_sensor')
    return out


def main(argv=None):
    phase = os.environ.get('Q5_PHASE', 'main')
    if len(sys.argv) > 1: phase = sys.argv[-1]
    params = json.loads((APP / 'params' / 'frozen_params.json').read_text(encoding='utf-8'))
    out_path = Path('/out/predictions.jsonl')
    rows = []
    def load(name):
        p = APP / 'in' / name
        return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()] if p.exists() else []
    if phase == 'main':
        for r in load('decision.jsonl'): rows.append(decision_record(r, params))
        for r in load('knowledge.jsonl'): rows.append(knowledge_record(r, params))
    elif phase == 'w1':
        for r in load('withdrawal_p1.jsonl'): rows.append(withdrawal_p1(r, params))
    elif phase == 'w2':
        p1 = json.loads((APP / 'params' / 'withdrawal_p1_sealed.json').read_text(encoding='utf-8'))
        for r in load('withdrawal_p2.jsonl'): rows.append(withdrawal_p2(r, params, p1))
    else:
        raise SystemExit('unknown phase ' + str(phase))
    out_path.write_text('\n'.join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + '\n', encoding='utf-8')
    import hashlib
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    (Path('/out') / 'pred_manifest.json').write_text(json.dumps({'phase': phase, 'n_rows': len(rows), 'predictions_sha256': h}, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({'phase': phase, 'n_rows': len(rows), 'sha256': h}), flush=True)
    import time
    time.sleep(300)  # keep container alive for docker cp from tmpfs /out


if __name__ == '__main__':
    main()
