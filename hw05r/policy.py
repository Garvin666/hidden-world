"""HW-05R / 03-04 policy layer: reversible long-term writes separated from temporary actions.

The policy sees only public parameters, the online filter posterior, the detector output
and at most one selected probe reading per step. The hidden world and the independent
scorer never enter a decision. Temporary actions may use the mixed posterior on a step
with a probe reading; long-term physics and camera updates pass separate gates that
compare the old and candidate models on the public development distribution over the next
four steps, subtract the harm of changing a component that did not change, take a
sensitivity lower bound over change rate, calibration error and noise scale, and require
the conservative net benefit to exceed a write cost. After a write, paired predictions of
the old and new models are sealed before each regular reading; accumulated squared-error
differences supporting the old model trigger a rollback to the previous version.
"""
import numpy as np

from hw05 import config as C
from hw05 import belief as B
from hw05 import repair as R
from hw05 import stream as S
from hw05 import evaluate as E
from hw05r import common as CM

CFG = C.CFG
STEPS = S.STEPS
WARMUP = S.WARMUP
L0 = float(C.L0)
J0 = float(C.J0)
SIG = float(C.SIGMA)
E0 = float(C.E0)
TABLES = R.ONLINE_TABLES
SPACE = R.ONLINE_SPACE
MARGIN = float(CFG['evaluate']['commit_margin'])

H_FUTURE = 4
SENS_HAZARD = (0.5, 1.0, 2.0)
SENS_TEMP = (0.75, 1.0, 1.25)
SENS_CAL_A = (-0.02, 0.0, 0.02)
SENS_CAL_S = (-0.03, 0.0, 0.03)
ROLLBACK_MIN_OBS = 3
ROLLBACK_WINDOW = 6
ROLLBACK_MARGIN_GRID = [0.001, 0.002, 0.004, 0.008]
WRITE_COST_GRID = [0.05, 0.2, 0.5, 1.0, 2.0]
FIXED_CONF_GRID = [0.6, 0.7, 0.8]
TWO_STEP_REQUIRED = 2
REFINE_TOL = {'pW': 0.1, 'eW': 0.03, 'a': 0.03, 's': 0.03}

DEFAULT_PARAMS = {
    'H': H_FUTURE,
    'write_cost': 0.5,
    'rollback_margin': 0.002,
    'rollback_min_obs': ROLLBACK_MIN_OBS,
    'rollback_window': ROLLBACK_WINDOW,
    'fixed_conf_threshold': 0.7,
    'fixed_conf_margin': MARGIN,
    'two_step_required': TWO_STEP_REQUIRED,
    'sens_hazard': list(SENS_HAZARD),
    'sens_temp': list(SENS_TEMP),
    'sens_cal_a': list(SENS_CAL_A),
    'sens_cal_s': list(SENS_CAL_S),
}

METHODS = ('gated', 'two_step', 'fixed_conf', 'no_conservative', 'no_rollback',
           'never_commit', 'targeted_rb', 'mix_rb', 'bma', 'true_goal')
CANDIDATE_FAMILY = ('gated', 'two_step', 'fixed_conf', 'no_conservative', 'no_rollback',
                    'never_commit')
PRIMARY_GROUPS = ('physics_recover', 'camera_recover')


def _copy_model(m):
    return {'pW': float(m['pW']), 'eW': float(m['eW']), 'a': float(m['a']),
            's': float(m['s']), 'rule': str(m.get('rule', 'keep')),
            'version': int(m.get('version', 0))}


def default_model():
    return R.default_model()


def model_equal(a, b, tol=0.01):
    return R.same_model(a, b, tol=tol)


def _params_tuple(m):
    return (float(m['pW']), float(m['eW']), float(m['a']), float(m['s']))


def _model_losses_single(model):
    lc, la, ls = TABLES.model_losses(np.array([model['pW']]), np.array([model['eW']]),
                                     np.array([model['a']]), np.array([model['s']]))
    return lc[0], la[0], ls[0]


def _model_losses_batch(pW, eW, a, s):
    return TABLES.model_losses(np.asarray(pW, float), np.asarray(eW, float),
                               np.asarray(a, float), np.asarray(s, float))


def temper_posterior(p, beta):
    if abs(beta - 1.0) < 1e-12:
        return np.asarray(p, dtype=float)
    q = np.power(np.maximum(np.asarray(p, dtype=float), 0.0), beta)
    s = q.sum()
    return q / s if s > 0 and np.isfinite(s) else np.asarray(p, dtype=float)


def propagate_posterior(p, hazard_mult=1.0, steps=H_FUTURE):
    """Propagate the (3,K) posterior under the public HMM transition for `steps` steps."""
    p = np.asarray(p, dtype=float)
    K = p.shape[1]
    v = np.concatenate([[p[2, 0]], p[0], p[1]])
    h = float(CFG['online']['hazard']) * float(hazard_mult)
    rev = float(CFG['online']['revert'])
    out = []
    for _ in range(steps):
        nv = np.zeros_like(v)
        changed = v[1:].sum()
        nv[0] = v[0] * (1.0 - h) + rev * changed
        nv[1:1 + K] = v[1:1 + K] * (1.0 - rev) + h / (2.0 * K) * v[0]
        nv[1 + K:] = v[1 + K:] * (1.0 - rev) + h / (2.0 * K) * v[0]
        v = nv
        q = np.zeros((3, K))
        q[0] = v[1:1 + K]
        q[1] = v[1 + K:]
        q[2, 0] = v[0]
        out.append(q)
    return out


def step_gate_context(p, params):
    """Precompute tempered/propagated posteriors for the sensitivity grid of one step."""
    ctx = []
    for beta in params['sens_temp']:
        pb = temper_posterior(p, float(beta))
        for hm in params['sens_hazard']:
            qs = propagate_posterior(pb, float(hm), int(params['H']))
            ctx.append((float(beta), float(hm), np.stack(qs)))
    return ctx


def candidate_models(p, old_model, version):
    p = np.asarray(p, dtype=float)
    models, ph = B.rule_models(p[None], TABLES.space)
    e_hat = float(np.clip(np.asarray(models['physics']['eW']).reshape(-1)[0], 0.40, 0.80))
    a_hat = float(np.asarray(models['camera']['a']).reshape(-1)[0])
    s_hat = float(np.asarray(models['camera']['s']).reshape(-1)[0])
    phys = R.model_for_mapping(p, TABLES, 'physics', old_model, version)
    cam = R.model_for_mapping(p, TABLES, 'camera', old_model, version)
    joint = {'pW': 1.0, 'eW': e_hat, 'a': a_hat, 's': s_hat, 'rule': 'joint',
             'version': int(version)}
    return {'physics': phys, 'camera': cam, 'joint': joint}, {
        'e_hat': e_hat, 'a_hat': a_hat, 's_hat': s_hat,
        'ph': [float(v) for v in ph[0]]}


def _cal_variants(cand_model, params):
    base = _params_tuple(cand_model)
    out = []
    for da in params['sens_cal_a']:
        for ds in params['sens_cal_s']:
            out.append((base[0], base[1], base[2] + float(da), base[3] + float(ds),
                        abs(float(da)) < 1e-12 and abs(float(ds)) < 1e-12))
    pW = np.array([v[0] for v in out])
    eW = np.array([v[1] for v in out])
    a = np.array([v[2] for v in out])
    s = np.array([v[3] for v in out])
    center = [i for i, v in enumerate(out) if v[4]]
    return pW, eW, a, s, (center[0] if center else 0)


def candidate_gate(p, old_model, cand_model, cand_type, old_losses, ctx, params):
    """Expected future benefit, conservative sensitivity bound and unchanged-component harm."""
    lc_old, la_old, ls_old = old_losses
    l_old_tot = lc_old + la_old + ls_old
    pW, eW, a, s, z_center = _cal_variants(cand_model, params)
    lc_b, la_b, ls_b = _model_losses_batch(pW, eW, a, s)
    l_tot = lc_b + la_b + ls_b
    # point estimate (unperturbed posterior propagation, unperturbed calibration)
    base_benefit = None
    conservative = None
    best_combo = None
    sens_rows = []
    for beta, hm, q in ctx:
        e_old = np.einsum('shk,hk->s', q, l_old_tot)
        e_cand = np.einsum('shk,zhk->sz', q, l_tot)
        benefit_sz = e_old[:, None] - e_cand          # (H, Z)
        per_z = benefit_sz.sum(axis=0)
        combo_min = float(per_z.min())
        sens_rows.append({'beta': beta, 'hazard_mult': hm,
                          'benefit_center': float(per_z[z_center]),
                          'benefit_worst_cal': combo_min})
        if abs(beta - 1.0) < 1e-12 and abs(hm - 1.0) < 1e-12:
            base_benefit = float(per_z[z_center])
        if conservative is None or combo_min < conservative:
            conservative = combo_min
            best_combo = (beta, hm)
    if base_benefit is None:
        q = np.stack(propagate_posterior(p, 1.0, int(params['H'])))
        e_old = np.einsum('shk,hk->s', q, l_old_tot)
        e_cand = np.einsum('shk,zhk->sz', q, l_tot)
        base_benefit = float((e_old[:, None] - e_cand).sum(axis=0)[z_center])
    lc_c0, la_c0, ls_c0 = lc_b[z_center], la_b[z_center], ls_b[z_center]
    if cand_type == 'physics':
        harm = float(np.sum(p[1:] * (la_c0 - la_old)[1:]))
        harm_desc = 'camera_component_under_S_O'
    elif cand_type == 'camera':
        harm = float(np.sum(p[0] * (lc_c0 - lc_old)[0]) +
                     np.sum(p[2] * (lc_c0 - lc_old)[2]))
        harm_desc = 'physics_component_under_W_O'
    else:
        harm = float(np.sum(p * (l_tot[z_center] - l_old_tot)))
        harm_desc = 'joint_full'
    harm_pos = max(0.0, harm)
    net_conservative = float(conservative - harm_pos)
    net_point = float(base_benefit - harm_pos)
    return {
        'type': cand_type, 'model': _copy_model(cand_model),
        'base_benefit': float(base_benefit),
        'conservative_benefit': float(conservative),
        'harm_unchanged': float(harm),
        'harm_positive': float(harm_pos),
        'harm_desc': harm_desc,
        'net_conservative': net_conservative,
        'net_point': net_point,
        'worst_combo': [float(best_combo[0]), float(best_combo[1])] if best_combo else None,
        'sensitivity': sens_rows,
        'commit_conservative': bool(net_conservative > float(params['write_cost'])),
        'commit_point': bool(net_point > float(params['write_cost'])),
    }


def _candidate_close(a, b, tol=0.03):
    return (a.get('type') == b.get('type') and
            abs(a['model']['pW'] - b['model']['pW']) <= tol and
            abs(a['model']['eW'] - b['model']['eW']) <= tol and
            abs(a['model']['a'] - b['model']['a']) <= tol and
            abs(a['model']['s'] - b['model']['s']) <= tol)


def _gate_summary(g):
    if g is None:
        return None
    return {k: g[k] for k in ('type', 'base_benefit', 'conservative_benefit',
                              'harm_unchanged', 'net_conservative', 'net_point',
                              'commit_conservative', 'commit_point', 'worst_combo')}


def _plan_for(model, seq, t, goal_mode):
    if goal_mode == 'true':
        goal_hat = float(seq['goals'][t])
    else:
        goal_cam = float(seq['goal_cam'][t])
        s_act = float(model['s'])
        goal_hat = (goal_cam - float(model['a'])) / max(s_act, 1e-6)
    j, score = R.plan_action(model, goal_hat, float(seq['task_m'][t]),
                             float(seq['task_mu'][t]))
    return int(j), float(goal_hat), float(score)


def _is_refinement(old, new):
    if old.get('rule') != new.get('rule'):
        return False
    if old.get('rule') not in ('physics', 'camera', 'joint', 'mix'):
        return False
    return all(abs(float(old[k]) - float(new[k])) <= tol for k, tol in REFINE_TOL.items())


def apply_policy(seq, trace, method, params=None, goal_mode=None, collect_cf=False):
    """Run one policy method on a precomputed causal observation trace."""
    params = dict(DEFAULT_PARAMS, **(params or {}))
    base_method = 'gated' if method == 'true_goal' else method
    if goal_mode is None:
        goal_mode = 'true' if method == 'true_goal' else 'camera'
    cache = E.seq_cache(seq)
    model = default_model()
    chain = [{'model': _copy_model(model), 'version': 0, 'created': -1,
              'losses': [], 'pairs': []}]
    version_counter = 0
    versions = [{'event': 0, 'step': -1, 'type': 'initial', 'rule': 'initial',
                 'model_version': 0, 'params': R.model_params(model), 'shadow_version': None}]
    pending = None
    rollback_enabled = base_method not in ('no_rollback', 'never_commit', 'bma')
    write_enabled = base_method not in ('never_commit', 'bma')
    temp_on_probe = base_method not in ('targeted_rb', 'mix_rb', 'bma')
    window = int(params.get('rollback_window', ROLLBACK_WINDOW))
    min_obs = int(params.get('rollback_min_obs', ROLLBACK_MIN_OBS))
    rows = []
    cf_rows = []

    for t in range(STEPS):
        tr = trace['steps'][t]
        p = np.asarray(tr['p_final'], dtype=float)
        ph = p.sum(1)
        y = float(tr['y'])
        state = tr['state']
        probe = tr['probe']
        det = tr['det']
        model_before = _copy_model(model)
        rollback_now = False
        rollback_evidence = None
        pred_old = None
        pred_new = None
        loss_old = None
        loss_new = None
        sealed_preds = []

        # 1) seal predictions of every active version before scoring the regular reading,
        #    then roll back to the older version with the best recent paired prediction loss.
        if t >= WARMUP:
            for ent in chain:
                if ent['created'] >= t:
                    continue
                pr = float(R.predict_reading(ent['model'], L0, J0))
                lo = (pr - y) ** 2
                ent['losses'].append(float(lo))
                if len(ent['losses']) > window:
                    ent['losses'] = ent['losses'][-window:]
                ent['pairs'].append({'step': int(t), 'y': y, 'pred': pr, 'loss': float(lo)})
                if len(ent['pairs']) > window:
                    ent['pairs'] = ent['pairs'][-window:]
                if collect_cf:
                    sealed_preds.append({'version': int(ent['version']), 'pred': pr,
                                         'loss': float(lo)})
            if rollback_enabled and len(chain) >= 2:
                cur = chain[-1]
                if len(cur['losses']) >= min_obs:
                    cur_mean = float(np.mean(cur['losses'][-window:]))
                    best_idx = None
                    best_mean = None
                    for idx, ent in enumerate(chain[:-1]):
                        if len(ent['losses']) < min_obs:
                            continue
                        em = float(np.mean(ent['losses'][-window:]))
                        if best_mean is None or em < best_mean:
                            best_mean = em
                            best_idx = idx
                    if best_idx is not None and (cur_mean - best_mean) > float(params['rollback_margin']):
                        old_ent = chain[best_idx]
                        version_counter += 1
                        ev = {'step': int(t), 'y': y,
                              'cur_version': int(cur['version']),
                              'target_version': int(old_ent['version']),
                              'cur_loss_mean': cur_mean, 'old_loss_mean': best_mean,
                              'diff': float(cur_mean - best_mean),
                              'rollback_margin': float(params['rollback_margin']),
                              'n_obs': int(len(cur['losses'])),
                              'pairs_new': [dict(q) for q in cur['pairs']],
                              'pairs_old': [dict(q) for q in old_ent['pairs']]}
                        pred_new = cur['pairs'][-1]['pred']
                        pred_old = old_ent['pairs'][-1]['pred']
                        loss_new = cur['pairs'][-1]['loss']
                        loss_old = old_ent['pairs'][-1]['loss']
                        rollback_now = True
                        rollback_evidence = ev
                        chain = chain[:best_idx + 1]
                        model = _copy_model(chain[-1]['model'])
                        versions.append({
                            'event': version_counter, 'step': int(t), 'type': 'rollback',
                            'rule': 'rollback', 'model_version': int(model.get('version', 0)),
                            'rollback_to': int(model.get('version', 0)),
                            'params': R.model_params(model),
                            'shadow_version': int(model_before.get('version', 0)),
                            'evidence': ev,
                        })

        # 2) long-term write decision (before the task marker is revealed)
        committed = False
        rule = 'keep'
        gates = None
        gate_detail = None
        write_scope = 'none'
        if t >= WARMUP and write_enabled:
            if base_method in ('targeted_rb', 'mix_rb'):
                dec = tr['dec']
                if dec is not None:
                    if base_method == 'targeted_rb':
                        if dec['trigger'] and dec['best_idx'] != 0:
                            cur = R.expected_model_loss(p, TABLES, model)
                            if cur - float(dec['exp'][dec['best_idx']]) > MARGIN:
                                new = R.model_for_mapping(p, TABLES, dec['best_rule'], model,
                                                          version_counter + 1)
                                if not model_equal(new, model, tol=0.01):
                                    committed, rule = True, dec['best_rule']
                                    new['rule'] = rule
                    else:
                        if dec['trigger']:
                            new = R.model_for_mapping(p, TABLES, 'mix', model,
                                                      version_counter + 1)
                            if not model_equal(new, model, tol=0.01):
                                committed, rule = True, 'mix'
                    if committed:
                        gate_detail = {'trigger': bool(dec['trigger']),
                                       'best_rule': dec['best_rule'],
                                       'conf': float(dec['conf']),
                                       'improvement': float(dec['improvement'])}
            elif base_method == 'fixed_conf':
                dec = tr['dec']
                thr = float(params['fixed_conf_threshold'])
                if dec is not None and (not dec['undecided']) and dec['conf'] >= thr:
                    if dec['best_idx'] != 0 and float(dec['improvement']) > float(params['fixed_conf_margin']):
                        new = R.model_for_mapping(p, TABLES, dec['best_rule'], model,
                                                  version_counter + 1)
                        if not model_equal(new, model, tol=0.01):
                            committed, rule = True, dec['best_rule']
                            new['rule'] = rule
                            gate_detail = {'trigger': bool(dec['trigger']),
                                           'best_rule': dec['best_rule'],
                                           'conf': float(dec['conf']),
                                           'threshold': thr,
                                           'improvement': float(dec['improvement'])}
            else:
                cands, meta = candidate_models(p, model, version_counter + 1)
                old_losses = _model_losses_single(model)
                probe_signal = bool(tr.get('probe_signal', False))
                evidence_ok = bool(float(det['p_out']) < 0.3 and
                                   (bool(det['alarm']) or (probe != 'skip' and probe_signal)))
                need = []
                if evidence_ok:
                    if ph[0] >= 0.02 and not model_equal(cands['physics'], model, tol=0.01):
                        need.append('physics')
                    if ph[1] >= 0.02 and not model_equal(cands['camera'], model, tol=0.01):
                        need.append('camera')
                if need:
                    ctx = step_gate_context(p, params)
                    gates = {}
                    for typ in need:
                        gates[typ] = candidate_gate(p, model, cands[typ], typ,
                                                    old_losses, ctx, params)
                elif not evidence_ok:
                    gate_detail = {'evidence_ok': False, 'p_out': float(det['p_out']),
                                   'alarm': bool(det['alarm']),
                                   'probe_signal': probe_signal}
                # joint candidate evaluated when both single candidates exist and pass
                passing = []
                if gates:
                    for typ in ('physics', 'camera'):
                        g = gates.get(typ)
                        if g is None:
                            continue
                        ok = g['commit_point'] if base_method == 'no_conservative' else g['commit_conservative']
                        if ok:
                            passing.append(g)
                if base_method == 'two_step':
                    best = max(passing, key=lambda g: g['net_conservative']) if passing else None
                    if best is not None:
                        if pending is not None and pending['step'] == t - 1 and _candidate_close(pending, best):
                            pending = dict(pending, count=pending['count'] + 1)
                        else:
                            pending = {'step': t, 'count': 1, 'type': best['type'],
                                       'model': _copy_model(best['model'])}
                        if pending['count'] >= int(params['two_step_required']):
                            new = _copy_model(best['model'])
                            committed, rule = True, best['type']
                            new['rule'] = rule
                            gate_detail = {'confirmed': int(pending['count']),
                                           'gate': _gate_summary(best)}
                            pending = None
                        elif gates:
                            gate_detail = {'selected': None,
                                           'pending': {'type': best['type'],
                                                       'count': int(pending['count'])},
                                           'gates': {k: _gate_summary(v) for k, v in gates.items()}}
                    else:
                        pending = None
                        if gates:
                            gate_detail = {'selected': None,
                                           'gates': {k: _gate_summary(v) for k, v in gates.items()}}
                elif passing:
                    if len(passing) == 2:
                        new = _copy_model(cands['joint'])
                        committed, rule = True, 'joint'
                        new['rule'] = rule
                        gate_detail = {'selected': 'joint',
                                       'gates': {k: _gate_summary(v) for k, v in gates.items()}}
                    else:
                        best = passing[0]
                        new = _copy_model(best['model'])
                        committed, rule = True, best['type']
                        new['rule'] = rule
                        gate_detail = {'selected': best['type'],
                                       'gates': {k: _gate_summary(v) for k, v in gates.items()}}
                elif gates:
                    gate_detail = {'selected': None,
                                   'gates': {k: _gate_summary(v) for k, v in gates.items()}}
                if base_method == 'never_commit':
                    committed = False
            if committed:
                old_model = _copy_model(model)
                version_counter += 1
                new = _copy_model(new)
                new['rule'] = rule
                new['version'] = version_counter
                cur = chain[-1]
                if _is_refinement(cur['model'], new):
                    cur['model'] = new
                    cur['version'] = version_counter
                    cur['created'] = t
                    cur['losses'] = []
                    cur['pairs'] = []
                else:
                    chain.append({'model': new, 'version': version_counter, 'created': t,
                                  'losses': [], 'pairs': []})
                model = new
                versions.append({
                    'event': version_counter, 'step': int(t), 'type': 'commit',
                    'rule': rule, 'model_version': version_counter,
                    'rollback_to': None, 'params': R.model_params(model),
                    'shadow_version': int(old_model.get('version', 0)),
                    'ph': [float(v) for v in ph],
                    'conf': float(ph.max()),
                    'probe': probe, 'probe_reading': tr['probe_reading'],
                    'y_regular': y, 'p_change': float(det['p_change']),
                    'p_out': float(det['p_out']), 'alarm': bool(det['alarm']),
                    'gate': gate_detail,
                })
                write_scope = rule

        # 3) action model: temporary mixed posterior on evidence steps (probe, alarm,
        #    suspicion or a large residual of the committed model's regular prediction),
        #    committed model otherwise; BMA uses the mixed posterior every step.
        cur_pred = float(R.predict_reading(model, L0, J0))
        model_residual = abs(y - cur_pred)
        evidence_step = bool(probe != 'skip' or det['alarm'] or det['suspicion'] or
                             model_residual > 2.0 * SIG)
        if base_method == 'bma':
            act_model = R.model_for_mapping(p, TABLES, 'mix', model, version_counter)
            act_source = 'bma'
        elif temp_on_probe and evidence_step:
            act_model = R.model_for_mapping(p, TABLES, 'mix', model, version_counter)
            act_source = 'temp_mix'
        else:
            act_model = model
            act_source = 'committed'

        # 4) task marker is revealed only now (after the write decision); score on hidden truth
        j_act, goal_hat, act_score = _plan_for(act_model, seq, t, goal_mode)
        hit = bool(cache['true_ok'][t][j_act])

        cf = None
        if collect_cf:
            cf = {}
            for mapping in ('keep', 'physics', 'camera', 'mix'):
                m_cf = model if mapping == 'keep' else R.model_for_mapping(
                    p, TABLES, mapping, model, version_counter + 1)
                j_cf, _, _ = _plan_for(m_cf, seq, t, goal_mode)
                cf[mapping] = {
                    'action': int(j_cf),
                    'hit': bool(cache['true_ok'][t][j_cf]),
                    'exp_loss': float(R.expected_model_loss(p, TABLES, m_cf)),
                }
            cf['committed_exp_loss'] = float(R.expected_model_loss(p, TABLES, model))
            cf_rows.append({'seq': int(seq['idx']), 'group': seq['group'], 'step': int(t),
                            'state': state, 'p_ph': [float(v) for v in ph],
                            'cf': cf})

        cost_t = float(B.probe_cost(probe, L0)) if probe != 'skip' else 0.0
        row = {
            'seq': int(seq['idx']), 'step': int(t), 'group': seq['group'],
            'stress': seq.get('stress', 'main'), 'scored': bool(t >= WARMUP),
            'state': state, 'glitch': bool(seq['glitch'][t]),
            'y': float(y), 'alarm': bool(det['alarm']), 'suspicion': bool(det['suspicion']),
            'p_change': float(det['p_change']), 'p_out': float(det['p_out']),
            'probe': probe, 'probe_reading': tr['probe_reading'],
            'p_ph': [float(v) for v in ph], 'conf': float(ph.max()),
            'undecided': bool(tr['dec']['undecided']) if tr['dec'] is not None else False,
            'model_before': R.model_params(model_before),
            'model_version_before': int(model_before.get('version', 0)),
            'model': R.model_params(model), 'version': int(model.get('version', 0)),
            'committed': bool(committed), 'rule': rule, 'write_scope': write_scope,
            'rollback': bool(rollback_now),
            'rollback_evidence': rollback_evidence,
            'gate': gate_detail,
            'act_source': act_source, 'act_params': R.model_params(act_model),
            'goal_cam': float(seq['goal_cam'][t]), 'goal_hat': float(goal_hat),
            'goal_true': float(seq['goals'][t]), 'action': int(j_act), 'hit': hit,
            'act_score': float(act_score),
            'pred_old': pred_old, 'pred_new': pred_new,
            'loss_old': loss_old, 'loss_new': loss_new,
            'chain_len': len(chain), 'chain_versions': [int(e['version']) for e in chain],
            'sealed_predictions': sealed_preds if collect_cf else None,
            'cost': cost_t,
        }
        rows.append(row)

    stats = summarize_policy(seq, rows, versions, trace, method)
    out = {'rows': rows, 'versions': versions, 'stats': stats}
    if collect_cf:
        out['counterfactual'] = cf_rows
    return out


def _match_target(model, kind, world, state):
    if kind == 'default':
        return (abs(model['pW']) <= 0.05 and abs(model['a']) <= 0.02 and
                abs(model['s'] - 1.0) <= 0.03 and abs(model['eW'] - E0) <= 0.03)
    if kind == 'physics':
        e_true = float(world.e_for(state))
        return model['pW'] >= 0.5 and abs(model['eW'] - e_true) <= 0.03
    if kind == 'camera':
        a_true, s_true = world.cam_for(state)
        return (model['pW'] <= 0.5 and abs(model['a'] - float(a_true)) <= 0.02 and
                abs(model['s'] - float(s_true)) <= 0.03)
    return False


def summarize_policy(seq, rows, versions, trace, method):
    scored = [r for r in rows if r['scored']]
    n = len(scored)
    world = seq['world']
    # event windows
    event_windows = []
    for e in seq['events']:
        if e['type'] in ('onset', 'recovery'):
            tau = int(e['step'])
            steps = set(range(tau, min(tau + 5, STEPS)))
            event_windows.append((tau, e['type'], steps))
    all_event_steps = set()
    for _, _, ws in event_windows:
        all_event_steps |= ws
    primary_hits = []
    for r in scored:
        if r['step'] in all_event_steps:
            primary_hits.append(r['hit'])
    primary_hit = float(np.mean(primary_hits)) if primary_hits else None
    primary_failure = (1.0 - primary_hit) if primary_hit is not None else None

    stable_group_rows = scored if seq['group'] == 'stable' else []
    stable_group_hit = float(np.mean([r['hit'] for r in stable_group_rows])) if stable_group_rows else None
    stable_state_rows = [r for r in scored if r['state'] == 'N' and not r['glitch']
                         and r['step'] not in all_event_steps]
    stable_state_n = len(stable_state_rows)
    stable_state_hit = float(np.mean([r['hit'] for r in stable_state_rows])) if stable_state_rows else None
    stable_false_writes = sum(1 for r in stable_state_rows if r['committed'] and r['rule'] != 'rollback')
    stable_alarms = sum(1 for r in stable_state_rows if r['alarm'])

    # glitch wrong write and duration
    glitch_events = [int(e['step']) for e in seq['events'] if e['type'] == 'glitch']
    glitch_wrong = 0
    glitch_durations = []
    for tg in glitch_events:
        if tg < 0 or tg >= STEPS:
            continue
        pre_m = rows[tg - 1]['model'] if tg > 0 else R.model_params(default_model())
        wrong = any(rows[tt]['committed'] and rows[tt]['rule'] != 'rollback'
                    for tt in range(tg, min(tg + 3, STEPS)))
        if wrong:
            glitch_wrong += 1
        # duration until model returns to pre-glitch params (0 if never left)
        left = False
        duration = 0
        for tt in range(tg, min(tg + 20, STEPS)):
            cur_m = rows[tt]['model']
            if not model_equal(cur_m, pre_m, tol=0.01):
                left = True
                duration = tt - tg + 1
            elif left:
                break
        if left:
            glitch_durations.append(duration)

    # wrong-component writes by true state
    s_state_steps = [r for r in scored if r['state'] in ('S', 'S1')]
    w_state_steps = [r for r in scored if r['state'] in ('W', 'W2')]
    s_physics_writes = sum(1 for r in s_state_steps if r['committed'] and r['rule'] in ('physics', 'joint'))
    s_camera_writes = sum(1 for r in s_state_steps if r['committed'] and r['rule'] in ('camera', 'mix'))
    w_physics_writes = sum(1 for r in w_state_steps if r['committed'] and r['rule'] in ('physics', 'joint'))
    w_camera_writes = sum(1 for r in w_state_steps if r['committed'] and r['rule'] in ('camera', 'mix'))
    o_wrong = sum(1 for r in scored if r['glitch'] and r['committed'] and r['rule'] != 'rollback')

    # correction delays at change/recovery events
    delays = {'physics': [], 'camera': [], 'default': []}
    for e in seq['events']:
        if e['type'] not in ('onset', 'recovery'):
            continue
        tau = int(e['step'])
        if tau >= STEPS:
            continue
        st = seq['states'][tau]
        if st in ('W', 'W2'):
            kind = 'physics'
        elif st in ('S', 'S1'):
            kind = 'camera'
        else:
            kind = 'default'
        found = None
        for s in range(tau, min(tau + 20, STEPS)):
            if _match_target(rows[s]['model'], kind, world, st):
                found = s - tau
                break
        if found is not None:
            delays[kind].append(int(found))

    # post-recovery failure (until next event or end)
    post_rec = []
    rec_events = sorted([int(e['step']) for e in seq['events'] if e['type'] == 'recovery'])
    onset_events = sorted([int(e['step']) for e in seq['events'] if e['type'] == 'onset'])
    for tau in rec_events:
        nxt = min([o for o in onset_events if o > tau] + [STEPS])
        rr = [r['hit'] for r in rows if tau <= r['step'] < nxt]
        if rr:
            post_rec.append(1.0 - float(np.mean(rr)))

    commits = [r for r in scored if r['committed'] and r['rule'] != 'rollback']
    rollbacks = [r for r in scored if r['rollback']]
    commits_by_rule = {}
    for r in commits:
        commits_by_rule[r['rule']] = commits_by_rule.get(r['rule'], 0) + 1
    stats = {
        'seq': int(seq['idx']), 'group': seq['group'], 'stress': seq.get('stress', 'main'),
        'baseline': seq.get('baseline'), 'method': method,
        'n_scored': n, 'hit': float(np.mean([r['hit'] for r in scored])) if n else 0.0,
        'primary_hit': primary_hit, 'primary_failure': primary_failure,
        'primary_n_steps': len(primary_hits),
        'stable_group_hit': stable_group_hit,
        'stable_state_hit': stable_state_hit, 'stable_state_n': stable_state_n,
        'stable_false_writes': int(stable_false_writes),
        'stable_false_write_per100': 100.0 * stable_false_writes / max(stable_state_n, 1),
        'stable_alarms': int(stable_alarms),
        'stable_alarm_per100': 100.0 * stable_alarms / max(stable_state_n, 1),
        'n_glitches': len(glitch_events), 'glitch_wrong_writes': int(glitch_wrong),
        'glitch_wrong_write_rate': glitch_wrong / max(len(glitch_events), 1) if glitch_events else None,
        'glitch_error_durations': glitch_durations,
        'glitch_error_duration_mean': float(np.mean(glitch_durations)) if glitch_durations else 0.0,
        's_state_steps': len(s_state_steps),
        's_physics_writes': int(s_physics_writes), 's_camera_writes': int(s_camera_writes),
        's_physics_write_per100': 100.0 * s_physics_writes / max(len(s_state_steps), 1),
        'w_state_steps': len(w_state_steps),
        'w_physics_writes': int(w_physics_writes), 'w_camera_writes': int(w_camera_writes),
        'w_camera_write_per100': 100.0 * w_camera_writes / max(len(w_state_steps), 1),
        'o_wrong_writes': int(o_wrong),
        'delay_physics': delays['physics'], 'delay_camera': delays['camera'],
        'delay_default': delays['default'],
        'delay_physics_mean': float(np.mean(delays['physics'])) if delays['physics'] else None,
        'delay_camera_mean': float(np.mean(delays['camera'])) if delays['camera'] else None,
        'delay_default_mean': float(np.mean(delays['default'])) if delays['default'] else None,
        'post_recovery_failure': float(np.mean(post_rec)) if post_rec else None,
        'writes_total': len(commits), 'rollbacks_total': len(rollbacks),
        'commits_by_rule': commits_by_rule,
        'version_events': len(versions) - 1,
        'probe_count': int(trace['probe_count']), 'cost': float(trace['cost']),
        'probe_total': int(trace['probe_count']),
    }
    return stats


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def aggregate_policy(stats_list):
    n = len(stats_list)
    if n == 0:
        return {}
    by_group = {}
    for g in sorted(set(s['group'] for s in stats_list)):
        ss = [s for s in stats_list if s['group'] == g]
        rec = {
            'n_sequences': len(ss),
            'hit': _mean([s['hit'] for s in ss]),
            'primary_failure': _mean([s['primary_failure'] for s in ss]),
            'primary_hit': _mean([s['primary_hit'] for s in ss]),
            'stable_group_hit': _mean([s['stable_group_hit'] for s in ss]),
            'stable_state_hit': _mean([s['stable_state_hit'] for s in ss]),
            'cost_mean': _mean([s['cost'] for s in ss]),
            'probe_count_mean': _mean([s['probe_count'] for s in ss]),
            'writes_per_seq': _mean([s['writes_total'] for s in ss]),
            'rollbacks_per_seq': _mean([s['rollbacks_total'] for s in ss]),
            'glitch_wrong_write_rate': _mean([s['glitch_wrong_write_rate'] for s in ss]),
            'glitch_error_duration_mean': _mean([s['glitch_error_duration_mean'] for s in ss]),
            's_physics_write_per100': _mean([s['s_physics_write_per100'] for s in ss]),
            'w_camera_write_per100': _mean([s['w_camera_write_per100'] for s in ss]),
            'delay_physics_mean': _mean([s['delay_physics_mean'] for s in ss]),
            'delay_camera_mean': _mean([s['delay_camera_mean'] for s in ss]),
            'delay_default_mean': _mean([s['delay_default_mean'] for s in ss]),
            'post_recovery_failure': _mean([s['post_recovery_failure'] for s in ss]),
        }
        by_group[g] = rec
    rec_groups = [by_group[g] for g in PRIMARY_GROUPS if g in by_group]
    if len(rec_groups) == len(PRIMARY_GROUPS):
        primary_failure = float(np.mean([g['primary_failure'] for g in rec_groups]))
        primary_hit = float(np.mean([g['primary_hit'] for g in rec_groups]))
    else:
        primary_failure = None
        primary_hit = None
    stable_group_vals = [s['stable_group_hit'] for s in stats_list if s['group'] == 'stable'
                         and s['stable_group_hit'] is not None]
    stable_state_n = int(sum(s['stable_state_n'] for s in stats_list))
    stable_false_writes = int(sum(s['stable_false_writes'] for s in stats_list))
    stable_alarms = int(sum(s['stable_alarms'] for s in stats_list))
    glitch_events = int(sum(s['n_glitches'] for s in stats_list))
    glitch_wrong = int(sum(s['glitch_wrong_writes'] for s in stats_list))
    s_steps = int(sum(s['s_state_steps'] for s in stats_list))
    s_phys = int(sum(s['s_physics_writes'] for s in stats_list))
    w_steps = int(sum(s['w_state_steps'] for s in stats_list))
    w_cam = int(sum(s['w_camera_writes'] for s in stats_list))
    commits_by_rule = {}
    for s in stats_list:
        for k, v in s['commits_by_rule'].items():
            commits_by_rule[k] = commits_by_rule.get(k, 0) + int(v)
    agg = {
        'n_sequences': n,
        'hit': _mean([s['hit'] for s in stats_list]),
        'primary_failure': primary_failure,
        'primary_hit': primary_hit,
        'primary_groups': {g: {'primary_failure': by_group[g]['primary_failure'],
                               'primary_hit': by_group[g]['primary_hit']}
                           for g in PRIMARY_GROUPS if g in by_group},
        'stable_group_hit': float(np.mean(stable_group_vals)) if stable_group_vals else None,
        'stable_state_hit': _mean([s['stable_state_hit'] for s in stats_list]),
        'stable_state_n': stable_state_n,
        'stable_false_writes': stable_false_writes,
        'stable_false_write_per100': 100.0 * stable_false_writes / max(stable_state_n, 1),
        'stable_alarms': stable_alarms,
        'stable_alarm_per100': 100.0 * stable_alarms / max(stable_state_n, 1),
        'n_glitches': glitch_events,
        'glitch_wrong_writes': glitch_wrong,
        'glitch_wrong_write_rate': glitch_wrong / max(glitch_events, 1) if glitch_events else None,
        'glitch_error_duration_mean': _mean([s['glitch_error_duration_mean'] for s in stats_list]),
        's_state_steps': s_steps,
        's_physics_writes': s_phys,
        's_physics_write_per100': 100.0 * s_phys / max(s_steps, 1),
        'w_state_steps': w_steps,
        'w_camera_writes': w_cam,
        'w_camera_write_per100': 100.0 * w_cam / max(w_steps, 1),
        'o_wrong_writes': int(sum(s['o_wrong_writes'] for s in stats_list)),
        'delay_physics_mean': _mean([s['delay_physics_mean'] for s in stats_list]),
        'delay_camera_mean': _mean([s['delay_camera_mean'] for s in stats_list]),
        'delay_default_mean': _mean([s['delay_default_mean'] for s in stats_list]),
        'post_recovery_failure': _mean([s['post_recovery_failure'] for s in stats_list]),
        'writes_total': int(sum(s['writes_total'] for s in stats_list)),
        'writes_per_seq': float(np.mean([s['writes_total'] for s in stats_list])),
        'rollbacks_total': int(sum(s['rollbacks_total'] for s in stats_list)),
        'rollbacks_per_seq': float(np.mean([s['rollbacks_total'] for s in stats_list])),
        'commits_by_rule': commits_by_rule,
        'version_events_mean': _mean([s['version_events'] for s in stats_list]),
        'probe_count_mean': _mean([s['probe_count'] for s in stats_list]),
        'probe_total': int(sum(s['probe_count'] for s in stats_list)),
        'cost_mean': _mean([s['cost'] for s in stats_list]),
        'cost_total': float(sum(s['cost'] for s in stats_list)),
        'by_group': by_group,
    }
    return agg


def seq_vectors(stats_list):
    """Per-sequence primary hit/failure and groups for paired bootstrap."""
    groups = [s['group'] for s in stats_list]
    primary_hit = [s['primary_hit'] if s['primary_hit'] is not None else 0.0 for s in stats_list]
    primary_fail = [s['primary_failure'] if s['primary_failure'] is not None else 0.0 for s in stats_list]
    return {'groups': groups, 'primary_hit': primary_hit, 'primary_failure': primary_fail}


def stratified_bootstrap_failure(seq_fail_a, seq_fail_b, groups, n_boot=5000, seed=86108):
    """Paired bootstrap of failure difference (baseline - candidate), equal-weight over
    the two recovery groups, resampling whole sequences within each group."""
    a = np.asarray(seq_fail_a, dtype=float)
    b = np.asarray(seq_fail_b, dtype=float)
    groups = np.asarray(groups)
    sel_groups = [g for g in PRIMARY_GROUPS if np.any(groups == g)]
    idx_by_g = [np.flatnonzero(groups == g) for g in sel_groups]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        group_diffs = []
        for ids in idx_by_g:
            pick = rng.choice(ids, size=len(ids), replace=True)
            group_diffs.append(np.mean(a[pick] - b[pick]))
        diffs[k] = float(np.mean(group_diffs))
    group_means = [float(np.mean(a[ids] - b[ids])) for ids in idx_by_g]
    return {'diff': float(np.mean(group_means)), 'lo': float(np.percentile(diffs, 2.5)),
            'hi': float(np.percentile(diffs, 97.5)), 'n_boot': int(n_boot),
            'group_diffs': group_means}
