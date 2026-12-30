"""HW-05 / 03. Controlled diagnosis line: one active probe after an equal first reading.

Samples equivalence triples (W, S, O share the first reading and the pre-drawn probe noise),
evaluates candidate probe-selection methods with a fixed posterior, repair rule, action set
and cost table, and reports diagnosis and three independent verification metrics.

This module is a harness for the controlled line; policy logic lives in belief.py and
kinematics.py. No truth simulator is imported here.
"""
import argparse
from pathlib import Path
import numpy as np

from .config import (CFG, SIGMA, E0, L0, M0, MU0, J0, PROBES, PROBE_NAMES,
                     IMPULSES, TERM_WALL, TERM_TIME, TOL)
from . import belief as B
from . import kinematics as K
from . import jsonio as IO

CAUSES = B.CAUSES
RULES = B.RULES
DELTA_GRID = B.delta_grid('controlled')
LAMS = [float(v) for v in CFG['design']['penalties']]
UNDECIDED = float(CFG['design']['undecided'])
FIXED_PROBES = ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate']
METHODS = (['zero', 'random'] + FIXED_PROBES +
           ['mi', 'sep', 'shallow', 'single_task', 'multi_task', 'proposed_l0', 'proposed'])
DEFAULT_LAM = 0.05
DEFAULT_SHALLOW = {'c': 0.15, 'low': 'skip', 'high_low': 'move_low', 'high_high': 'move_low'}


def virtual_tasks():
    rng = np.random.default_rng(np.random.SeedSequence(CFG['seeds']['virtual']))
    n = CFG['counts']['virtual_tasks']
    return {'goal': rng.uniform(*CFG['evaluate']['verify']['goals'], n),
            'm': rng.uniform(*CFG['evaluate']['verify']['slider_m'], n),
            'mu': rng.uniform(*CFG['evaluate']['verify']['slider_mu'], n)}


def _e_grid():
    lo, hi, n = CFG['design']['e_grid']
    return np.linspace(lo, hi, int(n))


HIT = B.HitTables(virtual_tasks(), _e_grid())


def pick_action(score):
    m = score.max()
    ids = np.flatnonzero(score >= m - 1e-12)
    return int(ids[len(ids) // 2])


def sample_triples(seed, n):
    out = []
    for idx in range(n):
        rng_env = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 0)))
        rng_read = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 1)))
        rng_hold = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 3)))
        m = float(rng_env.uniform(*CFG['controlled']['m']))
        mu = float(rng_env.uniform(*CFG['controlled']['mu']))
        e0 = float(rng_env.uniform(*CFG['controlled']['e0']))
        delta = float(rng_env.uniform(*CFG['controlled']['delta']))
        L0v = float(rng_env.choice(CFG['controlled']['L0_choices']))
        e1 = e0 - delta
        s_true = (e1 / e0) ** 2
        a_true = L0v * (1.0 - s_true)
        eps1 = float(rng_read.normal(0.0, SIGMA))
        eps_probe = {p: float(rng_read.normal(0.0, SIGMA)) for p in FIXED_PROBES}

        def true_mean(cause, probe):
            spec = PROBES[probe]
            if spec['type'] == 'static':
                return a_true if cause == 'S' else 0.0
            wall = L0v if spec['wall'] == 'L0' else spec['wall']
            j = spec['J']
            if cause == 'W':
                x, _ = K.stop_x(m, mu, e1, j, wall)
                return float(x)
            x0, _ = K.stop_x(m, mu, e0, j, wall)
            x0 = float(x0)
            if cause == 'S':
                return L0v + s_true * (x0 - L0v)
            return x0

        y1 = true_mean('W', 'retest') + eps1
        readings = {}
        for cause in CAUSES:
            readings[cause] = {}
            for p in PROBE_NAMES:
                readings[cause][p] = None if p == 'skip' else true_mean(cause, p) + eps_probe[p]
        hold = {
            'goal_v': float(rng_hold.uniform(*CFG['evaluate']['verify']['goals'])),
            'm_v': float(rng_hold.uniform(*CFG['evaluate']['verify']['slider_m'])),
            'mu_v': float(rng_hold.uniform(*CFG['evaluate']['verify']['slider_mu'])),
            'ruler_x': float(rng_hold.uniform(*CFG['evaluate']['verify']['ruler'])),
            'ruler_eps': float(rng_hold.normal(0.0, SIGMA)),
            'stop_wall': float(rng_hold.uniform(*CFG['evaluate']['verify']['stop_wall'])),
            'stop_J': float(rng_hold.uniform(*CFG['evaluate']['verify']['stop_impulse'])),
        }
        out.append({'idx': idx, 'm': m, 'mu': mu, 'e0': e0, 'e1': e1, 'delta': delta, 'L0': L0v,
                    's_true': s_true, 'a_true': a_true, 'y1': y1, 'readings': readings, 'hold': hold})
    return out


def _true_world(cause, tr):
    e_true = tr['e1'] if cause == 'W' else tr['e0']
    if cause == 'S':
        a_t, s_t = tr['a_true'], tr['s_true']
    else:
        a_t, s_t = 0.0, 1.0
    return e_true, a_t, s_t


def analyze_triple(tr, lams=LAMS):
    space = B.StateSpace(tr['m'], tr['mu'], tr['e0'], tr['L0'], DELTA_GRID)
    tables = B.LossTables(space, HIT)
    p1 = space.posterior_first(tr['y1'])
    scores = B.probe_scores(space, tables, p1, lams)
    hold = tr['hold']
    # shadow old model (keep): e0, normal camera
    x0h, h0h = K.forward(hold['m_v'], hold['mu_v'], tr['e0'], IMPULSES, TERM_WALL, TERM_TIME)
    hit0 = (h0h & (np.abs(x0h - hold['goal_v']) <= TOL)).astype(float)
    j_old = pick_action(hit0)
    rx = float(tables.rx)
    outcomes = {}
    for probe in PROBE_NAMES:
        for cause in CAUSES:
            z = tr['readings'][cause][probe]
            p = space.posterior_after(p1, probe, z)
            ph = p.sum(1)
            pred = int(np.argmax(ph))
            conf = float(ph[pred])
            e_true, a_t, s_t = _true_world(cause, tr)
            # shadow old model on the three verifications
            xt_old, ht_old = K.forward(hold['m_v'], hold['mu_v'], e_true, IMPULSES[j_old],
                                       TERM_WALL, TERM_TIME)
            old_hit = bool(np.ravel(ht_old)[0] and
                           abs(float(np.ravel(xt_old)[0]) - hold['goal_v']) <= TOL)
            actual_y = a_t + s_t * hold['ruler_x'] + hold['ruler_eps']
            old_err2 = abs(hold['ruler_x'] - actual_y)
            x_true_stop, _ = K.stop_x(tr['m'], tr['mu'], e_true, hold['stop_J'], hold['stop_wall'])
            x_true_stop = float(x_true_stop)
            x_old_stop, _ = K.stop_x(tr['m'], tr['mu'], tr['e0'], hold['stop_J'], hold['stop_wall'])
            old_err3 = abs(float(x_old_stop) - x_true_stop)
            L = tables.rule_losses(p[None])
            rule_by_lam = {}
            keys_all = ('L_ctrl', 'L_cam', 'L_stop')
            for lam in lams:
                exp = tables.expected(p[None], L, lam=lam, keys=keys_all)[0]
                rule_by_lam[lam] = int(np.argmin(exp))
            verif = {}
            for rname in RULES:
                m = L['models'][rname]
                pW = float(np.asarray(m['pW']).reshape(-1)[0])
                eW = float(np.asarray(m['eW']).reshape(-1)[0])
                a = float(np.asarray(m['a']).reshape(-1)[0])
                s = float(np.asarray(m['s']).reshape(-1)[0])
                x1, h1 = K.forward(hold['m_v'], hold['mu_v'], eW, IMPULSES, TERM_WALL, TERM_TIME)
                hit1m = (h1 & (np.abs(x1 - hold['goal_v']) <= TOL)).astype(float)
                score = (1.0 - pW) * hit0 + pW * hit1m
                j = pick_action(score)
                xt, ht = K.forward(hold['m_v'], hold['mu_v'], e_true, IMPULSES[j],
                                   TERM_WALL, TERM_TIME)
                hit_truth = bool(np.ravel(ht)[0] and
                                 abs(float(np.ravel(xt)[0]) - hold['goal_v']) <= TOL)
                pred_y = a + s * hold['ruler_x']
                err2 = abs(pred_y - actual_y)
                x0s, _ = K.stop_x(tr['m'], tr['mu'], tr['e0'], hold['stop_J'], hold['stop_wall'])
                xWs, _ = K.stop_x(tr['m'], tr['mu'], eW, hold['stop_J'], hold['stop_wall'])
                pred_x = (1.0 - pW) * float(x0s) + pW * float(xWs)
                err3 = abs(pred_x - x_true_stop)
                verif[rname] = {
                    'hit1': hit_truth, 'err2': float(err2), 'err3': float(err3), 'action': j,
                    'pW': pW, 'eW': eW, 'a': a, 's': s,
                    'rescued': bool((not old_hit) and hit_truth),
                    'harmed': bool(old_hit and (not hit_truth)),
                    'err2_improved': bool(err2 < old_err2 - 1e-9),
                    'err2_worsened': bool(err2 > old_err2 + 1e-9),
                    'err3_improved': bool(err3 < old_err3 - 1e-9),
                    'err3_worsened': bool(err3 > old_err3 + 1e-9),
                }
            onehot = np.zeros(3)
            onehot[CAUSES.index(cause)] = 1.0
            outcomes[(probe, cause)] = {
                'ph': ph, 'pred': pred, 'conf': conf, 'undecided': bool(conf < UNDECIDED),
                'nll': float(-np.log(max(ph[CAUSES.index(cause)], 1e-300))),
                'brier': float(((ph - onehot) ** 2).sum()),
                'rule_by_lam': rule_by_lam,
                'old': {'hit1': old_hit, 'err2': float(old_err2), 'err3': float(old_err3),
                        'action': j_old},
                'verif': verif,
            }
    return {'space': space, 'p1': p1, 'scores': scores, 'outcomes': outcomes, 'tables': tables}


def choose_probe(method, tr, scores, lam_idx, shallow=None, rng=None):
    if method == 'zero':
        return 'skip'
    if method == 'random':
        return FIXED_PROBES[int(rng.integers(0, len(FIXED_PROBES)))]
    if method in FIXED_PROBES:
        return method
    if method == 'mi':
        return max(FIXED_PROBES, key=lambda p: scores[p]['mi'])
    if method == 'sep':
        return max(FIXED_PROBES, key=lambda p: scores[p]['sep'])
    if method == 'shallow':
        x_old = float(np.ravel(K.stop_x(tr['m'], tr['mu'], tr['e0'], J0, tr['L0'])[0])[0])
        r1 = tr['y1'] - x_old
        if r1 < shallow['c']:
            return shallow['low']
        return shallow['high_low'] if tr['L0'] < 0.55 else shallow['high_high']
    if method == 'single_task':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_single'])
    if method == 'multi_task':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_multi'])
    if method == 'proposed_l0':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_ctrl'][0])
    if method == 'proposed':
        return max(PROBE_NAMES, key=lambda p: scores[p]['value_ctrl'][lam_idx])
    raise ValueError(method)


def run_choices(triples, analyses, choices, rules, lam_list=LAMS):
    """Score per-triple probe choices and per-cause repair rules.

    ``rules[i]`` is a dict {cause: rule} (or one rule name shared by all causes).
    """
    n = len(triples)
    conf = np.zeros((3, 3), dtype=int)
    undec = np.zeros(3, dtype=int)
    undec_total = 0
    nll, brier, hit1, old_hit = [], [], [], []
    err2, err3, err2_old, err3_old = [], [], [], []
    rescued, harmed = [], []
    e2_imp, e2_wor, e3_imp, e3_wor = [], [], [], []
    err_write = np.zeros(3, dtype=int)
    cost, n_probe, impulse, move_n, cal_n, move_dist = [], [], [], [], [], []
    rule_count = np.zeros((3, 4), dtype=int)
    per_triple = []
    for i in range(n):
        probe = choices[i]
        rec = {'probe': probe, 'per_cause': []}
        for ci, cause in enumerate(CAUSES):
            rname = rules[i][cause] if isinstance(rules[i], dict) else rules[i]
            rule_count[ci, RULES.index(rname)] += 1
            o = analyses[i]['outcomes'][(probe, cause)]
            pred = o['pred']
            if o['undecided']:
                undec[ci] += 1
                undec_total += 1
            else:
                conf[ci, pred] += 1
            nll.append(o['nll'])
            brier.append(o['brier'])
            v = o['verif'][rname]
            od = o['old']
            hit1.append(v['hit1'])
            old_hit.append(od['hit1'])
            err2.append(v['err2'])
            err3.append(v['err3'])
            err2_old.append(od['err2'])
            err3_old.append(od['err3'])
            rescued.append(v['rescued'])
            harmed.append(v['harmed'])
            e2_imp.append(v['err2_improved'])
            e2_wor.append(v['err2_worsened'])
            e3_imp.append(v['err3_improved'])
            e3_wor.append(v['err3_worsened'])
            wrong_write = ((rname == 'physics' and cause != 'W') or
                           (rname == 'camera' and cause != 'S'))
            if wrong_write:
                err_write[ci] += 1
            rec['per_cause'].append({'cause': cause, 'rule': rname, 'pred': pred,
                                     'p': [float(x) for x in o['ph']],
                                     'undecided': o['undecided'], 'hit1': v['hit1'],
                                     'old_hit1': od['hit1'], 'err2': v['err2'],
                                     'err3': v['err3'], 'err2_old': od['err2'],
                                     'err3_old': od['err3'], 'rescued': v['rescued'],
                                     'harmed': v['harmed'], 'wrong_write': bool(wrong_write),
                                     'action': v['action'], 'old_action': od['action'],
                                     'model': {'pW': v['pW'], 'eW': v['eW'],
                                               'a': v['a'], 's': v['s']}})
        spec = PROBES[probe]
        if spec['type'] == 'none':
            c = 0.0
            n_probe.append(0)
            impulse.append(0.0)
            move_n.append(0)
            cal_n.append(0)
            move_dist.append(0.0)
        elif spec['type'] == 'static':
            c = B.probe_cost(probe, triples[i]['L0'])
            n_probe.append(1)
            impulse.append(0.0)
            move_n.append(0)
            cal_n.append(1)
            move_dist.append(0.0)
        else:
            c = B.probe_cost(probe, triples[i]['L0'])
            n_probe.append(1)
            impulse.append(spec['J'])
            wall = triples[i]['L0'] if spec['wall'] == 'L0' else spec['wall']
            mv = abs(wall - triples[i]['L0'])
            move_n.append(int(mv > 0))
            cal_n.append(0)
            move_dist.append(mv)
        cost.append(c)
        rec['cost'] = c
        per_triple.append(rec)
    tp = np.diag(conf).astype(float)
    n_c = conf.sum(axis=1) + undec
    prec = np.where((tp + conf.sum(axis=0) - tp) > 0, tp / np.maximum(tp + conf.sum(axis=0) - tp, 1e-12), 0.0)
    rec_c = tp / np.maximum(n_c, 1e-12)
    f1 = np.where((prec + rec_c) > 0, 2 * prec * rec_c / np.maximum(prec + rec_c, 1e-12), 0.0)
    metrics = {
        'n_triples': n, 'n_tasks': 3 * n,
        'confusion_rows_true_cols_pred': conf.tolist(),
        'undecided_by_cause': undec.tolist(),
        'undecided_rate': undec_total / (3 * n),
        'precision': prec.tolist(), 'recall': rec_c.tolist(), 'f1': f1.tolist(),
        'macro_f1': float(f1.mean()),
        'accuracy_decided': float(tp.sum() / max(conf.sum(), 1)),
        'accuracy_all': float(tp.sum() / (3 * n)),
        'nll': float(np.mean(nll)), 'brier': float(np.mean(brier)),
        'final_hit': float(np.mean(hit1)),
        'old_hit': float(np.mean(old_hit)),
        'rescued_rate': float(np.mean(rescued)),
        'harmed_rate': float(np.mean(harmed)),
        'ruler_mae': float(np.mean(err2)), 'stop_mae': float(np.mean(err3)),
        'ruler_mae_old': float(np.mean(err2_old)), 'stop_mae_old': float(np.mean(err3_old)),
        'ruler_improved_rate': float(np.mean(e2_imp)),
        'ruler_worsened_rate': float(np.mean(e2_wor)),
        'stop_improved_rate': float(np.mean(e3_imp)),
        'stop_worsened_rate': float(np.mean(e3_wor)),
        'error_write_count': int(err_write.sum()),
        'error_write_rate': float(err_write.sum() / (3 * n)),
        'error_write_by_cause': err_write.tolist(),
        'probe_rate': float(np.mean(n_probe)), 'mean_impulse': float(np.mean(impulse)),
        'move_count': int(np.sum(move_n)), 'calibration_count': int(np.sum(cal_n)),
        'mean_move_distance': float(np.mean(move_dist)), 'mean_cost': float(np.mean(cost)),
        'rule_by_cause': rule_count.tolist(),
    }
    return metrics, per_triple


def evaluate_methods(triples, analyses, lam_star, lam_idx, shallow, methods=METHODS, seed=None):
    n = len(triples)
    out = {}
    for m in methods:
        base_seed = (CFG['seeds']['controlled']['dev'] + 555) if seed is None else int(seed)
        rng = np.random.default_rng(np.random.SeedSequence(base_seed,
                                                           spawn_key=(0, METHODS.index(m))))
        choices, rules = [], []
        for i in range(n):
            probe = choose_probe(m, triples[i], analyses[i]['scores'], lam_idx, shallow, rng)
            choices.append(probe)
            li = 0 if m == 'proposed_l0' else lam_idx
            rule_map = {}
            for cause in CAUSES:
                o = analyses[i]['outcomes'][(probe, cause)]
                rule_map[cause] = RULES[o['rule_by_lam'][LAMS[li]]]
            rules.append(rule_map)
        metrics, recs = run_choices(triples, analyses, choices, rules)
        out[m] = {'metrics': metrics, 'records': recs}
    return out


def tune_lam(triples, analyses):
    """Select the error-write penalty on the tuning split by macro F1 (tie-break hit, -cost)."""
    rows = []
    for li, lam in enumerate(LAMS):
        res = evaluate_methods(triples, analyses, lam, li, None, methods=['proposed'])
        m = res['proposed']['metrics']
        rows.append({'lam': lam, 'macro_f1': m['macro_f1'], 'final_hit': m['final_hit'],
                     'mean_cost': m['mean_cost'], 'probe_rate': m['probe_rate'],
                     'error_write_rate': m['error_write_rate'],
                     'ruler_mae': m['ruler_mae'], 'stop_mae': m['stop_mae']})
    best = max(rows, key=lambda r: (r['macro_f1'], r['final_hit'], -r['mean_cost']))
    return best['lam'], rows


SHALLOW_GRID = {
    'c': [0.10, 0.15, 0.20],
    'low': ['skip', 'retest', 'calibrate'],
    'high_low': ['move_high', 'move_low'],
    'high_high': ['move_low', 'move_high'],
}


def tune_shallow(triples, analyses, lam_star, lam_idx):
    rows = []
    for c in SHALLOW_GRID['c']:
        for low in SHALLOW_GRID['low']:
            for hl in SHALLOW_GRID['high_low']:
                for hh in SHALLOW_GRID['high_high']:
                    sh = {'c': c, 'low': low, 'high_low': hl, 'high_high': hh}
                    res = evaluate_methods(triples, analyses, lam_star, lam_idx, sh, methods=['shallow'])
                    m = res['shallow']['metrics']
                    rows.append({'shallow': sh, 'macro_f1': m['macro_f1'],
                                 'final_hit': m['final_hit'], 'mean_cost': m['mean_cost']})
    best = max(rows, key=lambda r: (r['macro_f1'], r['final_hit'], -r['mean_cost']))
    return best['shallow'], rows


def grid_check(triples, lam_star, z_counts=(41, 81), limit=64):
    """Refinement check: does doubling the measurement integration grid change choices?"""
    idx = min(len(triples), limit)
    agree = 0
    diffs = []
    for i in range(idx):
        tr = triples[i]
        space = B.StateSpace(tr['m'], tr['mu'], tr['e0'], tr['L0'], DELTA_GRID)
        tables = B.LossTables(space, HIT)
        p1 = space.posterior_first(tr['y1'])
        picks = []
        vals = []
        for zc in z_counts:
            sc = B.probe_scores(space, tables, p1, [lam_star], z_count=zc)
            p = max(PROBE_NAMES, key=lambda q: sc[q]['value_ctrl'][0])
            picks.append(p)
            vals.append(float(sc[p]['value_ctrl'][0]))
        agree += int(picks[0] == picks[1])
        diffs.append(abs(vals[0] - vals[1]))
    return {'n_checked': idx, 'z_grids': list(z_counts),
            'choice_agreement': agree / max(idx, 1),
            'mean_abs_value_diff': float(np.mean(diffs)),
            'max_abs_value_diff': float(np.max(diffs))}


def bootstrap_macro_f1(per_triple_a, per_triple_b, n_boot=5000, seed=85108):
    """Paired bootstrap over triples for the macro F1 difference A - B."""
    n = len(per_triple_a)

    def counts(recs):
        tp = np.zeros((n, 3))
        fp = np.zeros((n, 3))
        fn = np.zeros((n, 3))
        for i, rec in enumerate(recs):
            for ci, o in enumerate(rec['per_cause']):
                true = CAUSES.index(o['cause'])
                pred = -1 if o['undecided'] else o['pred']
                if pred == true:
                    tp[i, true] += 1
                else:
                    fn[i, true] += 1
                    if pred >= 0:
                        fp[i, pred] += 1
        return tp, fp, fn

    ta, fa, na = counts(per_triple_a)
    tb, fb, nb = counts(per_triple_b)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    idx = rng.integers(0, n, size=(n_boot, n))

    def macro(tp, fp, fn):
        TP = tp[idx].sum(1)
        FP = fp[idx].sum(1)
        FN = fn[idx].sum(1)
        P = np.where(TP + FP > 0, TP / np.maximum(TP + FP, 1e-12), 0.0)
        R = np.where(TP + FN > 0, TP / np.maximum(TP + FN, 1e-12), 0.0)
        F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0.0)
        return F.mean(axis=1)

    diff = macro(ta, fa, na) - macro(tb, fb, nb)
    return {'diff': float(np.mean(diff)), 'lo': float(np.percentile(diff, 2.5)),
            'hi': float(np.percentile(diff, 97.5))}


def _write_diagnosis(R, triples, analyses, res, out, tag):
    suffix = '' if tag == 'dev' else '_' + tag
    probe_rows, score_rows = [], []
    for i, tr in enumerate(triples):
        rec = res['proposed']['records'][i]
        probe_rows.append({
            'triple': i, 'm': tr['m'], 'mu': tr['mu'], 'e0': tr['e0'], 'L0': tr['L0'],
            'y1': tr['y1'], 'chosen_probe': rec['probe'],
            'predicted_cause': rec['per_cause'][0]['pred'],
            'undecided': [c['undecided'] for c in rec['per_cause']],
            'posterior': [c['p'] for c in rec['per_cause']],
            'expected_reading': {p: {'W': [float(v) for v in analyses[i]['space'].means[p][0]],
                                     'S': [float(v) for v in analyses[i]['space'].means[p][1]],
                                     'O': [float(v) for v in analyses[i]['space'].means[p][2]]}
                                 for p in FIXED_PROBES},
            'score_table': {p: {'cost': float(analyses[i]['scores'][p]['cost']),
                                'value_ctrl': [float(v) for v in analyses[i]['scores'][p]['value_ctrl']],
                                'value_multi': float(analyses[i]['scores'][p]['value_multi']),
                                'value_single': float(analyses[i]['scores'][p]['value_single']),
                                'mi': float(analyses[i]['scores'][p]['mi']),
                                'sep': float(analyses[i]['scores'][p]['sep'])}
                           for p in PROBE_NAMES},
        })
        for ci, cause in enumerate(CAUSES):
            score_rows.append({
                'triple': i, 'true_cause': cause, 'delta': tr['delta'],
                'counterfactual_readings': {p: tr['readings'][cause][p] for p in PROBE_NAMES},
                'verification': tr['hold'],
                'outcome': rec['per_cause'][ci],
                'all_probe_outcomes': {
                    p: {'p': [float(x) for x in analyses[i]['outcomes'][(p, cause)]['ph']],
                        'pred': analyses[i]['outcomes'][(p, cause)]['pred'],
                        'rule_by_lam': {str(k): RULES[v] for k, v in
                                        analyses[i]['outcomes'][(p, cause)]['rule_by_lam'].items()},
                        'old': analyses[i]['outcomes'][(p, cause)]['old'],
                        'verif': analyses[i]['outcomes'][(p, cause)]['verif']}
                    for p in PROBE_NAMES},
            })
    IO.dump_jsonl(R / f'probes{suffix}.jsonl', probe_rows)
    IO.dump_jsonl(R / f'scoring{suffix}.jsonl', score_rows)
    IO.dump(R / f'diagnosis{suffix}.json', out)


def diagnose_split(seed, n, lam_star, shallow, methods=METHODS, write_dir=None, tag='', extra=None):
    triples = sample_triples(seed, n)
    analyses = [analyze_triple(tr) for tr in triples]
    lam_idx = LAMS.index(lam_star)
    # each split gets its own policy-random substream (no shared random draws across splits)
    res = evaluate_methods(triples, analyses, lam_star, lam_idx, shallow, methods=methods,
                           seed=int(seed) * 100 + 555)
    summary = {m: res[m]['metrics'] for m in methods}
    out = {'split': tag, 'seed': int(seed), 'n_triples': n, 'lam_star': lam_star,
           'shallow': shallow, 'methods': summary}
    if extra:
        out.update(extra)
    if write_dir is not None:
        _write_diagnosis(Path(write_dir), triples, analyses, res, out, tag)
    return out, triples, analyses, res


def cost_sensitivity(triples, analyses, lam_star, lam_idx, shallow, scales=None):
    """Re-evaluate proposed when all probe costs are multiplied by a scale."""
    scales = scales or CFG['design']['cost_sensitivity']
    rows = []
    base_choices = {}
    for scale in scales:
        choices, rules = [], []
        for i, tr in enumerate(triples):
            scores = analyses[i]['scores']
            adj = {}
            for p in PROBE_NAMES:
                s = scores[p]
                c = s['cost']
                adj[p] = dict(s)
                adj[p]['value_ctrl'] = np.asarray(s['value_ctrl']) + c * (1.0 - scale)
                adj[p]['value_multi'] = s['value_multi'] + c * (1.0 - scale)
                adj[p]['value_single'] = s['value_single'] + c * (1.0 - scale)
            probe = max(PROBE_NAMES, key=lambda q: adj[q]['value_ctrl'][lam_idx])
            choices.append(probe)
            base_choices[i] = probe
            rule_map = {}
            for cause in CAUSES:
                o = analyses[i]['outcomes'][(probe, cause)]
                rule_map[cause] = RULES[o['rule_by_lam'][LAMS[lam_idx]]]
            rules.append(rule_map)
        m, _ = run_choices(triples, analyses, choices, rules)
        rows.append({'cost_scale': float(scale), 'macro_f1': m['macro_f1'],
                     'final_hit': m['final_hit'], 'probe_rate': m['probe_rate'],
                     'move_count': m['move_count'], 'calibration_count': m['calibration_count'],
                     'mean_move_distance': m['mean_move_distance'],
                     'mean_impulse': m['mean_impulse'], 'mean_cost': m['mean_cost']})
    return rows


def run_split(split, R, frozen=None):
    R = Path(R)
    if split == 'dev':
        lam, shallow = DEFAULT_LAM, dict(DEFAULT_SHALLOW)
        out, triples, analyses, res = diagnose_split(CFG['seeds']['controlled']['dev'],
                                                     CFG['counts']['controlled']['dev'],
                                                     lam, shallow, write_dir=R, tag='dev')
        return {'summary': out, 'lam_star': lam, 'shallow': shallow}
    if split == 'tune':
        seed = CFG['seeds']['controlled']['tune']
        n = CFG['counts']['controlled']['tune']
        triples = sample_triples(seed, n)
        analyses = [analyze_triple(tr) for tr in triples]
        lam_star, lam_rows = tune_lam(triples, analyses)
        lam_idx = LAMS.index(lam_star)
        shallow_star, shallow_rows = tune_shallow(triples, analyses, lam_star, lam_idx)
        gcheck = grid_check(triples, lam_star)
        res = evaluate_methods(triples, analyses, lam_star, lam_idx, shallow_star, methods=METHODS)
        summary = {m: res[m]['metrics'] for m in METHODS}
        cost_rows = cost_sensitivity(triples, analyses, lam_star, lam_idx, shallow_star)
        out = {'split': 'tune', 'seed': int(seed), 'n_triples': n, 'lam_star': lam_star,
               'shallow': shallow_star, 'methods': summary,
               'lam_tuning': lam_rows, 'shallow_tuning': shallow_rows,
               'grid_check': gcheck, 'cost_sensitivity': cost_rows}
        _write_diagnosis(R, triples, analyses, res, out, 'tune')
        return {'summary': out, 'lam_star': lam_star, 'shallow': shallow_star}
    if split == 'formal':
        if frozen is None:
            frozen = IO.read_json(R / 'frozen.json')
        lam_star = float(frozen['design']['lam_star'])
        shallow = frozen['design']['shallow']
        seed = CFG['seeds']['controlled']['formal']
        n = CFG['counts']['controlled']['formal']
        out, triples, analyses, res = diagnose_split(
            seed, n, lam_star, shallow, write_dir=R, tag='formal',
            extra={'grid_check': frozen['design'].get('grid_check'),
                   'frozen_lam': lam_star, 'frozen_shallow': shallow})
        return {'summary': out, 'lam_star': lam_star, 'shallow': shallow}
    raise ValueError(split)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', required=True, choices=['dev', 'tune', 'formal'])
    args = ap.parse_args()
    R = Path(args.run)
    res = run_split(args.split, R)
    out = res['summary']
    print('design', args.split, 'written to', R, 'lam', res['lam_star'], 'shallow', res['shallow'])
    for m in METHODS:
        mm = out['methods'][m]
        print('  %-12s macroF1=%.3f hit=%.3f oldhit=%.3f harmed=%.3f errW=%.3f undec=%.2f cost=%.4f' % (
            m, mm['macro_f1'], mm['final_hit'], mm['old_hit'], mm['harmed_rate'],
            mm['error_write_rate'], mm['undecided_rate'], mm['mean_cost']))
