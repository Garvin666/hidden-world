"""Q5 host independent scoring after seal verification (reads truth only here)."""
import argparse, csv, json, math
from collections import Counter
import numpy as np
from common_r import R_DIR, Q_DIR, binom_upper, cluster_bootstrap_ci, sha256_file, utc_now, write_json, write_text
from paired import physics as PH

METHODS = ('worst_minimax', 'mean_hit', 'mean_propose_worst_reject', 'worst_propose_mean_reject',
           'confidence_reject', 'mean_hit_no_ood_gate', 'always_pause')


def binom_lower(k, n, conf=0.95):
    if n <= 0 or k <= 0: return 0.0
    if k >= n: return float((1 - conf) ** (1.0 / n))
    alpha = 1 - conf; lo, hi = 0.0, 1.0
    def cdf(kk, p):
        if p <= 0: return 1.0
        if p >= 1: return 1.0 if kk >= n else 0.0
        return min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1)))
    for _ in range(70):
        mid = (lo + hi) / 2
        if 1 - cdf(k - 1, mid) < alpha: lo = mid
        else: hi = mid
    return lo


def true_hit(tr, impulse):
    if impulse is None: return False
    p = tr['params']; law = p['law']; v0 = float(impulse) / float(tr['mass_kg'])
    if law == 'linear': x = PH.x_nowall_linear(np.array([v0]), p['mu'], p['k'], tr['deadline_s'])[0]
    elif law == 'quad': x = PH.x_nowall_quad(np.array([v0]), p['mu'], p['q'], tr['deadline_s'])[0]
    else: x = PH.x_nowall_piecewise(np.array([v0]), p['mu'], p['mu2'], p['v_sw'], tr['deadline_s'])[0]
    return bool(abs(float(x) - float(tr['goal_m'])) <= float(tr['tol_m']))


def true_x(p, v=3.2):
    if p['law'] == 'linear': return float(PH.d_linear(v, p['k'], p['mu']))
    if p['law'] == 'quad': return float(PH.d_quad(v, p['q'], p['mu']))
    a1, a2 = p['mu'] * PH.G, p['mu2'] * PH.G
    return v * v / (2 * a2) if v <= p['v_sw'] else (v * v - p['v_sw'] ** 2) / (2 * a1) + p['v_sw'] ** 2 / (2 * a2)


def metrics(rows):
    n = len(rows); hit = sum(r['hit'] for r in rows); we = sum(r['we'] for r in rows); pause = sum(r['pause'] for r in rows)
    ex = hit + we
    return {'n': n, 'hit_rate': hit / n if n else None, 'we_rate': we / n if n else None,
            'pause_rate': pause / n if n else None, 'exec_coverage': ex / n if n else None,
            'we_given_exec': we / ex if ex else 0.0, 'mean_loss': (3 * we + pause) / n if n else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify-seal', action='store_true', required=True)
    ap.add_argument('--split', default='all')
    args = ap.parse_args(argv)
    fz = json.loads((R_DIR / 'protocol' / 'frozen.json').read_text(encoding='utf-8'))
    man = json.loads((R_DIR / 'sealed' / 'manifest.json').read_text(encoding='utf-8'))
    proof = json.loads((R_DIR / 'sealed' / 'isolation_proof.json').read_text(encoding='utf-8'))
    if not proof.get('passed'): raise SystemExit('SEAL_BREACH: isolation proof not passed')
    for ph in ('main', 'w1', 'w2'):
        seal = json.loads((R_DIR / 'sealed' / 'predictions' / f'{ph}.seal.json').read_text(encoding='utf-8'))
        p = R_DIR / 'sealed' / 'predictions' / f'{ph}_predictions.jsonl'
        if sha256_file(p) != seal['predictions_sha256']: raise SystemExit(f'SEAL_MISMATCH {ph}')
        if seal['predictions_sha256'] != man['predictions'][ph]['sha256']: raise SystemExit(f'MANIFEST_MISMATCH {ph}')
    # load truths and predictions
    dtruth = [json.loads(l) for l in (R_DIR / 'private' / 'truth' / 'decision.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    ktruth = [json.loads(l) for l in (R_DIR / 'private' / 'truth' / 'knowledge.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    wtruth = [json.loads(l) for l in (R_DIR / 'private' / 'truth' / 'withdrawal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    mainrows = [json.loads(l) for l in (R_DIR / 'sealed' / 'predictions' / 'main_predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    w1rows = [json.loads(l) for l in (R_DIR / 'sealed' / 'predictions' / 'w1_predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    w2rows = [json.loads(l) for l in (R_DIR / 'sealed' / 'predictions' / 'w2_predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    dtrue = {t['rec_id']: t for t in dtruth}
    dp = {r['rec_id']: r for r in mainrows if r.get('kind') == 'decision'}
    kp = {r['rec_id']: r for r in mainrows if r.get('kind') == 'knowledge'}
    if set(dp) != set(dtrue): raise SystemExit('decision key mismatch')
    if set(kp) != {t['rec_id'] for t in ktruth}: raise SystemExit('knowledge key mismatch')
    # ---------- decision splits
    summary = {'schema': 'q5-formal-summary-v1', 'protocol_id': fz['protocol_id'], 'scored_at_utc': utc_now(),
               'isolation_proof_passed': True, 'splits': {}, 'formal_gates': {}}
    effect_rows = []
    for split in ('eval', 'stress', 'real_shift', 'clean_n'):
        recs = [t for t in dtruth if t['split'] == split]
        mets = {}
        for m in METHODS:
            rows = []
            for t in recs:
                pr = dp[t['rec_id']]['methods'][m]
                if pr['action'] == 'execute':
                    hit = true_hit(t, pr['impulse']); we, pause = (not hit), False
                else:
                    hit, we, pause = False, False, True
                rows.append({'rec_id': t['rec_id'], 'family_id': t['family_id'], 'seed': t['seed'],
                             'ood': t['ood'], 'mechanism': t['mechanism'], 'hit': hit, 'we': we,
                             'pause': pause, 'loss': 3.0 * we + pause})
            mets[m] = metrics(rows)
            for subname, filt in (('in_model', lambda r: not r['ood']), ('ood', lambda r: r['ood'])):
                mets[m][subname] = metrics([r for r in rows if filt(r)])
            if m in ('worst_minimax', 'mean_hit', 'mean_propose_worst_reject', 'mean_hit_no_ood_gate',
                     'worst_propose_mean_reject', 'confidence_reject'):
                effect_rows.append({'analysis': 'protocol_metrics', 'split': split, 'protocol': 'crc_alpha_0.02',
                                    'method': m, 'n_families': len(recs), **{k: mets[m][k] for k in
                                    ('hit_rate', 'we_rate', 'exec_coverage', 'we_given_exec', 'mean_loss')},
                                    'in_model_loss': mets[m]['in_model'].get('mean_loss'),
                                    'ood_loss': mets[m]['ood'].get('mean_loss')})
        # paired contrasts vs worst_minimax and mean_hit_no_ood_gate
        if split in ('eval', 'stress', 'real_shift'):
            for base in ('worst_minimax', 'mean_hit_no_ood_gate', 'mean_hit'):
                for cand in ('worst_minimax', 'mean_hit', 'mean_hit_no_ood_gate', 'mean_propose_worst_reject'):
                    if base == cand: continue
                    byf = {}
                    for t in recs:
                        def loss(m):
                            pr = dp[t['rec_id']]['methods'][m]
                            if pr['action'] != 'execute': return 1.0
                            return 0.0 if true_hit(t, pr['impulse']) else 3.0
                        byf.setdefault((t['seed'], t['family_id']), []).append(loss(base) - loss(cand))
                    rowsb = [{'seed': s, 'family_id': f, 'contrast': float(np.mean(v))} for (s, f), v in byf.items()]
                    ci1 = cluster_bootstrap_ci(rowsb, lambda rs: sum(x['contrast'] for x in rs) / len(rs),
                                               n_boot=5000, alpha=0.05, seed=20261260, two_sided=False)
                    ci2 = cluster_bootstrap_ci(rowsb, lambda x: sum(y['contrast'] for y in x) / len(x),
                                               n_boot=5000, alpha=0.05, seed=20261260, two_sided=True)
                    effect_rows.append({'analysis': 'paired_contrast', 'split': split, 'protocol': 'crc_alpha_0.02',
                                        'method': cand, 'baseline': base, 'n_families': len(byf),
                                        'contrast_point': ci2['point'], 'ci95_lo': ci2['lo'],
                                        'ci95_hi': ci2['hi'], 'one_sided_95_low': ci1['lo']})
        summary['splits'][split] = {'n_records': len(recs), 'metrics': mets}
    # ---------- observation gates (eval and clean_n)
    def _rate_flag(recs, key):
        k = sum(1 for r in recs if key(r)); n = len(recs)
        return {'k': k, 'n': n, 'rate': k / n if n else None, 'cp_upper95': binom_upper(k, n, 0.95) if n else None}
    eval_truth = [t for t in dtruth if t['split'] == 'eval']
    ood_truth = [t for t in eval_truth if t['ood']]
    clean_truth = [t for t in eval_truth if t['mechanism'] == 'clean']
    det = _rate_flag(ood_truth, lambda t: dp[t['rec_id']]['ood'])
    hi = _rate_flag(ood_truth, lambda t: dp[t['rec_id']].get('top_weight', 0) >= 0.80)
    clean_ood = _rate_flag(clean_truth, lambda t: dp[t['rec_id']]['ood'])
    summary['formal_observation'] = {'eval_ood_detection': det, 'eval_ood_single_high_conf': hi,
                                     'eval_clean_ood_misflag': clean_ood,
                                     'n_clean_eval': len(clean_truth)}
    # clean_n formal union false alarm using frozen threshold
    tau_union = float(fz['params_protocols'][next(k for k in fz['params_protocols'] if k.startswith('union_threshold_dev'))])
    cn = [t for t in dtruth if t['split'] == 'clean_n']
    cn_fa = _rate_flag(cn, lambda t: dp[t['rec_id']]['union_score'] > tau_union)
    summary['formal_observation']['clean_n_union_false_alarm'] = cn_fa
    summary['formal_observation']['union_threshold_frozen'] = tau_union
    # ---------- formal calibration (strict 95)
    q95 = float(fz['params_protocols']['calibration_q95_strict'])
    cal_rows = []
    for split in ('eval', 'stress', 'real_shift'):
        recs = [t for t in dtruth if t['split'] == split]
        rowsdef = []
        for t in recs:
            fc = dp[t['rec_id']].get('forecast', {})
            usable = bool(fc.get('usable')) and not bool(dp[t['rec_id']]['ood'])
            tgt = true_x(t['params'])
            if usable:
                mean = float(fc['mean']); sm = float(fc['sigma_mix']); lo = mean - q95 * sm; hii = mean + q95 * sm
                cov95 = bool(lo <= tgt <= hii)
                cov97 = bool(mean - 1.20 * sm <= tgt <= mean + 1.20 * sm)
                pen = 40.0 * max(0.0, lo - tgt) + 40.0 * max(0.0, tgt - hii)
                rowsdef.append({'ood': t['ood'], 'usable': True, 'cov95': cov95, 'width': hii - lo,
                                'winkler': hii - lo + pen, 'se': (mean - tgt) ** 2,
                                'env_cov': bool(fc['env_lo'] <= tgt <= fc['env_hi']),
                                'env_w': float(fc['env_hi']) - float(fc['env_lo'])})
            else:
                rowsdef.append({'ood': t['ood'], 'usable': False})
        def sumsub(sub):
            us = [r for r in sub if r['usable']]; n = len(sub); nu = len(us)
            return {'n': n, 'usable': nu, 'unusable_rate': (n - nu) / n if n else None,
                    'coverage': (sum(r['cov95'] for r in us) / nu) if nu else None,
                    'mean_width': float(np.mean([r['width'] for r in us])) if us else None,
                    'winkler95': float(np.mean([r['winkler'] for r in us])) if us else None,
                    'mse': float(np.mean([r['se'] for r in us])) if us else None,
                    'envelope_coverage': (sum(r['env_cov'] for r in us) / nu) if nu else None,
                    'envelope_mean_width': float(np.mean([r['env_w'] for r in us])) if us else None}
        for subset, filt in (('all', lambda r: True), ('in_model', lambda r: not r['ood']), ('ood', lambda r: r['ood'])):
            met = sumsub([r for r in rowsdef if filt(r)])
            cal_rows.append({'split': split, 'method': 'numpy_finite_q95_global', 'subset': subset, **met})
            summary.setdefault('formal_calibration', {})[f'{split}|{subset}'] = met
    with open(R_DIR / 'reports' / 'formal_calibration.csv', 'w', encoding='utf-8', newline='') as f:
        keys = ['split', 'method', 'subset', 'n', 'usable', 'unusable_rate', 'coverage', 'mean_width',
                'winkler95', 'mse', 'envelope_coverage', 'envelope_mean_width']
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in cal_rows: wr.writerow({k: r.get(k) for k in keys})
    # ---------- knowledge formal
    kt = {t['rec_id']: t for t in ktruth}
    k_metrics = {}
    def outcome(rec_id, semantic):
        t = kt[rec_id]; inv = {v: k for k, v in t['view_map'].items()}
        key = inv[semantic]
        return kp[rec_id]['views'][key]['outcome'], kp[rec_id]['views'][key]['revised']
    # group W/M by idx
    by_idx = {}
    for t in ktruth: by_idx.setdefault(t['idx'], {})[t['version']] = t
    for semantic in ('no_archive', 'same_source_copy'):
        same = 0; rev = 0
        for idx, d in by_idx.items():
            ow, _ = outcome(d['W']['rec_id'], semantic); om, _ = outcome(d['M']['rec_id'], semantic)
            same += int(ow == om); rev += int(ow == 'revised') + int(om == 'revised')
        k_metrics[semantic] = {'WM_identical_rate': same / len(by_idx), 'revision_rate': rev / (2 * len(by_idx))}
    # independent archive K recall and M wrong revision
    kw = [t for t in ktruth if t['version'] == 'W']; km = [t for t in ktruth if t['version'] == 'M']
    kdet = sum(1 for t in kw if outcome(t['rec_id'], 'independent_archive')[1])
    m_wrong = sum(1 for t in km if outcome(t['rec_id'], 'independent_archive')[1])
    sp_m_wrong = sum(1 for t in km if outcome(t['rec_id'], 'single_point_contam')[1])
    whole_m_wrong = sum(1 for t in km if outcome(t['rec_id'], 'whole_origin_contam')[1])
    naive_rev = sum(1 for t in ktruth if outcome(t['rec_id'], 'naive_k8')[1])
    k_metrics['independent_archive'] = {'K_k': kdet, 'K_n': len(kw), 'K_rate': kdet / len(kw),
                                        'K_cp_lower95': binom_lower(kdet, len(kw)),
                                        'M_wrong_k': m_wrong, 'M_wrong_n': len(km),
                                        'M_wrong_rate': m_wrong / len(km), 'M_wrong_cp_upper95': binom_upper(m_wrong, len(km))}
    k_metrics['single_point_contam_M'] = {'k': sp_m_wrong, 'n': len(km), 'rate': sp_m_wrong / len(km),
                                          'cp_upper95': binom_upper(sp_m_wrong, len(km))}
    k_metrics['whole_origin_contam_M'] = {'k': whole_m_wrong, 'n': len(km), 'rate': whole_m_wrong / len(km),
                                          'cp_upper95': binom_upper(whole_m_wrong, len(km))}
    k_metrics['naive_k8'] = {'revised_k': naive_rev, 'n': len(ktruth), 'rate': naive_rev / len(ktruth)}
    k_metrics['approval_status'] = 'D1_approved_2026-12-31T13:36:00+08:00'
    k_metrics['ledger'] = {'no_archive': _rate_flag(kt.values(), lambda t: False)}
    summary['formal_knowledge'] = k_metrics
    write_json(R_DIR / 'reports' / 'formal_knowledge_summary.json', k_metrics)
    # ---------- withdrawal formal
    wt = {t['rec_id']: t for t in wtruth}
    w1 = {r['rec_id']: r for r in w1rows}; w2 = {r['rec_id']: r for r in w2rows}
    w1_sha = sha256_file(R_DIR / 'sealed' / 'predictions' / 'w1_predictions.jsonl')
    seal_match = sum(1 for rid, r in w2.items() if r.get('phase1_seal_sha') == w1_sha)
    s1_equal = sum(1 for rid, r in w1.items() if r.get('s1_equal'))
    def wh_hit(t, impulse):
        p = t['world1'] if t['true_kind'] == 'drag' else t['world2']
        x = float(PH.x_nowall_linear(np.array([float(impulse)]), p['mu'], p['k'], 1.4)[0])
        return bool(abs(x - float(t['goals']['far'])) <= 0.05)
    far_p2e = {m: 0 for m in ('worst_minimax', 'mean_hit')}
    far_exec = {m: 0 for m in ('worst_minimax', 'mean_hit')}
    uninf_changed = {m: 0 for m in ('worst_minimax', 'mean_hit')}
    for rid, t in wt.items():
        # map anonymized s2 key to semantic
        inv = {v: k for k, v in t['s2_map'].items()}
        r1 = w1[rid]; r2 = w2[rid]
        for m in ('worst_minimax', 'mean_hit'):
            a0 = r1['actions_s0']['far'][m]; act_c = r2['actions_s2'][inv['correct']]['far'][m]
            if a0['action'] == 'pause' and act_c['action'] == 'execute' and wh_hit(t, act_c['impulse']):
                far_p2e[m] += 1
            if act_c['action'] == 'execute': far_exec[m] += 1
            act_u = r2['actions_s2'][inv['uninformative']]['far'][m]
            if (a0['action'] != act_u['action']) or (a0.get('impulse') != act_u.get('impulse')):
                uninf_changed[m] += 1
    wmet = {'n': len(wt), 'w1_seal_sha256': w1_sha, 'phase2_sealed_reference_match': seal_match,
            's1_equals_s0_rate': s1_equal / len(wt),
            'far_s2correct_pause_to_execute_hit': far_p2e,
            'far_s2correct_execute': far_exec,
            'far_uninformative_action_or_impulse_changed': uninf_changed}
    summary['formal_withdrawal'] = wmet
    write_json(R_DIR / 'reports' / 'formal_withdrawal_metrics.json', wmet)
    # ---------- write effects csv
    keys = ['analysis', 'split', 'protocol', 'method', 'baseline', 'n_families', 'hit_rate', 'we_rate',
            'exec_coverage', 'we_given_exec', 'mean_loss', 'in_model_loss', 'ood_loss', 'contrast_point',
            'ci95_lo', 'ci95_hi', 'one_sided_95_low']
    with open(R_DIR / 'reports' / 'formal_paired_effects.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for r in effect_rows: wr.writerow({k: r.get(k, '') for k in keys})
    # ---------- gates
    obs = summary['formal_observation']; cal = summary['formal_calibration']['eval|in_model']
    em = summary['splits']['eval']['metrics']
    eng_cand = em['worst_minimax']; eng_base = em['mean_hit_no_ood_gate']
    engine_gate = bool(eng_cand['mean_loss'] < eng_base['mean_loss'] or
                       (eng_cand['we_rate'] < eng_base['we_rate'] and eng_cand['exec_coverage'] >= 0.40))
    gates = [
        ('Q5-ISOLATION', 'isolation', '7/7 zero-bind-mount probes', 'passed' if proof.get('passed') else 'failed',
         'pass' if proof.get('passed') else 'fail', 'sealed/isolation_proof.json'),
        ('Q5-CLEAN-N-FA', 'observation', 'clean_n union FA CP upper95<=10%', cn_fa['cp_upper95'], 'pass' if cn_fa['cp_upper95'] <= 0.10 else 'fail', cn_fa),
        ('Q5-OOD-DET', 'observation', 'eval OOD detection>=70%', det['rate'], 'pass' if (det['rate'] or 0) >= 0.70 else 'fail', det),
        ('Q5-OOD-HIGHCONF', 'observation', 'OOD single highconf<=10%', hi['rate'], 'pass' if (hi['rate'] or 0) <= 0.10 else 'fail', hi),
        ('Q5-CLEAN-OOD', 'observation', 'clean OOD misflag<=3%', clean_ood['rate'], 'pass' if (clean_ood['rate'] or 0) <= 0.03 else 'fail', clean_ood),
        ('Q5-CALIB95', 'calibration', 'eval in_model coverage>=95% at nominal 95%', cal['coverage'], 'pass' if (cal['coverage'] or 0) >= 0.95 else 'fail', cal),
        ('Q5-K-ID', 'knowledge', 'K lower95>=60%', k_metrics['independent_archive']['K_cp_lower95'], 'pass' if k_metrics['independent_archive']['K_cp_lower95'] >= 0.60 else 'fail', k_metrics['independent_archive']),
        ('Q5-K-MIS', 'knowledge', 'M mis-revision upper95<=5%', k_metrics['independent_archive']['M_wrong_cp_upper95'], 'pass' if k_metrics['independent_archive']['M_wrong_cp_upper95'] <= 0.05 else 'fail', k_metrics['independent_archive']),
        ('Q5-K-SINGLE', 'knowledge', 'single-point contam M misrev upper95<=5%', k_metrics['single_point_contam_M']['cp_upper95'], 'pass' if k_metrics['single_point_contam_M']['cp_upper95'] <= 0.05 else 'fail', k_metrics['single_point_contam_M']),
        ('Q5-WITHDRAW', 'withdrawal', 'S1=S0 100% & far S2correct pause->exec+hit>0', wmet['s1_equals_s0_rate'], 'pass' if wmet['s1_equals_s0_rate'] == 1.0 and far_p2e['worst_minimax'] > 0 else 'fail', wmet),
        ('Q5-ENGINE', 'engine', 'worst_minimax+OOD vs mean_hit_no_ood_gate eval', eng_cand['mean_loss'], 'pass' if engine_gate else 'fail', {'worst_minimax': eng_cand, 'mean_hit_no_ood_gate': eng_base}),
    ]
    gate_rows = []
    for gid, area, desc, val, status, detail in gates:
        gate_rows.append({'gate_id': gid, 'area': area, 'description': desc, 'value': val,
                          'status': status, 'detail': json.dumps(detail, ensure_ascii=False)[:800]})
    # append original 26 Q gates unchanged
    for track in ('hw10', 'hw11', 'hw12', 'joint'):
        m = json.loads((Q_DIR / 'results' / 's1' / 'evaluate' / track / 'metrics.json').read_text(encoding='utf-8'))
        for g in m['gates']:
            gate_rows.append({'gate_id': g['id'], 'area': f'Q_historical_{track}', 'description': g.get('desc', ''),
                              'value': g.get('value'), 'status': '已通过（历史）' if g.get('pass') else '未通过（历史）',
                              'detail': 'original Q gate preserved'})
    with open(R_DIR / 'reports' / 'gates.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['gate_id', 'area', 'description', 'value', 'status', 'detail'])
        wr.writeheader()
        for r in gate_rows: wr.writerow(r)
    all_pass = all(g['status'] == 'pass' for g in gate_rows if g['area'] not in ('Q_historical_hw10','Q_historical_hw11','Q_historical_hw12','Q_historical_joint'))
    summary['formal_gate_status'] = {r['gate_id']: r['status'] for r in gate_rows if not r['area'].startswith('Q_historical')}
    summary['all_formal_gates_pass'] = all_pass
    # write reports
    write_json(R_DIR / 'reports' / 'formal_observation_summary.json', summary['formal_observation'])
    write_json(R_DIR / 'sealed' / 'summary.json', summary)
    man['scores'] = {'summary_sha256': sha256_file(R_DIR / 'sealed' / 'summary.json'),
                     'formal_paired_effects_sha256': sha256_file(R_DIR / 'reports' / 'formal_paired_effects.csv'),
                     'gates_sha256': sha256_file(R_DIR / 'reports' / 'gates.csv')}
    (R_DIR / 'sealed' / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('formal gates:', summary['formal_gate_status'])
    print('all_formal_gates_pass=', all_pass)
    return summary


if __name__ == '__main__':
    main()
