"""Q4/03 gates: keep 26 original Q historical gates unchanged + separate Q4 dev rows and rule approval."""
import csv
import json

from common_r import Q_DIR, R_DIR


def _orig():
    rows = []
    for track in ('hw10', 'hw11', 'hw12', 'joint'):
        m = json.loads((Q_DIR / 'results' / 's1' / 'evaluate' / track / 'metrics.json').read_text(encoding='utf-8'))
        for g in m['gates']:
            desc = g.get('desc', '')
            up = 'upper bound' in desc
            lo = 'lower bound' in desc
            if up and 'upper' in g: bt, bv = 'one_sided_upper', g['upper']
            elif up and 'hi' in g: bt, bv = 'one_sided_upper', g['hi']
            elif lo and 'lower' in g: bt, bv = 'one_sided_lower', g['lower']
            elif lo and 'lo' in g: bt, bv = 'one_sided_lower', g['lo']
            else: bt, bv = 'structural/value_only', g.get('value')
            rows.append({'gate_id': g['id'], 'track': track, 'data_version': 'Q_historical_holdout_13xxx',
                         'direction': desc, 'point_estimate': json.dumps(g.get('value'), ensure_ascii=False),
                         'bound_type': bt, 'bound_value': '' if bv is None else bv,
                         'denominator': g.get('n', g.get('n_pairs', g.get('n_l6', ''))),
                         'failures': '', 'status': '已通过' if g.get('pass') else '未通过',
                         'rule_approval_status': 'historical_archived',
                         'source': f'Q/results/s1/evaluate/{track}/metrics.json#gates',
                         'note': 'original Q gate unchanged; historical, not Q4 blind verification'})
    return rows


def _load_json(name):
    p = R_DIR / 'reports' / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def _load_csv(name):
    p = R_DIR / 'reports' / name
    return list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []


def _row(gid, track, ver, direction, point, bt, bv, n, fail, status, src, note='', approval='n/a'):
    return {'gate_id': gid, 'track': track, 'data_version': ver, 'direction': direction,
            'point_estimate': point, 'bound_type': bt, 'bound_value': bv, 'denominator': n,
            'failures': fail, 'status': status, 'rule_approval_status': approval,
            'source': src, 'note': note}


def _new():
    rows = []
    obs = _load_json('observation_summary.json')
    if obs:
        law = obs['dev_suspect_law']; ood = obs['dev_out_of_model']; hi = obs['ood_single_high_conf']
        rows.append(_row('Q4-CLEAN-SUSPECT-LAW', 'q4_observation', 'Q4_dev_withheld',
                         'clean suspect_law < 5%', law['clean']['rate'], '', '', law['clean']['n'],
                         law['clean']['k'], '已通过' if law['clean']['rate'] < 0.05 else '未通过',
                         'reports/observation_summary.json', 'nested zero-effect guard'))
        rows.append(_row('Q4-SENSOR-SUSPECT-LAW', 'q4_observation', 'Q4_dev_withheld',
                         'pure sensor suspect_law < 5%', law['sensor']['rate'], '', '', law['sensor']['n'],
                         law['sensor']['k'], '已通过' if law['sensor']['rate'] < 0.05 else '未通过',
                         'reports/observation_summary.json'))
        rows.append(_row('Q4-OOD-DETECTION', 'q4_observation', 'Q4_dev_withheld',
                         'OOD detection >= 70%', ood['ood']['rate'], '', '', ood['ood']['n'],
                         ood['ood']['n'] - ood['ood']['k'],
                         '已通过' if ood['ood']['rate'] >= 0.70 else '未通过',
                         'reports/observation_summary.json', 'multi-signal chi2/curvature/trend'))
        rows.append(_row('Q4-OOD-SINGLE-HIGHCONF', 'q4_observation', 'Q4_dev_withheld',
                         'OOD single high-confidence (>=0.80) <= 10%', hi['rate'], '', '',
                         hi['n_ood'], hi['k_high'], '已通过' if hi['rate'] <= 0.10 else '未通过',
                         'reports/observation_summary.json'))
        cood = ood['clean']
        rows.append(_row('Q4-CLEAN-OOD-FLAG', 'q4_observation', 'Q4_dev_withheld',
                         'clean OOD misflag <= 3%', cood['rate'], '', '', cood['n'], cood['k'],
                         '已通过' if cood['rate'] <= 0.03 else '未通过',
                         'reports/observation_summary.json'))
        ncp = obs['dev_clean_union']
        rows.append(_row('Q4-N-UNION-FA', 'q4_observation', 'Q4_dev_withheld',
                         'N joint union false alarm CP upper95 <= 10% on clean dev', ncp['rate'],
                         'one_sided_upper95', ncp['cp_upper95'], ncp['n'], ncp['k'],
                         '已通过' if ncp['cp_upper95'] <= 0.10 else '未通过',
                         'reports/observation_summary.json#dev_clean_union',
                         f"threshold={obs['union_threshold']:.4f} calibrated with seed WITHHELD n=250 finite-sample LTT/CP"))
    cal = _load_csv('calibration.csv')
    if cal:
        g = [r for r in cal if r['method'] == 'crepes_global' and r['subset'] == 'in_model']
        m = [r for r in cal if r['method'] == 'crepes_visible_mondrian' and r['subset'] == 'in_model']
        if g:
            cov = float(g[0]['coverage']); width = float(g[0]['mean_width'])
            ok = cov >= 0.95 and width < 0.59
            rows.append(_row('Q4-HW12-CREPES-COVERAGE', 'q4_calibration', 'Q4_cal_withheld_dev_withheld',
                             'crepes global in-model coverage >= 95% and width < Q3 0.59-0.65', cov,
                             '', '', g[0]['usable'], '', '已通过' if ok else '未通过',
                             'reports/calibration.csv', f"mean_width={width:.4f}; unusable_rate={g[0]['unusable_rate']}"))
        if m:
            rows.append(_row('Q4-HW12-MONDRIAN-COVERAGE', 'q4_calibration', 'Q4_cal_withheld_dev_withheld',
                             'crepes visible Mondrian in-model coverage >= 95%', float(m[0]['coverage']),
                             '', '', m[0]['usable'], '',
                             '已通过' if float(m[0]['coverage']) >= 0.95 else '未通过',
                             'reports/calibration.csv', f"mean_width={m[0]['mean_width']}"))
    kn = _load_json('knowledge_summary.json')
    if kn:
        kd = kn['views']['independent_archive_K_identifiable_recall']
        mw = kn['views']['independent_archive_M_wrong_revision']
        st = kn['stress_contamination']
        rows.append(_row('Q4-K-INDEPENDENT-RECALL', 'q4_knowledge', 'Q4_dev_withheld',
                         'K identifiable recall on independent archive one-sided lower95 >=60%',
                         kd['rate'], 'one_sided_lower95', kd['cp_lower95'], kd['n'], kd['n'] - kd['k'],
                         '已通过（诊断，待负责人批准D1）' if kd['cp_lower95'] >= 0.60 else '未通过（诊断）',
                         'reports/knowledge_summary.json', 'rule approval pending; original Q K history preserved',
                         approval='diagnostic_only_pending_owner_approval'))
        rows.append(_row('Q4-K-MISREVISION-M', 'q4_knowledge', 'Q4_dev_withheld',
                         'M-group wrong revision upper95 <=5%', mw['rate'], 'one_sided_upper95',
                         mw['cp_upper95'], mw['n'], mw['k'],
                         '已通过（诊断，待批准）' if mw['cp_upper95'] <= 0.05 else '未通过（诊断）',
                         'reports/knowledge_summary.json', approval='diagnostic_only_pending_owner_approval'))
        rows.append(_row('Q4-K-STRESS-CONTAM', 'q4_knowledge', 'Q4_dev_withheld',
                         'contaminated archive wrong revision upper95 <=5%', st['rate'], 'one_sided_upper95',
                         st['cp_upper95'], st['n'], st['k'],
                         '已通过（诊断，待批准）' if st['cp_upper95'] <= 0.05 else '未通过（诊断）',
                         'reports/knowledge_summary.json', approval='diagnostic_only_pending_owner_approval'))
    ab = _load_json('abandon_decision.json')
    if ab:
        rows.append(_row('Q4-SOURCE-EFFECT-ENGINE', 'q4_source_effect', 'Q4_dev_select_withheld',
                         'candidate_source beats simple baseline on dev select mean loss (CRC 0.02)',
                         ab.get('candidate_loss'), '', '', 400, '',
                         '已通过（仅dev）' if not ab['abandon_source_effect_as_engine'] else '未通过（dev→执行放弃条件）',
                         'reports/abandon_decision.json',
                         f"candidate={ab.get('candidate_loss')} mean_hit={ab.get('mean_hit_loss')} worst={ab.get('worst_minimax_loss')}; locked={ab.get('locked_engine')}"))
    rows.append(_row('Q4-DOCKER-ISOLATION', 'q4_isolation', 'Q4_protocol',
                     'Docker container OS permission isolation proof passed',
                     '', '', '', '', '', '未执行', 'sealed/isolation_proof.json',
                     'docker daemon not running; D2 pending owner confirmation; formal seeds 181xx/182xx not run'))
    rows.append(_row('Q4-FORMAL-SEALED-EVAL', 'q4_formal', 'Q4_reserved_181xx_182xx',
                     'formal generate/predict/score/audit after isolation gate',
                     '', '', '', '', '', '未执行', 'protocol/prereg.json',
                     'blocked by isolation; dev seeds WITHHELD-WITHHELD consumed and never reusable'))
    rows.append(_row('Q4-DEV2-RECHECK', 'q4_plugin', 'Q4',
                     'Dev2 independent recheck record', '', '', '', '', '', '未验证',
                     'handoff/dev2/independent_recheck.md', 'self-check only; neural model not provided'))
    return rows


def main(argv=None):
    rows = _orig() + _new()
    cols = ['gate_id', 'track', 'data_version', 'direction', 'point_estimate', 'bound_type',
            'bound_value', 'denominator', 'failures', 'status', 'rule_approval_status', 'source', 'note']
    with open(R_DIR / 'reports' / 'gates.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader()
        for r in rows: wr.writerow({k: r.get(k, '') for k in cols})
    orig = [r for r in rows if r['track'] in ('hw10', 'hw11', 'hw12', 'joint')]
    print('gates total', len(rows), 'original', len(orig),
          'orig_pass', sum(1 for r in orig if r['status'] == '已通过'),
          'orig_fail', sum(1 for r in orig if r['status'] == '未通过'))


if __name__ == '__main__':
    main()
