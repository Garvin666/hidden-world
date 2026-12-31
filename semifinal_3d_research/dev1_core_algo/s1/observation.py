"""Q4/01 observation diagnostics: nested alarms, OOD multi-signal detection, joint N calibration
with finite-sample conformal/LTT threshold on clean calibration seed WITHHELD (n=250)."""
import csv
import json
import math

import numpy as np

from common_r import R_DIR, binom_upper, write_json
from paired import worlds as W
from decision import inference as INF

CAL_CLEAN_SEED = WITHHELD
CAL_CLEAN_N = 250
DEV_SEED = WITHHELD
DEV_N = 300


def _rec(seed, idx, force=None):
    w = W.make_world(seed, idx, force_mechanism=force)
    d = INF.fit_hypotheses(w['public']['evidence'])
    lab = d.get('labels', {}) if d.get('ok') else {}
    oc = lab.get('ood_checks', {})
    zmax = max([abs(z) for z in d['hypotheses'][int(np.argmin([h['bic'] for h in d['hypotheses']]))]['z_slide']] or [0.0]) if d.get('ok') else 0.0
    # continuous union alarm score
    w_law = float(lab.get('w_law', 0.0))
    pmin = min(float(oc.get('p_joint', 1.0)), float(oc.get('curv_p', 1.0)), float(oc.get('trend_p', 1.0)))
    pscore = -math.log10(max(pmin, 1e-12)) / 10.0
    zscore = zmax / 4.5
    score = max(w_law / 0.5, zscore, pscore)
    return {'seed': seed, 'index': idx, 'mechanism': w['truth']['mechanism'], 'ood': bool(w['truth']['ood']),
            'suspect_law': bool(lab.get('suspect_law', False)),
            'suspect_observation': bool(lab.get('suspect_observation', False)),
            'out_of_model': bool(d.get('out_of_model', False)),
            'raw_union': bool(lab.get('suspect_law') or lab.get('suspect_observation') or d.get('out_of_model')),
            'score': float(score), 'w_law': w_law, 'top_weight': float(max(d.get('weights', [0]))),
            'ood_checks': oc}


def _rate(rows, key):
    d = {}
    for grp, filt in (('clean', lambda r: r['mechanism'] == 'clean'),
                      ('sensor', lambda r: r['mechanism'] == 'sensor'),
                      ('all', lambda r: True), ('ood', lambda r: r['ood']),
                      ('in_model', lambda r: not r['ood'])):
        sub = [r for r in rows if filt(r)]
        k = sum(1 for r in sub if r.get(key))
        n = len(sub)
        d[grp] = {'k': k, 'n': n, 'rate': (k / n) if n else None,
                  'cp_upper95': binom_upper(k, n, 0.95) if n else None}
    return d


def main(argv=None):
    # calibration clean set
    cal_rows = [_rec(CAL_CLEAN_SEED, i, 'clean') for i in range(CAL_CLEAN_N)]
    dev_rows = [_rec(DEV_SEED, i) for i in range(DEV_N)]
    # finite-sample LTT/CP threshold: order statistic at ceil((n+1)*(1-alpha)) / n, alpha=0.025
    alpha = 0.025
    cal_scores = sorted(r['score'] for r in cal_rows)
    n = len(cal_scores)
    rank = min(n, int(math.ceil((n + 1) * (1 - alpha))))
    tau = float(cal_scores[rank - 1])
    cal_fp = sum(1 for r in cal_rows if r['score'] > tau) / n
    for split, rows in (('cal_clean', cal_rows), ('dev', dev_rows)):
        for r in rows:
            r['union_cal'] = bool(r['score'] > tau)
    summary = {'schema': 'q4-observation-v1', 'cal_clean_seed': CAL_CLEAN_SEED, 'cal_clean_n': CAL_CLEAN_N,
               'dev_seed': DEV_SEED, 'dev_n': DEV_N,
               'threshold_rule': f'LTT/CP finite-sample upper order statistic ceil((n+1)*(1-{alpha}))/n on clean calibration union score',
               'union_threshold': tau, 'cal_clean_false_alarm': cal_fp,
               'dev_clean_union': _rate(dev_rows, 'union_cal')['clean'],
               'dev_suspect_law': _rate(dev_rows, 'suspect_law'),
               'dev_out_of_model': _rate(dev_rows, 'out_of_model'),
               'dev_raw_union': _rate(dev_rows, 'raw_union'),
               'ood_single_high_conf': {
                   'n_ood': sum(1 for r in dev_rows if r['ood']),
                   'k_high': sum(1 for r in dev_rows if r['ood'] and r['top_weight'] >= 0.80),
                   'rate': (sum(1 for r in dev_rows if r['ood'] and r['top_weight'] >= 0.80) /
                            max(1, sum(1 for r in dev_rows if r['ood'])))},
               'by_mechanism': {}}
    for mech in sorted({r['mechanism'] for r in dev_rows}):
        sub = [r for r in dev_rows if r['mechanism'] == mech]
        summary['by_mechanism'][mech] = {
            'n': len(sub), 'suspect_law_rate': float(np.mean([r['suspect_law'] for r in sub])),
            'ood_rate': float(np.mean([r['out_of_model'] for r in sub])),
            'union_cal_rate': float(np.mean([r['union_cal'] for r in sub])),
            'median_score': float(np.median([r['score'] for r in sub]))}
    # targets
    summary['targets'] = {
        'clean_suspect_law_lt_5pct': summary['dev_suspect_law']['clean']['rate'] < 0.05,
        'sensor_suspect_law_lt_5pct': summary['dev_suspect_law']['sensor']['rate'] < 0.05,
        'ood_detection_ge_70pct': (summary['dev_out_of_model']['ood']['rate'] or 0) >= 0.70,
        'ood_single_high_conf_le_10pct': summary['ood_single_high_conf']['rate'] <= 0.10,
        'clean_ood_le_3pct': (summary['dev_out_of_model']['clean']['rate'] or 0) <= 0.03,
        'N_clean_cp_upper_le_10pct': summary['dev_clean_union']['cp_upper95'] <= 0.10,
    }
    p = R_DIR / 'reports' / 'observation_summary.json'
    if p.exists(): p.unlink()
    write_json(p, summary)
    with open(R_DIR / 'reports' / 'observation_diagnostics.csv', 'w', encoding='utf-8', newline='') as f:
        cols = ['seed', 'index', 'mechanism', 'ood', 'suspect_law', 'suspect_observation',
                'out_of_model', 'raw_union', 'union_cal', 'score', 'w_law', 'top_weight']
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader()
        for r in cal_rows + dev_rows:
            wr.writerow({k: r.get(k) for k in cols})
    print('observation done; tau', round(tau, 4), 'targets', summary['targets'])
    print(' clean law', summary['dev_suspect_law']['clean'], 'ood det', summary['dev_out_of_model']['ood'],
          'clean ood', summary['dev_out_of_model']['clean'])


if __name__ == '__main__':
    main()
