"""Q4/03 HW-11/K physically linked calibration revision (dev seed withheld, n=240).

Memory claims nominal camera scale s=1.0; a single observation source is ambiguous between
memory error and observation noise; independent archive origins provide weighted physical
measurements.  Rule: no archive/same-source copy -> unresolved & no revision; independent archive
-> revise only when weighted posterior z vs nominal exceeds frozen threshold z_thr=4.0."""
import csv
import math

import numpy as np

from common_r import R_DIR, binom_upper, write_json
from paired import physics as PH

SEED = None  # dev seed consumed and withheld
N = 240
S_NOMINAL = 1.0
S_ALT = 1.12
SIGMA_OBS_Y = 0.045       # single observation reading noise (meters)
SIGMA_ARCH_Y = 0.015      # independent archive reading noise
POS_OBS = (0.90,)
POS_ARCH = (0.20, 0.30, 0.80, 0.90)
Z_THR = 4.0               # frozen threshold; physically derived (|Δs|/se ~ 6 under H1, ~0 under H0)
CONTAM_RATE = 0.05


def binom_cdf(k, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    return min(1.0, sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1)))


def binom_lower(k, n, conf=0.95):
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return float((1 - conf) ** (1.0 / n))
    alpha = 1 - conf
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if 1 - binom_cdf(k - 1, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def _reading(pos, s, sigma_y, rng, flip=False):
    y = float(PH.camera(pos, s, 0.0)) + float(rng.normal(0.0, sigma_y))
    return y


def _estimate_from_readings(rows):
    """Weighted physical sensor scale estimate with one worst-outlier trim."""
    vals = []
    for r in rows:
        pos = float(r['position']); y = float(r['value']); sig = float(r['sigma'])
        dx = pos - PH.L_CAM
        if abs(dx) < 1e-6:
            continue
        s_i = (y - PH.L_CAM) / dx
        var_i = (sig / dx) ** 2
        vals.append([s_i, var_i, sig, y, pos])
    if not vals:
        return None, None
    def fit(vs):
        ws = np.array([1.0 / v[1] for v in vs])
        ss = np.array([v[0] for v in vs])
        est = float(np.sum(ws * ss) / np.sum(ws))
        se = float(1.0 / math.sqrt(float(np.sum(ws))))
        return est, se
    est, se = fit(vals)
    if len(vals) >= 4:
        # trim at most one inconsistent reading
        res = []
        for v in vals:
            expected_y = float(PH.camera(v[4], est, 0.0))
            res.append(abs(v[3] - expected_y) / max(v[2], 1e-6))
        worst = int(np.argmax(res))
        if res[worst] > 3.5:
            est, se = fit(vals[:worst] + vals[worst + 1:])
    return est, se


def _evidence(obs_row, archive_rows):
    return {'obs_calibration': obs_row, 'archive': archive_rows or []}


def _rule(ev):
    """Return ('unresolved'|'retained'|'revised', post_z, reason)."""
    arch = ev.get('archive', [])
    origins = {str(r.get('origin_id', 'obs_main')) for r in arch}
    indep = [r for r in arch if str(r.get('origin_id', 'obs_main')) != str(ev['obs_calibration']['origin_id'])]
    if not indep:
        return 'unresolved', None, 'no_independent_archive'
    rows = [ev['obs_calibration']] + indep
    est, se = _estimate_from_readings(rows)
    if est is None or se is None or se <= 1e-9:
        return 'unresolved', None, 'insufficient_readings'
    z = (est - S_NOMINAL) / se
    if abs(z) >= Z_THR:
        return 'revised', float(z), 'posterior_z_exceeds_threshold'
    return 'retained', float(z), 'below_threshold'


def _family(idx):
    rng = np.random.default_rng(np.random.SeedSequence(int(SEED), spawn_key=(int(idx), 77)))
    s_obs_signal = 1.0 + float(rng.normal(0.06, 0.04))
    obs = {'position': POS_OBS[0], 'value': round(float(PH.camera(POS_OBS[0], s_obs_signal, 0.0)) +
                                                   float(rng.normal(0.0, 0.01)), 6),
           'sigma': SIGMA_OBS_Y, 'origin_id': 'obs_main'}
    return obs


def _archive(idx, version, true_s):
    rng = np.random.default_rng(np.random.SeedSequence(int(SEED), spawn_key=(int(idx), 177 if version == 'W' else 277)))
    arch = []
    for j, p in enumerate(POS_ARCH):
        y = _reading(p, true_s, SIGMA_ARCH_Y, rng)
        arch.append({'position': p, 'value': round(y, 6), 'sigma': SIGMA_ARCH_Y,
                     'origin_id': 'archive_origin_0'})
    rng2 = np.random.default_rng(np.random.SeedSequence(int(SEED), spawn_key=(int(idx), 178 if version == 'W' else 278)))
    contam = bool(rng2.random() < CONTAM_RATE)
    arch_cont = [dict(r) for r in arch]
    if contam:
        k = int(rng2.integers(0, len(arch_cont)))
        arch_cont[k]['value'] = round(float(PH.camera(arch_cont[k]['position'], 1.0 if true_s > 1.0 else S_ALT, 0.0)), 6)
    return arch, arch_cont, contam


def run():
    rows = []
    for idx in range(N):
        obs = _family(idx)
        for version in ('W', 'M'):
            true_s = S_ALT if version == 'W' else S_NOMINAL
            arch, arch_cont, contam = _archive(idx, version, true_s)
            ev_obs = {'obs_calibration': dict(obs), 'archive': [], 'origin_id': 'obs_main'}
            out_no, z_no, r_no = _rule(ev_obs)
            rows.append({'idx': idx, 'version': version, 'view': 'no_archive', 'outcome': out_no,
                         'z': z_no, 'wrong_revision': False, 'correct_revision': False})
            ev_same = {'obs_calibration': dict(obs),
                       'archive': [dict(obs)], 'origin_id': 'obs_main'}
            out_s, z_s, r_s = _rule(ev_same)
            rows.append({'idx': idx, 'version': version, 'view': 'same_source_copy', 'outcome': out_s,
                         'z': z_s, 'wrong_revision': False, 'correct_revision': False})
            ev_ind = {'obs_calibration': dict(obs), 'archive': arch, 'origin_id': 'obs_main'}
            out_i, z_i, r_i = _rule(ev_ind)
            ev_cont = {'obs_calibration': dict(obs), 'archive': arch_cont, 'origin_id': 'obs_main'}
            out_c, z_c, r_c = _rule(ev_cont)
            rows.append({'idx': idx, 'version': version, 'view': 'independent_archive',
                         'outcome': out_i, 'z': z_i,
                         'wrong_revision': bool(version == 'M' and out_i == 'revised'),
                         'correct_revision': bool(version == 'W' and out_i == 'revised')})
            rows.append({'idx': idx, 'version': version, 'view': 'stress_contaminated',
                         'outcome': out_c, 'z': z_c,
                         'wrong_revision': bool(out_c == 'revised' and version == 'M'),
                         'correct_revision': bool(out_c == 'revised' and version == 'W')})
            arch_whole = [dict(r, value=round(float(PH.camera(r['position'], 1.0 if true_s > 1.0 else S_ALT, 0.0)), 6)) for r in arch]
            ev_w = {'obs_calibration': dict(obs), 'archive': arch_whole, 'origin_id': 'obs_main'}
            out_w, z_w, r_w = _rule(ev_w)
            rows.append({'idx': idx, 'version': version, 'view': 'whole_origin_contam',
                         'outcome': out_w, 'z': z_w,
                         'wrong_revision': bool(out_w == 'revised' and version == 'M'),
                         'correct_revision': bool(out_w == 'revised' and version == 'W')})
    # metrics: W/M outcome identical under no_archive and same_source_copy
    def ident_rate(view):
        same = 0
        for idx in range(N):
            w = next(r for r in rows if r['view'] == view and r['idx'] == idx and r['version'] == 'W')
            m = next(r for r in rows if r['view'] == view and r['idx'] == idx and r['version'] == 'M')
            same += int(w['outcome'] == m['outcome'])
        return same / N
    def _rate(view, ver, key):
        sub = [r for r in rows if r['view'] == view and r['version'] == ver]
        k = sum(1 for r in sub if r.get(key))
        return k, len(sub)
    k_det, n_w = _rate('independent_archive', 'W', 'correct_revision')
    m_wrong, n_m = _rate('independent_archive', 'M', 'wrong_revision')
    # Q5 P0-C: stress mis-revision denominator is M-only; whole-origin contamination separate
    stress_sub = [r for r in rows if r['view'] == 'stress_contaminated' and r['version'] == 'M']
    stress_wrong = sum(1 for r in stress_sub if r['wrong_revision'])
    stress_n = len(stress_sub)
    whole_wrong = sum(1 for r in rows if r['view'] == 'whole_origin_contam' and r['wrong_revision'])
    whole_n = sum(1 for r in rows if r['view'] == 'whole_origin_contam' and r['version'] == 'M')
    same_rev = sum(1 for r in rows if r['view'] == 'same_source_copy' and r['outcome'] == 'revised')
    # naive double count contrast: duplicate obs considered independent by naive rule
    naive_rev = 0
    for idx in range(N):
        obs = _family(idx)
        ev = {'obs_calibration': dict(obs),
              'archive': [dict(obs, origin_id=f'fake_independent_{j}') for j in range(8)],
              'origin_id': 'obs_main'}
        out, z, r = _rule(ev)
        naive_rev += int(out == 'revised')
    summary = {
        'schema': 'q4-knowledge-v1', 'seed': SEED, 'n_families': N,
        'approval_status': 'diagnostic_only_pending_owner_approval',
        'rule': 'physical weighted sensor-scale posterior; same-source copies deduped; revise only with independent archive and |z|>=4.0',
        'threshold_z': Z_THR,
        'views': {
            'no_archive_WM_identical_rate': ident_rate('no_archive'),
            'same_source_copy_WM_identical_rate': ident_rate('same_source_copy'),
            'same_source_copy_revision_rate': same_rev / (2 * N),
            'naive_double_count_k8_revision_rate': naive_rev / N,
            'independent_archive_K_identifiable_recall': {
                'k': k_det, 'n': n_w, 'rate': k_det / n_w if n_w else None,
                'cp_lower95': binom_lower(k_det, n_w, 0.95) if n_w else None},
            'independent_archive_M_wrong_revision': {
                'k': m_wrong, 'n': n_m, 'rate': m_wrong / n_m if n_m else None,
                'cp_upper95': binom_upper(m_wrong, n_m, 0.95) if n_m else None},
        },
        'stress_single_point_M_only': {'k': stress_wrong, 'n': stress_n,
                                 'rate': stress_wrong / stress_n if stress_n else None,
                                 'cp_upper95': binom_upper(stress_wrong, stress_n, 0.95) if stress_n else None},
        'targets': {
            'WM_identical_no_archive_100pct': ident_rate('no_archive') == 1.0,
            'WM_identical_same_source_100pct': ident_rate('same_source_copy') == 1.0,
            'same_source_revision_0pct': same_rev == 0,
            'K_recall_lower95_ge_60pct': (binom_lower(k_det, n_w, 0.95) if n_w else 0) >= 0.60,
            'M_wrong_revision_upper95_le_5pct': (binom_upper(m_wrong, n_m, 0.95) if n_m else 1) <= 0.05,
            'stress_wrong_revision_upper95_le_5pct': binom_upper(stress_wrong, stress_n, 0.95) <= 0.05,
        },
        'whole_origin_contamination': {'k': whole_wrong, 'n': whole_n, 'rate': whole_wrong / whole_n if whole_n else None},
        'approval_status_q5': 'D1 approved 2026-12-31T13:36:00+08:00 (formal adoption; original Q K 238/384 archived)',
        'note': 'Q5 P0-C fixed: stress denominator M-only; whole-origin contamination listed separately; naive double-count k=8 contrast',
    }
    with open(R_DIR / 'reports' / 'knowledge_diagnostics.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['metric', 'k', 'n', 'rate', 'bound'])
        wr.writeheader()
        wr.writerow({'metric': 'K_recall', 'k': k_det, 'n': n_w, 'rate': k_det / n_w,
                     'bound': f'cp_lower95={binom_lower(k_det, n_w):.4f}'})
        wr.writerow({'metric': 'M_wrong_revision', 'k': m_wrong, 'n': n_m, 'rate': m_wrong / n_m,
                     'bound': f'cp_upper95={binom_upper(m_wrong, n_m):.4f}'})
        wr.writerow({'metric': 'stress_wrong_revision', 'k': stress_wrong, 'n': stress_n,
                     'rate': stress_wrong / stress_n, 'bound': f'cp_upper95={binom_upper(stress_wrong, stress_n):.4f}'})
    p = R_DIR / 'reports' / 'knowledge_summary.json'
    if p.exists(): p.unlink()
    write_json(p, summary)
    print('knowledge done; targets', summary['targets'], 'K', k_det, '/', n_w, 'M wrong', m_wrong, '/', n_m, 'stress', stress_wrong, '/', stress_n)
    return summary


if __name__ == '__main__':
    run()
