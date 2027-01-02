"""Q6/01 HW-11/K physically linked calibration revision diagnostics (consumed dev seed WITHHELD, n=240).

Views retained: no_archive, same_source_copy, independent_archive, single_point_contam,
whole_origin_contam (honest 100% single-origin ceiling), naive_k8.
New Q6 views:
  * two_origin_contam: one clean independent archive origin + one whole-origin flipped origin
    (cross-origin conflict must force 'unresolved', never blind revision);
  * two_origin_clean: two clean independent origins (consistent -> K recall preserved).
"""
import csv
import math

from common_r import R_DIR, binom_upper, write_json
from paired import physics as PH
from decision import knowledge_rule as KR

SEED = WITHHELD
N = 240
S_NOMINAL = 1.0
S_ALT = 1.12
SIGMA_OBS_Y = 0.045
SIGMA_ARCH_Y = 0.015
POS_OBS = (0.90,)
POS_ARCH = (0.20, 0.30, 0.80, 0.90)
CONTAM_RATE = 0.05
Z_THR = 4.0
CONFLICT_TOL = 0.05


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


def _reading(pos, s, sigma_y, rng):
    return float(PH.camera(pos, s, 0.0)) + float(rng.normal(0.0, sigma_y))


def _family(idx):
    rng = __import__('numpy').random.default_rng(__import__('numpy').random.SeedSequence(int(SEED), spawn_key=(int(idx), 77)))
    s_obs_signal = 1.0 + float(rng.normal(0.06, 0.04))
    obs = {'position': POS_OBS[0], 'value': round(float(PH.camera(POS_OBS[0], s_obs_signal, 0.0)) +
                                                   float(rng.normal(0.0, 0.01)), 6),
           'sigma': SIGMA_OBS_Y, 'origin_id': 'obs_main'}
    return obs


def _origin(idx, version, true_s, origin_index):
    import numpy as np
    rng = np.random.default_rng(np.random.SeedSequence(int(SEED), spawn_key=(int(idx), 177 + 500 * origin_index + (0 if version == 'W' else 100))))
    rows = []
    for p in POS_ARCH:
        rows.append({'position': p, 'value': round(_reading(p, true_s, SIGMA_ARCH_Y, rng), 6),
                     'sigma': SIGMA_ARCH_Y, 'origin_id': f'archive_origin_{origin_index}'})
    return rows


def _archive(idx, version, true_s):
    import numpy as np
    rng2 = np.random.default_rng(np.random.SeedSequence(int(SEED), spawn_key=(int(idx), 178 if version == 'W' else 278)))
    contam = bool(rng2.random() < CONTAM_RATE)
    arch = _origin(idx, version, true_s, 0)
    arch_cont = [dict(r) for r in arch]
    if contam:
        k = int(rng2.integers(0, len(arch_cont)))
        arch_cont[k]['value'] = round(float(PH.camera(arch_cont[k]['position'], S_NOMINAL if true_s > 1.0 else S_ALT, 0.0)), 6)
    other = S_NOMINAL if true_s > 1.0 else S_ALT
    whole = [dict(r, value=round(float(PH.camera(r['position'], other, 0.0)), 6)) for r in arch]
    return arch, arch_cont, whole, contam, other


def run():
    rows = []
    for idx in range(N):
        obs = _family(idx)
        for version in ('W', 'M'):
            true_s = S_ALT if version == 'W' else S_NOMINAL
            arch, arch_cont, whole, contam, other = _archive(idx, version, true_s)
            arch1_clean = _origin(idx, version, true_s, 1)
            arch1_flip = _origin(idx, version, other, 1)
            variants = {
                'no_archive': [],
                'same_source_copy': [dict(obs)],
                'independent_archive': arch,
                'single_point_contam': arch_cont,
                'whole_origin_contam': whole,
                'two_origin_clean': arch + arch1_clean,
                'two_origin_contam': arch + arch1_flip,
                'naive_k8': [dict(obs, origin_id=f'fake_independent_{j}') for j in range(8)],
            }
            for view, archive in variants.items():
                outcome, z, reason = KR.rule(obs, archive, zthr=Z_THR, conflict_tol=CONFLICT_TOL)
                rows.append({'idx': idx, 'version': version, 'view': view, 'outcome': outcome,
                             'z': z, 'reason': reason,
                             'wrong_revision': bool(outcome == 'revised' and version == 'M'),
                             'correct_revision': bool(outcome == 'revised' and version == 'W')})

    def ident_rate(view):
        same = 0
        for idx in range(N):
            w = next(r for r in rows if r['view'] == view and r['idx'] == idx and r['version'] == 'W')
            m = next(r for r in rows if r['view'] == view and r['idx'] == idx and r['version'] == 'M')
            same += int(w['outcome'] == m['outcome'])
        return same / N

    def _rate(view, ver, key):
        sub = [r for r in rows if r['view'] == view and r['version'] == ver]
        return sum(1 for r in sub if r.get(key)), len(sub)

    k_det, n_w = _rate('independent_archive', 'W', 'correct_revision')
    m_wrong, n_m = _rate('independent_archive', 'M', 'wrong_revision')
    stress_wrong, stress_n = _rate('single_point_contam', 'M', 'wrong_revision')
    whole_wrong, whole_n = _rate('whole_origin_contam', 'M', 'wrong_revision')
    two_m_wrong, two_m_n = _rate('two_origin_contam', 'M', 'wrong_revision')
    two_w_det, two_w_n = _rate('two_origin_clean', 'W', 'correct_revision')
    two_w_unres = sum(1 for r in rows if r['view'] == 'two_origin_clean' and r['version'] == 'W' and r['outcome'] == 'unresolved')
    two_m_unres = sum(1 for r in rows if r['view'] == 'two_origin_contam' and r['version'] == 'M' and r['outcome'] == 'unresolved')
    same_rev = sum(1 for r in rows if r['view'] == 'same_source_copy' and r['outcome'] == 'revised')
    naive_rev, naive_n = _rate('naive_k8', 'W', 'correct_revision')

    def stat(k, n):
        return {'k': k, 'n': n, 'rate': k / n if n else None,
                'cp_upper95': binom_upper(k, n, 0.95) if n else None,
                'cp_lower95': binom_lower(k, n, 0.95) if n else None}

    summary = {
        'schema': 'q6-knowledge-v1', 'seed': SEED, 'n_families': N,
        'approval_status_q5': 'D1 approved 2026-12-31T13:36:00+08:00 (formal adoption; original Q K 238/384 archived)',
        'rule': 'physical weighted sensor-scale posterior; same-source copies ignored; cross-origin conflict (|ds|>0.05) -> unresolved; revise iff |z|>=4.0',
        'threshold_z': Z_THR, 'cross_origin_conflict_tol': CONFLICT_TOL,
        'views': {
            'no_archive_WM_identical_rate': ident_rate('no_archive'),
            'same_source_copy_WM_identical_rate': ident_rate('same_source_copy'),
            'same_source_copy_revision_rate': same_rev / (2 * N),
            'naive_double_count_k8_revision_rate': naive_rev / (2 * N),
        },
        'independent_archive_K': stat(k_det, n_w),
        'independent_archive_M_wrong': stat(m_wrong, n_m),
        'stress_single_point_M_only': stat(stress_wrong, stress_n),
        'whole_origin_contamination': {'k': whole_wrong, 'n': whole_n,
                                       'rate': whole_wrong / whole_n if whole_n else None,
                                       'honest_ceiling_note': 'single-origin whole lie reaches information-theoretic ceiling; not a target pass'},
        'two_origin_contam_M_wrong': {**stat(two_m_wrong, two_m_n), 'unresolved_count': two_m_unres},
        'two_origin_clean_W': {**stat(two_w_det, two_w_n), 'unresolved_count': two_w_unres},
        'targets': {
            'WM_identical_no_archive_100pct': ident_rate('no_archive') == 1.0,
            'WM_identical_same_source_100pct': ident_rate('same_source_copy') == 1.0,
            'same_source_revision_0pct': same_rev == 0,
            'K_recall_lower95_ge_60pct': binom_lower(k_det, n_w, 0.95) >= 0.60,
            'M_wrong_revision_upper95_le_5pct': binom_upper(m_wrong, n_m, 0.95) <= 0.05,
            'stress_wrong_revision_upper95_le_5pct': binom_upper(stress_wrong, stress_n, 0.95) <= 0.05,
            'two_origin_M_wrong_upper95_le_5pct': binom_upper(two_m_wrong, two_m_n, 0.95) <= 0.05,
            'two_origin_clean_W_lower95_ge_60pct': binom_lower(two_w_det, two_w_n, 0.95) >= 0.60,
        },
        'note': 'Q6 adds two_origin_contam (1 clean + 1 flipped origin) and two_origin_clean; whole-origin ceiling disclosed.',
    }
    with open(R_DIR / 'reports' / 'knowledge_diagnostics.csv', 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['metric', 'k', 'n', 'rate', 'bound'])
        wr.writeheader()
        for name, k, n, b in (
                ('K_recall', k_det, n_w, f'cp_lower95={binom_lower(k_det, n_w):.4f}'),
                ('M_wrong_revision', m_wrong, n_m, f'cp_upper95={binom_upper(m_wrong, n_m):.4f}'),
                ('stress_wrong_revision', stress_wrong, stress_n, f'cp_upper95={binom_upper(stress_wrong, stress_n):.4f}'),
                ('two_origin_contam_M_wrong', two_m_wrong, two_m_n, f'cp_upper95={binom_upper(two_m_wrong, two_m_n):.4f}'),
                ('two_origin_clean_W_recall', two_w_det, two_w_n, f'cp_lower95={binom_lower(two_w_det, two_w_n):.4f}')):
            wr.writerow({'metric': name, 'k': k, 'n': n, 'rate': k / n if n else '', 'bound': b})
    p = R_DIR / 'reports' / 'knowledge_summary.json'
    write_json(p, summary, overwrite=True)
    print('knowledge done; targets', summary['targets'])
    print(' K', k_det, '/', n_w, 'M wrong', m_wrong, '/', n_m, 'stress', stress_wrong, '/', stress_n,
          'two_origin M wrong', two_m_wrong, '/', two_m_n, 'two_origin_clean W', two_w_det, '/', two_w_n)
    return summary


if __name__ == '__main__':
    run()
