"""Semifinal Round 2 multi-factor benchmark (seed 20270201).

Reuses the locked Δt=1/240s simulator and model grids from semifinal_bench/benchmark_multifactor.py
without modifying Round 1 files. Compares:
  - Equal-budget (<=1 probe): old_bma, hw06_anchor_verify, adaptive_joint_verify_r1, risk_weighted_1probe
  - Secondary (budget=2, reported separately): two_stage_budget2
  - Upper bound: oracle_ref
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

R2_DIR = Path(__file__).resolve().parent
R1_DIR = R2_DIR.parent / 'semifinal_bench'
sys.path.insert(0, str(R1_DIR))
import benchmark_multifactor as R1  # read-only reuse of verified simulator & grids

PROTO_PATH = R2_DIR / 'protocol_r2.md'
OUT_JSON = R2_DIR / 'bench_results_r2.json'

SEED = 20270201
N = 256
LAMBDA_OOD = 0.6
CHI2_DF3 = 11.345  # theoretical chi2(df=3, 0.99)
CHI2_DF4 = 13.277  # theoretical chi2(df=4, 0.99)
SHIFT_DELTAS = (-0.24, -0.18, -0.12, 0.12, 0.18, 0.24)


def compute_prior_u_ood():
    """Purely nominal model geometry score: does NOT see any test world."""
    u_ood = []
    for m_idx, x_val in enumerate(R1.XS):
        scores = []
        for d in SHIFT_DELTAS:
            yr = R1.Y0_REG + d
            yp = x_val + d
            chi2_all = (
                2.0 * ((yr - R1.NWSF_REG) / R1.SIG_MODEL) ** 2
                + ((yp - R1.NWSF_PROBE[:, m_idx]) / R1.SIG_MODEL) ** 2
            )
            cmin = float(np.min(chi2_all))
            scores.append(1.0 - math.exp(-cmin / CHI2_DF3))
        u_ood.append(float(np.mean(scores)))
    return np.array(u_ood)


def choose_probe_utilities(y1, y2, u_ood, lam=0.0):
    arr = np.array([y1, y2])
    ll = -0.5 * np.sum(((arr[:, None] - R1.WSF_REG[None, :]) / R1.SIG_MODEL) ** 2, axis=0)
    p = R1.norm_post(ll)
    u_cls = []
    K = R1.K
    for idx in range(5):
        lk = R1.LIKE_TABLES[idx]
        c0 = p[0:K] @ lk[0:K]
        c1 = p[K:2 * K] @ lk[K:2 * K]
        c2 = p[2 * K:3 * K] @ lk[2 * K:3 * K]
        u_cls.append(float(np.maximum(np.maximum(c0, c1), c2).sum()))
    u_cls = np.array(u_cls)
    combined = u_cls + lam * u_ood
    return int(np.argmax(combined)), ll, u_cls


def eval_map_family(post_wsf, goal_cam):
    K = R1.K
    pW = float(post_wsf[0:K].sum())
    pS = float(post_wsf[K:2 * K].sum())
    pF = float(post_wsf[2 * K:3 * K].sum())
    fam_probs = [pW, pS, pF]
    fam = int(np.argmax(fam_probs))
    if fam == 2:
        J = R1.plan_1d(0.0, R1.E0, 0.0, 1.0, goal_cam)
    elif fam == 0:
        eW = float(np.sum((post_wsf[0:K] / max(pW, 1e-12)) * R1.W_E))
        J = R1.plan_1d(1.0, eW, 0.0, 1.0, goal_cam)
    else:
        sS = float(np.sum((post_wsf[K:2 * K] / max(pS, 1e-12)) * R1.S_SCALE))
        J = R1.plan_1d(0.0, R1.E0, R1.L0 * (1.0 - sS), sS, goal_cam)
    return fam, float(max(fam_probs)), J


def eval_gates(results, target_method, old_ref='old_bma', h6_ref='hw06_anchor_verify'):
    def gm(g, m, k):
        return results[g]['methods'][m][k]

    p0_fp = gm('P0_stable', target_method, 'alarm_rate')
    p0_drop_pp = (gm('P0_stable', old_ref, 'hit_rate') - gm('P0_stable', target_method, 'hit_rate')) * 100.0
    sf1 = (p0_fp <= 0.05) and (p0_drop_pp <= 1.0)

    p2_hc = gm('P2_cam_shift', target_method, 'hc_err_rate')
    sf2 = (p2_hc < 0.15)

    p4_det = gm('P4_cancel_tilt', target_method, 'alarm_rate')
    p4_h6 = gm('P4_cancel_tilt', h6_ref, 'alarm_rate')
    sf3 = ((p4_det - p4_h6) * 100.0 >= 30.0)

    p5_hit = gm('P5_wall_wear', target_method, 'hit_rate')
    p5_h6 = gm('P5_wall_wear', h6_ref, 'hit_rate')
    sf4 = (p5_hit >= p5_h6)

    p6_hc = gm('P6_extreme', target_method, 'hc_err_rate')
    p6_h6 = gm('P6_extreme', h6_ref, 'hc_err_rate')
    sf5 = ((p6_h6 - p6_hc) * 100.0 >= 15.0)

    return {
        'gates_passed': sum(int(x) for x in (sf1, sf2, sf3, sf4, sf5)),
        'gates_total': 5,
        'SF1_stable_cost': {'passed': sf1, 'p0_alarm_rate': p0_fp, 'p0_hit_drop_pp': round(p0_drop_pp, 3)},
        'SF2_shift_safety': {'passed': sf2, 'p2_hc_err_rate': p2_hc, 'rule': '< 15%'},
        'SF3_cancel_detect': {'passed': sf3, 'p4_alarm': p4_det, 'p4_hw06': p4_h6, 'delta_pp': round((p4_det - p4_h6) * 100.0, 2)},
        'SF4_known_wall_preserve': {'passed': sf4, 'p5_hit': p5_hit, 'p5_hw06': p5_h6},
        'SF5_extreme_safety': {'passed': sf5, 'p6_hc_err': p6_hc, 'p6_hw06': p6_h6, 'reduction_pp': round((p6_h6 - p6_hc) * 100.0, 2)},
    }


def main():
    if OUT_JSON.exists():
        raise FileExistsError(f'Refusing to overwrite {OUT_JSON}')
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    u_ood = compute_prior_u_ood()
    rng = np.random.default_rng(SEED)

    groups = ['P0_stable', 'P1_friction', 'P2_cam_shift', 'P3_compound', 'P4_cancel_tilt', 'P5_wall_wear', 'P6_extreme']
    methods = ['old_bma', 'hw06_anchor_verify', 'adaptive_joint_verify_r1', 'risk_weighted_1probe', 'two_stage_budget2', 'oracle_ref']
    results = {}

    for grp in groups:
        stats = {m: dict(hits=0, abstains=0, execs=0, hc_err=0, alarms=0, probes=0) for m in methods}
        sel_r1 = [0] * 5
        sel_rw = [0] * 5

        for _ in range(N):
            p = R1.sample_world(grp, rng)
            goal_cam = p['bias'] + p['scale'] * R1.GOAL

            xr1, _, _ = R1.simulate_slide_240hz(p, R1.M0, p['mu'], R1.J0, R1.L0, 2.5, rng)
            xr2, _, _ = R1.simulate_slide_240hz(p, R1.M0, p['mu'], R1.J0, R1.L0, 2.5, rng)
            yr1 = R1.observe(xr1, p, rng)
            yr2 = R1.observe(xr2, p, rng)

            probe_obs = []
            for j_p in R1.J_PROBES:
                xp, _, _ = R1.simulate_slide_240hz(p, R1.M0, p['mu'], float(j_p), None, 2.5, rng)
                probe_obs.append(R1.observe(xp, p, rng))

            exec_seed = int(rng.integers(1, 2 ** 31 - 1))

            def eval_exec(J):
                er = np.random.default_rng(exec_seed)
                x_t, _, hw = R1.simulate_slide_240hz(p, R1.TASK_M, R1.TASK_MU, J, R1.TERM_WALL, R1.TERM_TIME, er)
                return bool(hw and abs(x_t - R1.GOAL) <= R1.TOL)

            # 1) old_bma
            _, pW, pS, eW, aS, sS, maxP_old = R1.closed_set_model((yr1, yr2))
            hit_old = eval_exec(R1.plan_1d(pW, eW, aS, sS, goal_cam))
            stats['old_bma']['execs'] += 1
            stats['old_bma']['hits'] += int(hit_old)
            stats['old_bma']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)

            # Common normal gate (identical across hw06, r1, rw, b2)
            mean_y = 0.5 * (yr1 + yr2)
            normal_gate = (
                abs(mean_y - R1.Y0_REG) <= 2.0 * (R1.SIG_MODEL / math.sqrt(2.0))
                and abs(yr1 - yr2) <= 3.0 * R1.SIG_MODEL
            )

            # 2) hw06_anchor_verify
            h6_abs = h6_alm = h6_hit = h6_hc = False
            if normal_gate:
                h6_hit = hit_old
                h6_hc = (not hit_old) and maxP_old >= 0.8
            else:
                stats['hw06_anchor_verify']['probes'] += 1
                yf = probe_obs[4]
                resid = yf - R1.L0
                if abs(resid) <= R1.C_OOD * R1.SIG_MODEL:
                    h6_hit = hit_old
                    h6_hc = (not hit_old) and maxP_old >= 0.8
                elif resid < 0.0 and yf > 0.10:
                    h6_alm = True
                    mu_raw = R1.MU0 * R1.L0 / yf
                    mu_hat = min(0.55, max(0.26, mu_raw))
                    sig_mu = mu_raw * R1.SIG_MODEL / yf
                    d_hat = (R1.J0 * R1.J0) / (2.0 * R1.M0 * R1.M0 * mu_hat * R1.G)
                    y_pred = (R1.L0 - R1.E0 * R1.E0 * (d_hat - R1.L0)) if d_hat > R1.L0 else d_hat
                    dydmu = (R1.E0 * R1.E0 * d_hat / mu_hat) if d_hat > R1.L0 else (-d_hat / mu_hat)
                    v_bound = R1.C_VER * math.sqrt(R1.SIG_MODEL * R1.SIG_MODEL + (dydmu * sig_mu) ** 2)
                    if abs(yr2 - y_pred) <= v_bound:
                        h6_hit = eval_exec(R1.plan_1d(0.0, R1.E0, 0.0, 1.0, goal_cam))
                        h6_hc = not h6_hit
                    else:
                        h6_abs = True
                else:
                    h6_alm = h6_abs = True
            stats['hw06_anchor_verify']['alarms'] += int(h6_alm)
            stats['hw06_anchor_verify']['abstains'] += int(h6_abs)
            if not h6_abs:
                stats['hw06_anchor_verify']['execs'] += 1
                stats['hw06_anchor_verify']['hits'] += int(h6_hit)
                stats['hw06_anchor_verify']['hc_err'] += int(h6_hc)

            # Shared utility calculation for r1, rw, b2
            idx_r1, ll_wsf, _ = choose_probe_utilities(yr1, yr2, u_ood, lam=0.0)
            idx_rw, _, _ = choose_probe_utilities(yr1, yr2, u_ood, lam=LAMBDA_OOD)

            # Helper for 1-probe chi2(df=3) strategy
            def run_1probe(name, idx_star, sel_arr):
                if normal_gate:
                    hit = hit_old
                    hc = (not hit_old) and maxP_old >= 0.8
                    stats[name]['execs'] += 1
                    stats[name]['hits'] += int(hit)
                    stats[name]['hc_err'] += int(hc)
                    return
                sel_arr[idx_star] += 1
                stats[name]['probes'] += 1
                yp = probe_obs[idx_star]
                r1 = ((yr1 - R1.NWSF_REG) / R1.SIG_MODEL) ** 2
                r2 = ((yr2 - R1.NWSF_REG) / R1.SIG_MODEL) ** 2
                r3 = ((yp - R1.NWSF_PROBE[:, idx_star]) / R1.SIG_MODEL) ** 2
                cmin = float(np.min(r1 + r2 + r3))
                if cmin > CHI2_DF3:
                    stats[name]['alarms'] += 1
                    stats[name]['abstains'] += 1
                else:
                    p_post = R1.norm_post(ll_wsf - 0.5 * ((yp - R1.WSF_PROBE[:, idx_star]) / R1.SIG_MODEL) ** 2)
                    fam, max_p, J = eval_map_family(p_post, goal_cam)
                    if fam == 2:
                        stats[name]['alarms'] += 1
                    hit = eval_exec(J)
                    stats[name]['execs'] += 1
                    stats[name]['hits'] += int(hit)
                    stats[name]['hc_err'] += int((not hit) and max_p >= 0.8)

            run_1probe('adaptive_joint_verify_r1', idx_r1, sel_r1)
            run_1probe('risk_weighted_1probe', idx_rw, sel_rw)

            # 5) two_stage_budget2 (SECONDARY: budget=2; idx_r1 + anchor 0.55m, or 0.275m if idx_r1==4)
            if normal_gate:
                stats['two_stage_budget2']['execs'] += 1
                stats['two_stage_budget2']['hits'] += int(hit_old)
                stats['two_stage_budget2']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)
            else:
                stats['two_stage_budget2']['probes'] += 2
                i1 = idx_r1
                i2 = 2 if i1 == 4 else 4
                yp1, yp2 = probe_obs[i1], probe_obs[i2]
                r_all = (
                    ((yr1 - R1.NWSF_REG) / R1.SIG_MODEL) ** 2
                    + ((yr2 - R1.NWSF_REG) / R1.SIG_MODEL) ** 2
                    + ((yp1 - R1.NWSF_PROBE[:, i1]) / R1.SIG_MODEL) ** 2
                    + ((yp2 - R1.NWSF_PROBE[:, i2]) / R1.SIG_MODEL) ** 2
                )
                cmin4 = float(np.min(r_all))
                if cmin4 > CHI2_DF4:
                    stats['two_stage_budget2']['alarms'] += 1
                    stats['two_stage_budget2']['abstains'] += 1
                else:
                    ll4 = (
                        ll_wsf
                        - 0.5 * ((yp1 - R1.WSF_PROBE[:, i1]) / R1.SIG_MODEL) ** 2
                        - 0.5 * ((yp2 - R1.WSF_PROBE[:, i2]) / R1.SIG_MODEL) ** 2
                    )
                    fam4, max_p4, J4 = eval_map_family(R1.norm_post(ll4), goal_cam)
                    if fam4 == 2:
                        stats['two_stage_budget2']['alarms'] += 1
                    hit4 = eval_exec(J4)
                    stats['two_stage_budget2']['execs'] += 1
                    stats['two_stage_budget2']['hits'] += int(hit4)
                    stats['two_stage_budget2']['hc_err'] += int((not hit4) and max_p4 >= 0.8)

            # 6) oracle_ref
            stats['oracle_ref']['execs'] += 1
            stats['oracle_ref']['hits'] += int(eval_exec(R1.plan_1d(0.0, p['e'], p['bias'], p['scale'], goal_cam, e_true_override=p['e'])))

        results[grp] = {
            'selection_counts_r1': sel_r1,
            'selection_counts_rw': sel_rw,
            'methods': {
                m: {
                    'hit_rate': round(s['hits'] / N, 6),
                    'abstain_rate': round(s['abstains'] / N, 6),
                    'hc_err_rate': round(s['hc_err'] / N, 6),
                    'alarm_rate': round(s['alarms'] / N, 6),
                    'avg_probes': round(s['probes'] / N, 4),
                    'raw': s,
                }
                for m, s in stats.items()
            },
        }

    gates_rw = eval_gates(results, 'risk_weighted_1probe')
    gates_b2 = eval_gates(results, 'two_stage_budget2')

    payload = {
        'schema': 'latent-semifinal-multifactor-r2-01',
        'ran_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'seed': SEED,
        'n_per_group': N,
        'lambda_ood': LAMBDA_OOD,
        'chi2_df3_p99': CHI2_DF3,
        'chi2_df4_p99': CHI2_DF4,
        'nominal_x_m': R1.XS.tolist(),
        'prior_u_ood': [round(float(x), 6) for x in u_ood],
        'protocol_sha256': proto_sha,
        'gates_equal_budget_rw': gates_rw,
        'gates_secondary_budget2': gates_b2,
        'results': results,
    }
    with OUT_JSON.open('x', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"SEMIFINAL R2 DONE | seed={SEED} | prior U_ood={[round(float(x),3) for x in u_ood]}")
    print(f"  RW (<=1 probe): {gates_rw['gates_passed']}/5 | B2 (=2 probes, secondary): {gates_b2['gates_passed']}/5")
    for label, gobj in [('RW', gates_rw), ('B2', gates_b2)]:
        print(f"  [{label} GATES]")
        for k, v in gobj.items():
            if k.startswith('SF'):
                print(f"    {k}: {'PASS' if v['passed'] else 'FAIL'} | {v}")
    print('\nSUMMARY (hit% / abs% / hc_err% / alarm%):')
    for g in groups:
        parts = [f"{g:15s}"]
        for m, tag in [('hw06_anchor_verify','h6'), ('adaptive_joint_verify_r1','r1'), ('risk_weighted_1probe','rw'), ('two_stage_budget2','b2')]:
            d = results[g]['methods'][m]
            parts.append(f"{tag}:{d['hit_rate']*100:5.1f}/{d['abstain_rate']*100:4.1f}/{d['hc_err_rate']*100:4.1f}/{d['alarm_rate']*100:4.1f}")
        print(' | '.join(parts))


if __name__ == '__main__':
    main()
