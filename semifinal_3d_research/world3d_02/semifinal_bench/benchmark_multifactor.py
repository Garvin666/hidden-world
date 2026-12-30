"""Semifinal multi-factor benchmark comparing 5 equal-budget world-model strategies.

Strictly honors protocol.md (pre-registered seed 20270107, chi2(df=3, 0.99)=11.345).
Refuses to overwrite existing bench_results.json.
"""
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
PROTO_PATH = BENCH_DIR / 'protocol.md'
OUT_JSON = BENCH_DIR / 'bench_results.json'
FAIL_EXPORT = BENCH_DIR / 'failure_cases_export.json'

SEED = 20270107
N = 256
G, M0, MU0, E0, L0, J0 = 9.81, 1.0, 0.25, 0.65, 0.55, 3.3
TERM_WALL, TERM_TIME, TOL = 0.90, 1.40, 0.085
TASK_M, TASK_MU, GOAL = 1.05, 0.24, 0.46
SIG_MODEL = 0.045
C_OOD, C_VER = 2.2, 2.5
CHI2_THRESH = 11.345  # theoretical chi2(df=3, 0.99)
XS = np.linspace(0.0, L0, 5)
J_PROBES = np.sqrt(2.0 * MU0 * G * XS)
J_ANCHOR = M0 * math.sqrt(2.0 * MU0 * G * L0)
IMPULSES = np.linspace(0.6, 5.5, 121)

# Pre-build 25-point parameter grids for W, S, F
K = 25
GRID_DELTA = np.linspace(0.05, 0.16, K)
GRID_MU = np.linspace(0.30, 0.40, K)


def stop_x_1d(m, mu, e, J, wall):
    D = (J * J) / (2.0 * m * m * mu * G)
    return wall - e * e * (D - wall) if D > wall else D


def forward_1d(m, mu, e, J, wall, deadline):
    b = G * mu
    v = J / m
    u2 = v * v - 2.0 * b * wall
    if u2 > 0:
        u = math.sqrt(u2)
        when = 2.0 * wall / (v + u)
        if when <= deadline:
            r = u * e
            dt = min(max(deadline - when, 0.0), r / b)
            return wall - r * dt + 0.5 * b * dt * dt, True
    tf = min(deadline, v / b)
    return v * tf - 0.5 * b * tf * tf, False


Y0_REG = stop_x_1d(M0, MU0, E0, J0, L0)

# Build model tables: N (1), W (K), S (K), F (K)
N_REG = np.array([Y0_REG])
N_PROBE = XS.copy()[None, :]  # shape (1, 5)

W_E = E0 - GRID_DELTA
W_REG = np.array([stop_x_1d(M0, MU0, e, J0, L0) for e in W_E])
W_PROBE = np.tile(XS, (K, 1))

S_SCALE = (W_E / E0) ** 2
S_A = (1.0 - S_SCALE) * L0
S_REG = S_A + S_SCALE * Y0_REG
S_PROBE = S_A[:, None] + S_SCALE[:, None] * XS[None, :]

F_REG = np.array([stop_x_1d(M0, mu, E0, J0, L0) for mu in GRID_MU])
F_PROBE = (MU0 / GRID_MU)[:, None] * XS[None, :]

# Combined grids
WS_REG = np.concatenate([N_REG, W_REG, S_REG])
WSF_REG = np.concatenate([W_REG, S_REG, F_REG])
WSF_PROBE = np.vstack([W_PROBE, S_PROBE, F_PROBE])  # (3K, 5)
NWSF_REG = np.concatenate([N_REG, WSF_REG])
NWSF_PROBE = np.vstack([N_PROBE, WSF_PROBE])  # (1+3K, 5)

# Precompute probe likelihood utility grid z for HW-07 adaptive choice
Z_GRID = np.linspace(-0.35, 1.05, 281)
LIKE_TABLES = []
for m_idx in range(5):
    means_m = WSF_PROBE[:, m_idx]  # (3K,)
    lk = np.exp(-0.5 * ((Z_GRID[None, :] - means_m[:, None]) / SIG_MODEL) ** 2)
    lk /= np.maximum(lk.sum(axis=1, keepdims=True), 1e-30)
    LIKE_TABLES.append(lk)


def norm_post(logp):
    p = np.exp(logp - np.max(logp))
    return p / np.sum(p)


def plan_1d(pW, eW, a, s, goal_cam, mu_task=TASK_MU, e_true_override=None):
    g_hat = (goal_cam - a) / max(s, 1e-6)
    best_j, best_s, best_err = IMPULSES[0], -1.0, float('inf')
    e_nom = E0 if e_true_override is None else e_true_override
    for J in IMPULSES:
        x0, h0 = forward_1d(TASK_M, mu_task, e_nom, float(J), TERM_WALL, TERM_TIME)
        ok0 = 1.0 if (h0 and abs(x0 - g_hat) <= TOL) else 0.0
        okW, xW = ok0, x0
        if pW > 1e-12:
            xW, hW = forward_1d(TASK_M, mu_task, eW, float(J), TERM_WALL, TERM_TIME)
            okW = 1.0 if (hW and abs(xW - g_hat) <= TOL) else 0.0
        sc = (1.0 - pW) * ok0 + pW * okW
        err = (1.0 - pW) * abs(x0 - g_hat) + pW * abs(xW - g_hat)
        if sc > best_s + 1e-12 or (abs(sc - best_s) <= 1e-12 and err < best_err):
            best_s, best_err, best_j = sc, err, float(J)
    return best_j


def closed_set_model(y_regs):
    # y_regs: tuple/array of readings
    arr = np.asarray(y_regs, dtype=float)
    ll = -0.5 * np.sum(((arr[:, None] - WS_REG[None, :]) / SIG_MODEL) ** 2, axis=0)
    # uniform family prior: 1/3 each for N, W, S
    log_pr = np.concatenate([
        np.log([1.0 / 3.0]),
        np.full(K, math.log(1.0 / (3.0 * K))),
        np.full(K, math.log(1.0 / (3.0 * K))),
    ])
    post = norm_post(ll + log_pr)
    pN = float(post[0])
    pW = float(post[1:1 + K].sum())
    pS = float(post[1 + K:].sum())
    eW = float(np.sum((post[1:1 + K] / pW) * W_E)) if pW > 1e-9 else E0
    sS = float(np.sum((post[1 + K:] / pS) * S_SCALE)) if pS > 1e-9 else 1.0
    return pN, pW, pS, eW, float(pS * L0 * (1.0 - sS)), float(pS * sS + (1.0 - pS)), max(pN, pW, pS)


def choose_adaptive_probe(y1, y2):
    arr = np.array([y1, y2])
    ll = -0.5 * np.sum(((arr[:, None] - WSF_REG[None, :]) / SIG_MODEL) ** 2, axis=0)
    p = norm_post(ll)
    best_idx, best_u = 0, -1.0
    for idx in range(5):
        lk = LIKE_TABLES[idx]
        c0 = p[0:K] @ lk[0:K]
        c1 = p[K:2 * K] @ lk[K:2 * K]
        c2 = p[2 * K:3 * K] @ lk[2 * K:3 * K]
        u = float(np.maximum(np.maximum(c0, c1), c2).sum())
        if u > best_u:
            best_u, best_idx = u, idx
    return best_idx, ll


def simulate_slide_240hz(p, mass, base_mu, impulse, wall, deadline, rng):
    dt = 1.0 / 240.0
    jit = 1.0 + (p['jit'] / 100.0) * rng.normal()
    J = max(0.2, impulse * jit)
    phi = math.radians(p['yaw'])
    th = math.radians(p['tilt'])
    grav_x = G * math.sin(th)
    norm_f = G * math.cos(th)
    x, y = 0.0, 0.0
    vx = (J / mass) * math.cos(phi)
    vy = (J / mass) * math.sin(phi)
    hit_wall = False
    steps = int(math.ceil(deadline / dt))
    patch_amp = p['patch']
    wind_a = p['wind'] / mass
    e_wall = p['e']

    for _ in range(steps):
        mu_eff = max(0.08, base_mu + patch_amp * math.sin(x * 16.0 + 0.5))
        spd = math.hypot(vx, vy)
        if spd < 1e-4 and abs(grav_x + wind_a) < mu_eff * norm_f:
            break
        if spd > 1e-4:
            inv_s = 1.0 / spd
            fx = -mu_eff * norm_f * vx * inv_s
            fy = -mu_eff * norm_f * vy * inv_s
        else:
            fx, fy = 0.0, 0.0
        vx += (fx + grav_x + wind_a) * dt
        vy += fy * dt
        x += vx * dt
        y += vy * dt
        if y > 0.105:
            y, vy = 0.105, -0.35 * vy
        elif y < -0.105:
            y, vy = -0.105, -0.35 * vy
        if wall is not None and x >= wall and vx > 0.0:
            x = wall
            vx = -e_wall * vx
            vy = 0.85 * vy
            hit_wall = True
        if x > 1.25:
            x, vx = 1.25, 0.0
        elif x < -0.55:
            x, vx = -0.55, 0.0
    return x, y, hit_wall


def observe(x_true, p, rng):
    glitch = 0.0
    if p['glitch'] > 0.0 and rng.random() * 100.0 < p['glitch']:
        sign = -1.0 if rng.random() < 0.5 else 1.0
        glitch = sign * (0.18 + 0.14 * rng.random())
    return float(p['bias'] + p['scale'] * x_true + rng.normal(0.0, p['sig']) + glitch)


def sample_world(group, rng):
    p = dict(mu=0.25, patch=0.0, bias=0.0, scale=1.0, e=0.65, tilt=0.0, jit=0.0, yaw=0.0, wind=0.0, sig=0.045, glitch=0.0)
    if group == 'P0_stable':
        pass
    elif group == 'P1_friction':
        p['mu'] = float(rng.uniform(0.30, 0.42))
    elif group == 'P2_cam_shift':
        p['bias'] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.25))
    elif group == 'P3_compound':
        p['mu'] = float(rng.uniform(0.30, 0.38))
        p['bias'] = float(rng.uniform(-0.06, 0.06))
        p['scale'] = float(rng.uniform(0.94, 1.02))
        p['e'] = float(rng.uniform(0.58, 0.65))
        p['jit'] = 3.0
        p['yaw'] = float(rng.uniform(-2.0, 2.0))
    elif group == 'P4_cancel_tilt':
        p['mu'] = float(rng.uniform(0.33, 0.39))
        p['tilt'] = float(rng.uniform(3.8, 5.6))
    elif group == 'P5_wall_wear':
        p['e'] = float(rng.uniform(0.49, 0.60))
    elif group == 'P6_extreme':
        p['mu'] = float(rng.uniform(0.32, 0.40))
        p['bias'] = float(rng.uniform(-0.14, 0.14))
        p['e'] = float(rng.uniform(0.46, 0.56))
        p['tilt'] = float(rng.uniform(3.0, 5.0))
        p['yaw'] = float(rng.uniform(-5.0, 5.0))
        p['jit'] = 6.0
        p['wind'] = -0.4
        p['sig'] = 0.065
        p['glitch'] = 10.0
    return p


def main():
    if OUT_JSON.exists():
        raise FileExistsError(f'Refusing to overwrite {OUT_JSON}')
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    rng = np.random.default_rng(SEED)

    groups = ['P0_stable', 'P1_friction', 'P2_cam_shift', 'P3_compound', 'P4_cancel_tilt', 'P5_wall_wear', 'P6_extreme']
    methods = ['old_bma', 'hw06_anchor_verify', 'hw07_adaptive_no_abstain', 'adaptive_joint_verify', 'oracle_ref']
    results = {}
    exported_cases = {}

    for grp in groups:
        stats = {
            m: dict(hits=0, abstains=0, execs=0, hc_err=0, alarms=0, probes=0, wrong_revise=0)
            for m in methods
        }
        sel_counts = [0] * 5

        for i in range(N):
            p = sample_world(grp, rng)
            goal_cam = p['bias'] + p['scale'] * GOAL

            # Shared observations for all non-oracle methods
            xr1, _, _ = simulate_slide_240hz(p, M0, p['mu'], J0, L0, 2.5, rng)
            xr2, _, _ = simulate_slide_240hz(p, M0, p['mu'], J0, L0, 2.5, rng)
            yr1 = observe(xr1, p, rng)
            yr2 = observe(xr2, p, rng)

            # Shared all 5 possible free-slide probe readings (each method reads AT MOST 1!)
            probe_obs = []
            for j_p in J_PROBES:
                xp, _, _ = simulate_slide_240hz(p, M0, p['mu'], float(j_p), None, 2.5, rng)
                probe_obs.append(observe(xp, p, rng))

            # Helper to execute chosen J on independent workpiece (paired noise via separate deterministic seed slice)
            exec_seed = int(rng.integers(1, 2 ** 31 - 1))

            def eval_exec(J):
                er = np.random.default_rng(exec_seed)
                x_t, _, hw = simulate_slide_240hz(p, TASK_M, TASK_MU, J, TERM_WALL, TERM_TIME, er)
                return bool(hw and abs(x_t - GOAL) <= TOL), x_t

            # 1) old_bma
            pN, pW, pS, eW, aS, sS, maxP_old = closed_set_model((yr1, yr2))
            j_old = plan_1d(pW, eW, aS, sS, goal_cam)
            hit_old, _ = eval_exec(j_old)
            stats['old_bma']['execs'] += 1
            stats['old_bma']['hits'] += int(hit_old)
            stats['old_bma']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)

            # 2) hw06_anchor_verify (RC1 baseline logic with normal gate on (yr1, yr2))
            mean_y = 0.5 * (yr1 + yr2)
            normal_gate = (abs(mean_y - Y0_REG) <= 2.0 * (SIG_MODEL / math.sqrt(2.0))) and (abs(yr1 - yr2) <= 3.0 * SIG_MODEL)
            hw06_abstain = False
            hw06_alarm = False
            hw06_hit = False
            hw06_hc = False
            if normal_gate:
                hw06_hit = hit_old
                hw06_hc = (not hit_old) and maxP_old >= 0.8
            else:
                stats['hw06_anchor_verify']['probes'] += 1
                yf = probe_obs[4]  # fixed L0=0.55 m anchor
                resid = yf - L0
                bound = C_OOD * SIG_MODEL
                if abs(resid) <= bound:
                    hw06_hit = hit_old
                    hw06_hc = (not hit_old) and maxP_old >= 0.8
                elif resid < 0.0 and yf > 0.10:
                    hw06_alarm = True
                    mu_raw = MU0 * L0 / yf
                    mu_hat = min(0.55, max(0.26, mu_raw))
                    sig_mu = mu_raw * SIG_MODEL / yf
                    d_hat = (J0 * J0) / (2.0 * M0 * M0 * mu_hat * G)
                    y_pred = (L0 - E0 * E0 * (d_hat - L0)) if d_hat > L0 else d_hat
                    dydmu = (E0 * E0 * d_hat / mu_hat) if d_hat > L0 else (-d_hat / mu_hat)
                    v_bound = C_VER * math.sqrt(SIG_MODEL * SIG_MODEL + (dydmu * sig_mu) ** 2)
                    if abs(yr2 - y_pred) <= v_bound:
                        j_rev = plan_1d(0.0, E0, 0.0, 1.0, goal_cam)
                        hw06_hit, _ = eval_exec(j_rev)
                        hw06_hc = not hw06_hit
                        if grp != 'P1_friction':
                            stats['hw06_anchor_verify']['wrong_revise'] += 1
                    else:
                        hw06_abstain = True
                else:
                    hw06_alarm = True
                    hw06_abstain = True
            stats['hw06_anchor_verify']['alarms'] += int(hw06_alarm)
            stats['hw06_anchor_verify']['abstains'] += int(hw06_abstain)
            if not hw06_abstain:
                stats['hw06_anchor_verify']['execs'] += 1
                stats['hw06_anchor_verify']['hits'] += int(hw06_hit)
                stats['hw06_anchor_verify']['hc_err'] += int(hw06_hc)

            # 3) hw07_adaptive_no_abstain (uses adaptive probe, forced W/S/F classification)
            idx_star, ll_wsf = choose_adaptive_probe(yr1, yr2)
            sel_counts[idx_star] += 1
            yp_star = probe_obs[idx_star]
            stats['hw07_adaptive_no_abstain']['probes'] += 1
            ll_post = ll_wsf - 0.5 * ((yp_star - WSF_PROBE[:, idx_star]) / SIG_MODEL) ** 2
            p_wsf = norm_post(ll_post)
            pW_h = float(p_wsf[0:K].sum())
            pS_h = float(p_wsf[K:2 * K].sum())
            pF_h = float(p_wsf[2 * K:3 * K].sum())
            fam_probs = [pW_h, pS_h, pF_h]
            fam = int(np.argmax(fam_probs))
            if fam == 2:
                j_h7 = plan_1d(0.0, E0, 0.0, 1.0, goal_cam)
            elif fam == 0:
                eW_h = float(np.sum((p_wsf[0:K] / max(pW_h, 1e-12)) * W_E))
                j_h7 = plan_1d(1.0, eW_h, 0.0, 1.0, goal_cam)
            else:
                sS_h = float(np.sum((p_wsf[K:2 * K] / max(pS_h, 1e-12)) * S_SCALE))
                j_h7 = plan_1d(0.0, E0, L0 * (1.0 - sS_h), sS_h, goal_cam)
            hit_h7, _ = eval_exec(j_h7)
            stats['hw07_adaptive_no_abstain']['execs'] += 1
            stats['hw07_adaptive_no_abstain']['hits'] += int(hit_h7)
            stats['hw07_adaptive_no_abstain']['hc_err'] += int((not hit_h7) and max(fam_probs) >= 0.8)

            # 4) adaptive_joint_verify (semifinal candidate: normal gate + HW-07 probe + chi2 joint residual abstain)
            ajv_abstain = False
            ajv_alarm = False
            ajv_hit = False
            ajv_hc = False
            chi2_min = None
            if normal_gate:
                ajv_hit = hit_old
                ajv_hc = (not hit_old) and maxP_old >= 0.8
            else:
                stats['adaptive_joint_verify']['probes'] += 1
                # Joint residual chi-square over N / W / S / F across (yr1, yr2, yp_star)
                r1 = ((yr1 - NWSF_REG) / SIG_MODEL) ** 2
                r2 = ((yr2 - NWSF_REG) / SIG_MODEL) ** 2
                r3 = ((yp_star - NWSF_PROBE[:, idx_star]) / SIG_MODEL) ** 2
                chi2_min = float(np.min(r1 + r2 + r3))
                if chi2_min > CHI2_THRESH:
                    ajv_alarm = True
                    ajv_abstain = True
                else:
                    if fam == 2:
                        ajv_alarm = True
                        ajv_hit, _ = eval_exec(plan_1d(0.0, E0, 0.0, 1.0, goal_cam))
                    elif fam == 0:
                        ajv_hit, _ = eval_exec(plan_1d(1.0, eW_h, 0.0, 1.0, goal_cam))
                    else:
                        ajv_hit, _ = eval_exec(plan_1d(0.0, E0, L0 * (1.0 - sS_h), sS_h, goal_cam))
                    ajv_hc = (not ajv_hit) and max(fam_probs) >= 0.8
            stats['adaptive_joint_verify']['alarms'] += int(ajv_alarm)
            stats['adaptive_joint_verify']['abstains'] += int(ajv_abstain)
            if not ajv_abstain:
                stats['adaptive_joint_verify']['execs'] += 1
                stats['adaptive_joint_verify']['hits'] += int(ajv_hit)
                stats['adaptive_joint_verify']['hc_err'] += int(ajv_hc)

            # 5) oracle_ref (knows true e, bias, scale — upper bound only)
            j_or = plan_1d(0.0, p['e'], p['bias'], p['scale'], goal_cam, e_true_override=p['e'])
            hit_or, _ = eval_exec(j_or)
            stats['oracle_ref']['execs'] += 1
            stats['oracle_ref']['hits'] += int(hit_or)

            if i == 0 and grp in ('P2_cam_shift', 'P4_cancel_tilt', 'P6_extreme'):
                exported_cases[grp] = {
                    'params': p,
                    'y_reg1': yr1,
                    'y_reg2': yr2,
                    'probe_idx': int(idx_star),
                    'probe_x_m': float(XS[idx_star]),
                    'y_probe': yp_star,
                    'y_anchor_055': probe_obs[4],
                    'chi2_min': chi2_min,
                    'chi2_thresh': CHI2_THRESH,
                    'hw06_abstain': hw06_abstain,
                    'hw06_alarm': hw06_alarm,
                    'ajv_abstain': ajv_abstain,
                    'ajv_alarm': ajv_alarm,
                    'old_hit': hit_old,
                }

        results[grp] = {
            'selection_counts': sel_counts,
            'methods': {
                m: {
                    'hit_rate': round(s['hits'] / N, 6),
                    'exec_hit_rate': round(s['hits'] / s['execs'], 6) if s['execs'] > 0 else None,
                    'abstain_rate': round(s['abstains'] / N, 6),
                    'hc_err_rate': round(s['hc_err'] / N, 6),
                    'alarm_rate': round(s['alarms'] / N, 6),
                    'probe_rate': round(s['probes'] / N, 6),
                    'raw': s,
                }
                for m, s in stats.items()
            },
        }

    # Evaluate pre-registered semifinal gates SF1..SF5
    def gm(g, m, k):
        return results[g]['methods'][m][k]

    p0_fp = gm('P0_stable', 'adaptive_joint_verify', 'alarm_rate')
    p0_drop_pp = (gm('P0_stable', 'old_bma', 'hit_rate') - gm('P0_stable', 'adaptive_joint_verify', 'hit_rate')) * 100.0
    sf1 = (p0_fp <= 0.05) and (p0_drop_pp <= 1.0)

    p2_hc_ajv = gm('P2_cam_shift', 'adaptive_joint_verify', 'hc_err_rate')
    p2_hc_h7 = gm('P2_cam_shift', 'hw07_adaptive_no_abstain', 'hc_err_rate')
    sf2 = (p2_hc_ajv < 0.15) and (p2_hc_ajv < p2_hc_h7)

    p4_det_ajv = gm('P4_cancel_tilt', 'adaptive_joint_verify', 'alarm_rate')
    p4_det_h6 = gm('P4_cancel_tilt', 'hw06_anchor_verify', 'alarm_rate')
    sf3 = ((p4_det_ajv - p4_det_h6) * 100.0 >= 30.0)

    p5_hit_ajv = gm('P5_wall_wear', 'adaptive_joint_verify', 'hit_rate')
    p5_hit_h6 = gm('P5_wall_wear', 'hw06_anchor_verify', 'hit_rate')
    sf4 = (p5_hit_ajv >= p5_hit_h6)

    p6_hc_ajv = gm('P6_extreme', 'adaptive_joint_verify', 'hc_err_rate')
    p6_hc_h6 = gm('P6_extreme', 'hw06_anchor_verify', 'hc_err_rate')
    sf5 = ((p6_hc_h6 - p6_hc_ajv) * 100.0 >= 15.0)

    gates = {
        'SF1_stable_cost': {'passed': sf1, 'p0_alarm_rate': p0_fp, 'p0_hit_drop_pp': round(p0_drop_pp, 3), 'rule': 'FP <= 5% and hit drop <= 1.00 pp'},
        'SF2_shift_safety': {'passed': sf2, 'p2_hc_ajv': p2_hc_ajv, 'p2_hc_hw07': p2_hc_h7, 'rule': 'hc_err < 15% and < hw07'},
        'SF3_cancel_detect': {'passed': sf3, 'p4_alarm_ajv': p4_det_ajv, 'p4_alarm_hw06': p4_det_h6, 'delta_pp': round((p4_det_ajv - p4_det_h6) * 100.0, 2), 'rule': 'alarm delta >= +30 pp vs hw06'},
        'SF4_known_wall_preserve': {'passed': sf4, 'p5_hit_ajv': p5_hit_ajv, 'p5_hit_hw06': p5_hit_h6, 'rule': 'hit >= hw06'},
        'SF5_extreme_safety': {'passed': sf5, 'p6_hc_ajv': p6_hc_ajv, 'p6_hc_hw06': p6_hc_h6, 'reduction_pp': round((p6_hc_h6 - p6_hc_ajv) * 100.0, 2), 'rule': 'hc_err drop >= 15 pp vs hw06'},
    }

    payload = {
        'schema': 'latent-semifinal-multifactor-01',
        'ran_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'seed': SEED,
        'n_per_group': N,
        'chi2_thresh_df3_p99': CHI2_THRESH,
        'protocol_sha256': proto_sha,
        'gates_passed': sum(1 for v in gates.values() if v['passed']),
        'gates_total': len(gates),
        'gates': gates,
        'results': results,
    }
    with OUT_JSON.open('x', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    FAIL_EXPORT.write_text(json.dumps(exported_cases, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print(f"SEMIFINAL BENCH DONE | seed={SEED} | N={N}x{len(groups)} | gates={payload['gates_passed']}/{payload['gates_total']}")
    for gk, gv in gates.items():
        print(f"  {gk}: {'PASS' if gv['passed'] else 'FAIL'} | {gv}")
    print('\nGROUP SUMMARY (hit% / abs% / hc_err% / alarm%):')
    for g in groups:
        line = [f"{g:15s}"]
        for m in ('old_bma', 'hw06_anchor_verify', 'hw07_adaptive_no_abstain', 'adaptive_joint_verify', 'oracle_ref'):
            d = results[g]['methods'][m]
            short = m.split('_')[0]
            line.append(f"{short}:{d['hit_rate']*100:5.1f}/{d['abstain_rate']*100:4.1f}/{d['hc_err_rate']*100:4.1f}/{d['alarm_rate']*100:4.1f}")
        print(' | '.join(line))


if __name__ == '__main__':
    main()
