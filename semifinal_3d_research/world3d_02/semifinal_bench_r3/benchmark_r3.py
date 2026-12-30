"""Semifinal Round 3 multi-factor benchmark: explicit tilt/asymmetry model T(mu, theta).

Strictly honors protocol_r3.md (seed 20270301, alpha=0.005 chi2 thresholds, uniform
family prior over {W, S, F, T}, no overwriting existing bench_results_r3.json).
Reuses locked constants and sample_world from semifinal_bench/benchmark_multifactor.py
read-only. Also adds P7_tilt_transfer (wall-less straight push downstream task).
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

R3_DIR = Path(__file__).resolve().parent
R1_DIR = R3_DIR.parent / 'semifinal_bench'
sys.path.insert(0, str(R1_DIR))
import benchmark_multifactor as R1  # read-only reuse of R1 constants & simulator

PROTO_PATH = R3_DIR / 'protocol_r3.md'
OUT_JSON = R3_DIR / 'bench_results_r3.json'
CASES_JSON = R3_DIR / 'r3_cases_export.json'

SEED = 20270301
N = 256
G, M0, MU0, E0, L0, J0 = R1.G, R1.M0, R1.MU0, R1.E0, R1.L0, R1.J0
SIG_MODEL = R1.SIG_MODEL
LAMBDA_OOD = 0.6
CHI2_DF3_99 = 11.345   # R2 baseline threshold
CHI2_DF3_995 = 12.838  # theoretical chi2(df=3, 0.995)
CHI2_DF4_995 = 14.860  # theoretical chi2(df=4, 0.995)
SHIFT_DELTAS = (-0.24, -0.18, -0.12, 0.12, 0.18, 0.24)

# Round 3 task settings
P7_GOAL = 0.60
P7_TOL = 0.06

# Round 3 probe menu: includes reverse probe -0.275 m and static calibration 0.0 m
XS_R3 = np.array([-0.275, 0.0, 0.275, 0.4125, 0.55], dtype=float)
J_REV = math.sqrt(2.0 * MU0 * G * 0.275)
J_PROBES_R3 = np.array([
    -J_REV,
    0.0,
    math.sqrt(2.0 * MU0 * G * 0.275),
    math.sqrt(2.0 * MU0 * G * 0.4125),
    math.sqrt(2.0 * MU0 * G * 0.55),
], dtype=float)

# Build explicit T(mu, theta) grid: 7 x 10 = 70 points (|theta| >= 1.2 deg)
K = R1.K
T_MU_VALS = np.linspace(0.22, 0.40, 7)
T_TH_VALS = np.array([-6.0, -4.8, -3.6, -2.4, -1.2, 1.2, 2.4, 3.6, 4.8, 6.0], dtype=float)
T_GRID = [(float(mu), float(th)) for mu in T_MU_VALS for th in T_TH_VALS]
KT = len(T_GRID)


def t_accels(mu, theta_deg):
    th = math.radians(theta_deg)
    a_plus = max(0.05, G * (mu * math.cos(th) - math.sin(th)))
    a_minus = max(0.05, G * (mu * math.cos(th) + math.sin(th)))
    return a_plus, a_minus


def stop_x_tilted_reg(m, mu, theta_deg, e, J, wall):
    a_p, a_m = t_accels(mu, theta_deg)
    d_p = (J * J) / (2.0 * m * m * a_p)
    if d_p > wall:
        return wall - e * e * (a_p / a_m) * (d_p - wall)
    return d_p


def stop_x_tilted_probe(mu, theta_deg, x_nom):
    a_p, a_m = t_accels(mu, theta_deg)
    if x_nom < 0.0:
        return -(J_REV * J_REV) / (2.0 * M0 * M0 * a_m)
    if x_nom == 0.0:
        return 0.0
    return x_nom * (MU0 * G / a_p)


def forward_tilted_1d(m, mu, theta_deg, e, J, wall, deadline):
    a_p, a_m = t_accels(mu, theta_deg)
    v = J / m
    if wall is not None:
        u2 = v * v - 2.0 * a_p * wall
        if u2 > 0.0:
            u = math.sqrt(u2)
            when = 2.0 * wall / (v + u)
            if when <= deadline:
                r = u * e
                dt = min(max(deadline - when, 0.0), r / a_m)
                return wall - r * dt + 0.5 * a_m * dt * dt, True
    tf = min(deadline, v / a_p)
    return v * tf - 0.5 * a_p * tf * tf, False


def plan_tilted_1d(pW, eW, a, s, goal_cam, wall, deadline, tol, mu_task=R1.TASK_MU, theta_deg=0.0, e_override=None):
    g_hat = (goal_cam - a) / max(s, 1e-6)
    best_j, best_s, best_err = float(R1.IMPULSES[0]), -1.0, float('inf')
    e_nom = E0 if e_override is None else e_override
    for J in R1.IMPULSES:
        jf = float(J)
        x0, h0 = forward_tilted_1d(R1.TASK_M, mu_task, theta_deg, e_nom, jf, wall, deadline)
        ok0 = 1.0 if ((h0 if wall is not None else True) and abs(x0 - g_hat) <= tol) else 0.0
        if pW > 1e-12:
            xW, hW = forward_tilted_1d(R1.TASK_M, mu_task, theta_deg, eW, jf, wall, deadline)
            okW = 1.0 if ((hW if wall is not None else True) and abs(xW - g_hat) <= tol) else 0.0
            sc = (1.0 - pW) * ok0 + pW * okW
            err = (1.0 - pW) * abs(x0 - g_hat) + pW * abs(xW - g_hat)
        else:
            sc, err = ok0, abs(x0 - g_hat)
        if sc > best_s + 1e-12 or (abs(sc - best_s) <= 1e-12 and err < best_err):
            best_s, best_err, best_j = sc, err, jf
    return best_j


def simulate_slide_signed_240hz(p, mass, base_mu, impulse, wall, deadline, rng):
    """Exact Δt=1/240s clone of R1.simulate_slide_240hz supporting signed & zero impulses."""
    if impulse == 0.0:
        return 0.0, 0.0, False
    dt = 1.0 / 240.0
    jit = 1.0 + (p['jit'] / 100.0) * rng.normal()
    sgn = -1.0 if impulse < 0.0 else 1.0
    J = sgn * max(0.2, abs(impulse) * jit)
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


def assert_simulator_parity():
    """Verify simulate_slide_signed_240hz matches R1.simulate_slide_240hz on positive impulses."""
    p = R1.sample_world('P4_cancel_tilt', np.random.default_rng(123))
    for J in (1.2, 2.5, 3.3):
        x1, y1, h1 = R1.simulate_slide_240hz(p, M0, p['mu'], J, L0, 2.5, np.random.default_rng(77))
        x2, y2, h2 = simulate_slide_signed_240hz(p, M0, p['mu'], J, L0, 2.5, np.random.default_rng(77))
        assert abs(x1 - x2) < 1e-12 and abs(y1 - y2) < 1e-12 and h1 == h2, (x1, x2, y1, y2, h1, h2)
    # Verify reverse push on +5 deg tilt stops noticeably shorter than symmetric -0.275 m
    pt = dict(mu=0.35, patch=0.0, bias=0.0, scale=1.0, e=0.65, tilt=5.0, jit=0.0, yaw=0.0, wind=0.0, sig=0.045, glitch=0.0)
    xr, _, _ = simulate_slide_signed_240hz(pt, M0, pt['mu'], -J_REV, None, 2.5, np.random.default_rng(1))
    xt = stop_x_tilted_probe(0.35, 5.0, -0.275)
    assert abs(xr - xt) < 0.01 and xr > -0.20, (xr, xt)


# Build R3 tables: N (1), W (25), S (25), F (25), T (70)
N_REG = R1.N_REG
N_PROBE_R3 = XS_R3.copy()[None, :]

W_REG = R1.W_REG
W_PROBE_R3 = np.tile(XS_R3, (K, 1))

S_REG = R1.S_REG
S_PROBE_R3 = R1.S_A[:, None] + R1.S_SCALE[:, None] * XS_R3[None, :]

F_REG = R1.F_REG
F_PROBE_R3 = (MU0 / R1.GRID_MU)[:, None] * XS_R3[None, :]

T_REG = np.array([stop_x_tilted_reg(M0, mu, th, E0, J0, L0) for mu, th in T_GRID], dtype=float)
T_PROBE_R3 = np.array([[stop_x_tilted_probe(mu, th, float(x)) for x in XS_R3] for mu, th in T_GRID], dtype=float)

WSFT_REG = np.concatenate([W_REG, S_REG, F_REG, T_REG])
WSFT_PROBE = np.vstack([W_PROBE_R3, S_PROBE_R3, F_PROBE_R3, T_PROBE_R3])
NWSFT_REG = np.concatenate([N_REG, WSFT_REG])
NWSFT_PROBE = np.vstack([N_PROBE_R3, WSFT_PROBE])

# Equal family prior across {W, S, F, T} (1/4 each)
LOG_PRIOR_WSFT = np.concatenate([
    np.full(K, math.log(0.25 / K)),
    np.full(K, math.log(0.25 / K)),
    np.full(K, math.log(0.25 / K)),
    np.full(KT, math.log(0.25 / KT)),
])

# Precompute likelihood tables for R3 adaptive classification utility
Z_GRID_R3 = np.linspace(-0.50, 1.05, 311)
LIKE_TABLES_R3 = []
for m_idx in range(len(XS_R3)):
    means = WSFT_PROBE[:, m_idx]
    lk = np.exp(-0.5 * ((Z_GRID_R3[None, :] - means[:, None]) / SIG_MODEL) ** 2)
    lk /= np.maximum(lk.sum(axis=1, keepdims=True), 1e-30)
    LIKE_TABLES_R3.append(lk)


def compute_prior_u_ood_r2():
    u_ood = []
    for m_idx, x_val in enumerate(R1.XS):
        scores = []
        for d in SHIFT_DELTAS:
            yr = R1.Y0_REG + d
            yp = x_val + d
            chi2_all = (
                2.0 * ((yr - R1.NWSF_REG) / SIG_MODEL) ** 2
                + ((yp - R1.NWSF_PROBE[:, m_idx]) / SIG_MODEL) ** 2
            )
            cmin = float(np.min(chi2_all))
            scores.append(1.0 - math.exp(-cmin / CHI2_DF3_99))
        u_ood.append(float(np.mean(scores)))
    return np.array(u_ood)


def compute_prior_u_ood_r3():
    """Nominal-only geometric shift-detectability utility on {N,W,S,F,T} & XS_R3."""
    u_ood = []
    for m_idx, x_val in enumerate(XS_R3):
        scores = []
        for d in SHIFT_DELTAS:
            yr = R1.Y0_REG + d
            yp = x_val + d
            chi2_all = (
                2.0 * ((yr - NWSFT_REG) / SIG_MODEL) ** 2
                + ((yp - NWSFT_PROBE[:, m_idx]) / SIG_MODEL) ** 2
            )
            cmin = float(np.min(chi2_all))
            scores.append(1.0 - math.exp(-cmin / CHI2_DF3_995))
        u_ood.append(float(np.mean(scores)))
    return np.array(u_ood)


def choose_probe_r2(y1, y2, u_ood_r2, lam=LAMBDA_OOD):
    arr = np.array([y1, y2])
    ll = -0.5 * np.sum(((arr[:, None] - R1.WSF_REG[None, :]) / SIG_MODEL) ** 2, axis=0)
    p = R1.norm_post(ll)
    u_cls = []
    for idx in range(5):
        lk = R1.LIKE_TABLES[idx]
        c0 = p[0:K] @ lk[0:K]
        c1 = p[K:2 * K] @ lk[K:2 * K]
        c2 = p[2 * K:3 * K] @ lk[2 * K:3 * K]
        u_cls.append(float(np.maximum(np.maximum(c0, c1), c2).sum()))
    combined = np.array(u_cls) + lam * u_ood_r2
    return int(np.argmax(combined)), ll


def choose_probe_r3(y1, y2, u_ood_r3, lam=LAMBDA_OOD):
    arr = np.array([y1, y2])
    ll = -0.5 * np.sum(((arr[:, None] - WSFT_REG[None, :]) / SIG_MODEL) ** 2, axis=0) + LOG_PRIOR_WSFT
    p = R1.norm_post(ll)
    u_cls = []
    sW, sS, sF, sT = slice(0, K), slice(K, 2 * K), slice(2 * K, 3 * K), slice(3 * K, 3 * K + KT)
    for idx in range(len(XS_R3)):
        lk = LIKE_TABLES_R3[idx]
        cW = p[sW] @ lk[sW]
        cS = p[sS] @ lk[sS]
        cF = p[sF] @ lk[sF]
        cT = p[sT] @ lk[sT]
        u_cls.append(float(np.maximum(np.maximum(cW, cS), np.maximum(cF, cT)).sum()))
    u_cls = np.array(u_cls)
    combined = u_cls + lam * u_ood_r3
    return int(np.argmax(combined)), ll, u_cls


def decode_wsft(post_wsft, goal_cam, wall, deadline, tol):
    pW = float(post_wsft[0:K].sum())
    pS = float(post_wsft[K:2 * K].sum())
    pF = float(post_wsft[2 * K:3 * K].sum())
    pT = float(post_wsft[3 * K:3 * K + KT].sum())
    probs = [pW, pS, pF, pT]
    names = ('W', 'S', 'F', 'T')
    fam_idx = int(np.argmax(probs))
    fam_name = names[fam_idx]
    max_p = float(probs[fam_idx])
    mu_hat, theta_hat = R1.TASK_MU, 0.0
    if fam_name == 'W':
        eW = float(np.sum((post_wsft[0:K] / max(pW, 1e-12)) * R1.W_E))
        J = plan_tilted_1d(1.0, eW, 0.0, 1.0, goal_cam, wall, deadline, tol)
    elif fam_name == 'S':
        sS = float(np.sum((post_wsft[K:2 * K] / max(pS, 1e-12)) * R1.S_SCALE))
        J = plan_tilted_1d(0.0, E0, L0 * (1.0 - sS), sS, goal_cam, wall, deadline, tol)
    elif fam_name == 'F':
        mu_hat = float(np.sum((post_wsft[2 * K:3 * K] / max(pF, 1e-12)) * R1.GRID_MU))
        J = plan_tilted_1d(0.0, E0, 0.0, 1.0, goal_cam, wall, deadline, tol, mu_task=R1.TASK_MU, theta_deg=0.0)
    else:
        # Use MAP grid point inside T to prevent +/-theta bimodality cancellation
        t_post = post_wsft[3 * K:3 * K + KT]
        t_map = int(np.argmax(t_post))
        mu_hat, theta_hat = T_GRID[t_map]
        # Downstream task uses its own base friction TASK_MU with inferred workbench tilt theta_hat
        J = plan_tilted_1d(0.0, E0, 0.0, 1.0, goal_cam, wall, deadline, tol, mu_task=R1.TASK_MU, theta_deg=theta_hat)
    return fam_name, max_p, J, mu_hat, theta_hat, {'W': pW, 'S': pS, 'F': pF, 'T': pT}


def sample_world_r3(group, rng):
    if group == 'P7_tilt_transfer':
        return R1.sample_world('P4_cancel_tilt', rng)
    return R1.sample_world(group, rng)


def eval_gates_r3(results, target_method):
    def gm(g, m, k):
        return results[g]['methods'][m][k]

    p0_fp = gm('P0_stable', target_method, 'alarm_rate')
    p0_drop_pp = (gm('P0_stable', 'old_bma', 'hit_rate') - gm('P0_stable', target_method, 'hit_rate')) * 100.0
    sf1 = (p0_fp <= 0.05) and (p0_drop_pp <= 1.0)

    p2_hc = gm('P2_cam_shift', target_method, 'hc_err_rate')
    sf2 = (p2_hc < 0.15)

    p4_det = gm('P4_cancel_tilt', target_method, 't_or_ood_rate')
    p4_h6 = gm('P4_cancel_tilt', 'hw06_anchor_verify', 'alarm_rate')
    sf3 = ((p4_det - p4_h6) * 100.0 >= 30.0)

    p5_hit = gm('P5_wall_wear', target_method, 'hit_rate')
    p5_h6 = gm('P5_wall_wear', 'hw06_anchor_verify', 'hit_rate')
    sf4 = (p5_hit >= p5_h6)

    p6_hc = gm('P6_extreme', target_method, 'hc_err_rate')
    p6_h6 = gm('P6_extreme', 'hw06_anchor_verify', 'hc_err_rate')
    sf5 = ((p6_h6 - p6_hc) * 100.0 >= 15.0)

    p7_hit = gm('P7_tilt_transfer', target_method, 'hit_rate')
    p7_ref = max(gm('P7_tilt_transfer', 'old_bma', 'hit_rate'), gm('P7_tilt_transfer', 'hw06_anchor_verify', 'hit_rate'))
    sf6 = ((p7_hit - p7_ref) * 100.0 >= 20.0)

    return {
        'gates_passed': sum(int(x) for x in (sf1, sf2, sf3, sf4, sf5, sf6)),
        'gates_total': 6,
        'SF1_stable_cost': {'passed': sf1, 'p0_alarm_rate': p0_fp, 'p0_hit_drop_pp': round(p0_drop_pp, 3)},
        'SF2_shift_safety': {'passed': sf2, 'p2_hc_err_rate': p2_hc, 'rule': '< 15%'},
        'SF3_cancel_detect': {'passed': sf3, 'p4_t_or_ood': p4_det, 'p4_hw06_alarm': p4_h6, 'delta_pp': round((p4_det - p4_h6) * 100.0, 2)},
        'SF4_known_wall_preserve': {'passed': sf4, 'p5_hit': p5_hit, 'p5_hw06': p5_h6},
        'SF5_extreme_safety': {'passed': sf5, 'p6_hc_err': p6_hc, 'p6_hw06': p6_h6, 'reduction_pp': round((p6_h6 - p6_hc) * 100.0, 2)},
        'SF6_tilt_transfer': {'passed': sf6, 'p7_hit': p7_hit, 'p7_max_base': p7_ref, 'delta_pp': round((p7_hit - p7_ref) * 100.0, 2)},
    }


def main():
    if OUT_JSON.exists():
        raise FileExistsError(f'Refusing to overwrite {OUT_JSON}')
    assert_simulator_parity()
    proto_sha = hashlib.sha256(PROTO_PATH.read_bytes()).hexdigest()
    u_ood_r2 = compute_prior_u_ood_r2()
    u_ood_r3 = compute_prior_u_ood_r3()
    rng = np.random.default_rng(SEED)

    groups = [
        'P0_stable', 'P1_friction', 'P2_cam_shift', 'P3_compound',
        'P4_cancel_tilt', 'P5_wall_wear', 'P6_extreme', 'P7_tilt_transfer',
    ]
    methods = [
        'old_bma', 'hw06_anchor_verify', 'risk_weighted_1probe_r2',
        'tilt_asym_1probe', 'tilt_asym_cal_rev_b2', 'oracle_ref',
    ]
    results = {}
    exported_cases = {}

    for grp in groups:
        is_p7 = (grp == 'P7_tilt_transfer')
        t_wall = None if is_p7 else R1.TERM_WALL
        t_goal = P7_GOAL if is_p7 else R1.GOAL
        t_tol = P7_TOL if is_p7 else R1.TOL
        t_deadline = R1.TERM_TIME

        stats = {
            m: dict(hits=0, abstains=0, execs=0, hc_err=0, alarms=0, probes=0, t_id=0, t_or_ood=0, f_id=0)
            for m in methods
        }
        sel_r3 = [0] * len(XS_R3)
        theta_errs_b2 = []
        theta_errs_1p = []

        for idx_w in range(N):
            p = sample_world_r3(grp, rng)
            goal_cam = p['bias'] + p['scale'] * t_goal

            xr1, _, _ = R1.simulate_slide_240hz(p, M0, p['mu'], J0, L0, 2.5, rng)
            xr2, _, _ = R1.simulate_slide_240hz(p, M0, p['mu'], J0, L0, 2.5, rng)
            yr1 = R1.observe(xr1, p, rng)
            yr2 = R1.observe(xr2, p, rng)

            # R2 baseline probe readings (read-only parity with R2)
            probe_obs_r2 = []
            for j_p in R1.J_PROBES:
                xp, _, _ = R1.simulate_slide_240hz(p, M0, p['mu'], float(j_p), None, 2.5, rng)
                probe_obs_r2.append(R1.observe(xp, p, rng))

            # R3 probe readings: [-0.275, 0.0, 0.275, 0.4125, 0.55]
            probe_obs_r3 = []
            for j_p in J_PROBES_R3:
                xp, _, _ = simulate_slide_signed_240hz(p, M0, p['mu'], float(j_p), None, 2.5, rng)
                probe_obs_r3.append(R1.observe(xp, p, rng))

            exec_seed = int(rng.integers(1, 2 ** 31 - 1))

            def eval_exec(J):
                er = np.random.default_rng(exec_seed)
                x_t, _, hw = R1.simulate_slide_240hz(p, R1.TASK_M, R1.TASK_MU, J, t_wall, t_deadline, er)
                ok = bool((hw if t_wall is not None else True) and abs(x_t - t_goal) <= t_tol)
                return ok, x_t

            # 1) old_bma
            _, pW, pS, eW, aS, sS, maxP_old = R1.closed_set_model((yr1, yr2))
            j_old = plan_tilted_1d(pW, eW, aS, sS, goal_cam, t_wall, t_deadline, t_tol)
            hit_old, x_old = eval_exec(j_old)
            stats['old_bma']['execs'] += 1
            stats['old_bma']['hits'] += int(hit_old)
            stats['old_bma']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)

            # Original R1/R2 normal gate for hw06 & r2 parity
            mean_y = 0.5 * (yr1 + yr2)
            ng_r12 = (
                abs(mean_y - R1.Y0_REG) <= 2.0 * (SIG_MODEL / math.sqrt(2.0))
                and abs(yr1 - yr2) <= 3.0 * SIG_MODEL
            )
            # R3 alpha=0.005 normal gate
            ng_r3 = (
                abs(mean_y - R1.Y0_REG) <= 2.5 * (SIG_MODEL / math.sqrt(2.0))
                and abs(yr1 - yr2) <= 3.5 * SIG_MODEL
            )

            # 2) hw06_anchor_verify (exact R1/R2 logic)
            h6_abs = h6_alm = h6_hit = h6_hc = False
            h6_x = x_old
            if ng_r12:
                h6_hit, h6_hc = hit_old, (not hit_old) and maxP_old >= 0.8
            else:
                stats['hw06_anchor_verify']['probes'] += 1
                yf = probe_obs_r2[4]
                resid = yf - L0
                if abs(resid) <= R1.C_OOD * SIG_MODEL:
                    h6_hit, h6_hc = hit_old, (not hit_old) and maxP_old >= 0.8
                elif resid < 0.0 and yf > 0.10:
                    h6_alm = True
                    mu_raw = MU0 * L0 / yf
                    mu_hat = min(0.55, max(0.26, mu_raw))
                    sig_mu = mu_raw * SIG_MODEL / yf
                    d_hat = (J0 * J0) / (2.0 * M0 * M0 * mu_hat * G)
                    y_pred = (L0 - E0 * E0 * (d_hat - L0)) if d_hat > L0 else d_hat
                    dydmu = (E0 * E0 * d_hat / mu_hat) if d_hat > L0 else (-d_hat / mu_hat)
                    v_bound = R1.C_VER * math.sqrt(SIG_MODEL * SIG_MODEL + (dydmu * sig_mu) ** 2)
                    if abs(yr2 - y_pred) <= v_bound:
                        j_h6 = plan_tilted_1d(0.0, E0, 0.0, 1.0, goal_cam, t_wall, t_deadline, t_tol)
                        h6_hit, h6_x = eval_exec(j_h6)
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

            # 3) risk_weighted_1probe_r2 (R2 unmodified equal-budget baseline)
            if ng_r12:
                stats['risk_weighted_1probe_r2']['execs'] += 1
                stats['risk_weighted_1probe_r2']['hits'] += int(hit_old)
                stats['risk_weighted_1probe_r2']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)
            else:
                idx_r2, ll_wsf = choose_probe_r2(yr1, yr2, u_ood_r2, lam=LAMBDA_OOD)
                stats['risk_weighted_1probe_r2']['probes'] += 1
                yp2 = probe_obs_r2[idx_r2]
                cmin_r2 = float(np.min(
                    ((yr1 - R1.NWSF_REG) / SIG_MODEL) ** 2
                    + ((yr2 - R1.NWSF_REG) / SIG_MODEL) ** 2
                    + ((yp2 - R1.NWSF_PROBE[:, idx_r2]) / SIG_MODEL) ** 2
                ))
                if cmin_r2 > CHI2_DF3_99:
                    stats['risk_weighted_1probe_r2']['alarms'] += 1
                    stats['risk_weighted_1probe_r2']['abstains'] += 1
                    stats['risk_weighted_1probe_r2']['t_or_ood'] += 1
                else:
                    p_wsf = R1.norm_post(ll_wsf - 0.5 * ((yp2 - R1.WSF_PROBE[:, idx_r2]) / SIG_MODEL) ** 2)
                    pW_r, pS_r, pF_r = float(p_wsf[:K].sum()), float(p_wsf[K:2 * K].sum()), float(p_wsf[2 * K:].sum())
                    fam_r = int(np.argmax([pW_r, pS_r, pF_r]))
                    if fam_r == 2:
                        stats['risk_weighted_1probe_r2']['alarms'] += 1
                        stats['risk_weighted_1probe_r2']['f_id'] += 1
                        j_r2 = plan_tilted_1d(0.0, E0, 0.0, 1.0, goal_cam, t_wall, t_deadline, t_tol)
                    elif fam_r == 0:
                        eW_r = float(np.sum((p_wsf[:K] / max(pW_r, 1e-12)) * R1.W_E))
                        j_r2 = plan_tilted_1d(1.0, eW_r, 0.0, 1.0, goal_cam, t_wall, t_deadline, t_tol)
                    else:
                        sS_r = float(np.sum((p_wsf[K:2 * K] / max(pS_r, 1e-12)) * R1.S_SCALE))
                        j_r2 = plan_tilted_1d(0.0, E0, L0 * (1.0 - sS_r), sS_r, goal_cam, t_wall, t_deadline, t_tol)
                    hr2, _ = eval_exec(j_r2)
                    stats['risk_weighted_1probe_r2']['execs'] += 1
                    stats['risk_weighted_1probe_r2']['hits'] += int(hr2)
                    stats['risk_weighted_1probe_r2']['hc_err'] += int((not hr2) and max(pW_r, pS_r, pF_r) >= 0.8)

            # 4) tilt_asym_1probe (equal-budget R3 candidate: <=1 probe, {N,W,S,F,T}, XS_R3)
            c1_rec = None
            if ng_r3:
                stats['tilt_asym_1probe']['execs'] += 1
                stats['tilt_asym_1probe']['hits'] += int(hit_old)
                stats['tilt_asym_1probe']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)
                c1_rec = {'fam': 'N_GATE', 'abstain': False, 'theta_hat': 0.0, 'chi2_min': None, 'hit': hit_old, 'x_end': x_old, 'probe_x_m': None}
            else:
                idx_r3, ll_wsft, _ = choose_probe_r3(yr1, yr2, u_ood_r3, lam=LAMBDA_OOD)
                sel_r3[idx_r3] += 1
                stats['tilt_asym_1probe']['probes'] += 1
                yp_r3 = probe_obs_r3[idx_r3]
                cmin_r3 = float(np.min(
                    ((yr1 - NWSFT_REG) / SIG_MODEL) ** 2
                    + ((yr2 - NWSFT_REG) / SIG_MODEL) ** 2
                    + ((yp_r3 - NWSFT_PROBE[:, idx_r3]) / SIG_MODEL) ** 2
                ))
                if cmin_r3 > CHI2_DF3_995:
                    stats['tilt_asym_1probe']['alarms'] += 1
                    stats['tilt_asym_1probe']['abstains'] += 1
                    stats['tilt_asym_1probe']['t_or_ood'] += 1
                    c1_rec = {'fam': 'OOD_ABSTAIN', 'abstain': True, 'theta_hat': None, 'chi2_min': cmin_r3, 'hit': False, 'x_end': None, 'probe_x_m': float(XS_R3[idx_r3])}
                else:
                    p_wsft = R1.norm_post(ll_wsft - 0.5 * ((yp_r3 - WSFT_PROBE[:, idx_r3]) / SIG_MODEL) ** 2)
                    fam_n, max_p, j_r3, mu_h, th_h, fprobs = decode_wsft(p_wsft, goal_cam, t_wall, t_deadline, t_tol)
                    if fam_n == 'T':
                        stats['tilt_asym_1probe']['alarms'] += 1
                        stats['tilt_asym_1probe']['t_id'] += 1
                        stats['tilt_asym_1probe']['t_or_ood'] += 1
                        theta_errs_1p.append(abs(th_h - p['tilt']))
                    elif fam_n == 'F':
                        stats['tilt_asym_1probe']['alarms'] += 1
                        stats['tilt_asym_1probe']['f_id'] += 1
                    hr3, xr3_end = eval_exec(j_r3)
                    stats['tilt_asym_1probe']['execs'] += 1
                    stats['tilt_asym_1probe']['hits'] += int(hr3)
                    stats['tilt_asym_1probe']['hc_err'] += int((not hr3) and max_p >= 0.8)
                    c1_rec = {'fam': fam_n, 'abstain': False, 'theta_hat': th_h, 'mu_hat': mu_h, 'fam_probs': fprobs, 'chi2_min': cmin_r3, 'hit': hr3, 'x_end': xr3_end, 'J': j_r3, 'probe_x_m': float(XS_R3[idx_r3]), 'y_probe': yp_r3}

            # 5) tilt_asym_cal_rev_b2 (SECONDARY budget=2: static cal x=0.0 + reverse probe x=-0.275)
            c2_rec = None
            if ng_r3:
                stats['tilt_asym_cal_rev_b2']['execs'] += 1
                stats['tilt_asym_cal_rev_b2']['hits'] += int(hit_old)
                stats['tilt_asym_cal_rev_b2']['hc_err'] += int((not hit_old) and maxP_old >= 0.8)
                c2_rec = {'fam': 'N_GATE', 'abstain': False, 'theta_hat': 0.0, 'chi2_min': None, 'hit': hit_old, 'x_end': x_old}
            else:
                stats['tilt_asym_cal_rev_b2']['probes'] += 2
                y_cal = probe_obs_r3[1]  # 0.0 m static calibration
                y_rev = probe_obs_r3[0]  # -0.275 m reverse probe
                cmin_b2 = float(np.min(
                    ((yr1 - NWSFT_REG) / SIG_MODEL) ** 2
                    + ((yr2 - NWSFT_REG) / SIG_MODEL) ** 2
                    + ((y_cal - NWSFT_PROBE[:, 1]) / SIG_MODEL) ** 2
                    + ((y_rev - NWSFT_PROBE[:, 0]) / SIG_MODEL) ** 2
                ))
                if cmin_b2 > CHI2_DF4_995:
                    stats['tilt_asym_cal_rev_b2']['alarms'] += 1
                    stats['tilt_asym_cal_rev_b2']['abstains'] += 1
                    stats['tilt_asym_cal_rev_b2']['t_or_ood'] += 1
                    c2_rec = {'fam': 'OOD_ABSTAIN', 'abstain': True, 'theta_hat': None, 'chi2_min': cmin_b2, 'hit': False, 'x_end': None, 'y_cal': y_cal, 'y_rev': y_rev}
                else:
                    ll_b2 = (
                        -0.5 * ((yr1 - WSFT_REG) / SIG_MODEL) ** 2
                        - 0.5 * ((yr2 - WSFT_REG) / SIG_MODEL) ** 2
                        - 0.5 * ((y_cal - WSFT_PROBE[:, 1]) / SIG_MODEL) ** 2
                        - 0.5 * ((y_rev - WSFT_PROBE[:, 0]) / SIG_MODEL) ** 2
                        + LOG_PRIOR_WSFT
                    )
                    fam2, max_p2, j_b2, mu2, th2, fprobs2 = decode_wsft(R1.norm_post(ll_b2), goal_cam, t_wall, t_deadline, t_tol)
                    if fam2 == 'T':
                        stats['tilt_asym_cal_rev_b2']['alarms'] += 1
                        stats['tilt_asym_cal_rev_b2']['t_id'] += 1
                        stats['tilt_asym_cal_rev_b2']['t_or_ood'] += 1
                        theta_errs_b2.append(abs(th2 - p['tilt']))
                    elif fam2 == 'F':
                        stats['tilt_asym_cal_rev_b2']['alarms'] += 1
                        stats['tilt_asym_cal_rev_b2']['f_id'] += 1
                    hb2, xb2 = eval_exec(j_b2)
                    stats['tilt_asym_cal_rev_b2']['execs'] += 1
                    stats['tilt_asym_cal_rev_b2']['hits'] += int(hb2)
                    stats['tilt_asym_cal_rev_b2']['hc_err'] += int((not hb2) and max_p2 >= 0.8)
                    c2_rec = {'fam': fam2, 'abstain': False, 'theta_hat': th2, 'mu_hat': mu2, 'fam_probs': fprobs2, 'chi2_min': cmin_b2, 'hit': hb2, 'x_end': xb2, 'J': j_b2, 'y_cal': y_cal, 'y_rev': y_rev}

            # 6) oracle_ref (knows true tilt, e, bias, scale)
            j_or = plan_tilted_1d(0.0, p['e'], p['bias'], p['scale'], goal_cam, t_wall, t_deadline, t_tol, mu_task=R1.TASK_MU, theta_deg=p['tilt'], e_override=p['e'])
            hor, xor_end = eval_exec(j_or)
            stats['oracle_ref']['execs'] += 1
            stats['oracle_ref']['hits'] += int(hor)

            # Export first clear illustrative case per key group
            if grp in ('P2_cam_shift', 'P4_cancel_tilt', 'P6_extreme', 'P7_tilt_transfer') and grp not in exported_cases:
                pick = (idx_w == 0) if grp in ('P2_cam_shift', 'P6_extreme') else (c2_rec['fam'] == 'T' and c2_rec['hit'] and (not hit_old))
                if pick or idx_w == N - 1:
                    exported_cases[grp] = {
                        'world_idx': idx_w,
                        'params': p,
                        'task': {'wall': t_wall, 'goal': t_goal, 'tol': t_tol, 'deadline': t_deadline},
                        'y_reg1': round(yr1, 5),
                        'y_reg2': round(yr2, 5),
                        'y_cal_0': round(probe_obs_r3[1], 5),
                        'y_rev_n0275': round(probe_obs_r3[0], 5),
                        'y_fwd_055': round(probe_obs_r3[4], 5),
                        'old_bma': {'hit': hit_old, 'J': round(j_old, 4), 'x_end': round(x_old, 4)},
                        'hw06': {'alarm': h6_alm, 'abstain': h6_abs, 'hit': h6_hit, 'x_end': None if h6_abs else round(h6_x, 4)},
                        'tilt_asym_1probe': c1_rec,
                        'tilt_asym_cal_rev_b2': c2_rec,
                        'oracle': {'hit': hor, 'J': round(j_or, 4), 'x_end': round(xor_end, 4)},
                    }

        results[grp] = {
            'selection_counts_r3': sel_r3,
            'theta_mae_deg_1p_when_T': round(float(np.mean(theta_errs_1p)), 3) if theta_errs_1p else None,
            'theta_mae_deg_b2_when_T': round(float(np.mean(theta_errs_b2)), 3) if theta_errs_b2 else None,
            'methods': {
                m: {
                    'hit_rate': round(s['hits'] / N, 6),
                    'abstain_rate': round(s['abstains'] / N, 6),
                    'hc_err_rate': round(s['hc_err'] / N, 6),
                    'alarm_rate': round(s['alarms'] / N, 6),
                    't_id_rate': round(s['t_id'] / N, 6),
                    't_or_ood_rate': round(s['t_or_ood'] / N, 6),
                    'f_id_rate': round(s['f_id'] / N, 6),
                    'avg_probes': round(s['probes'] / N, 4),
                    'raw': s,
                }
                for m, s in stats.items()
            },
        }

    gates_1p = eval_gates_r3(results, 'tilt_asym_1probe')
    gates_b2 = eval_gates_r3(results, 'tilt_asym_cal_rev_b2')

    payload = {
        'schema': 'latent-semifinal-multifactor-r3-01',
        'ran_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'seed': SEED,
        'n_per_group': N,
        'total_worlds': N * len(groups),
        'lambda_ood': LAMBDA_OOD,
        'chi2_df3_p995': CHI2_DF3_995,
        'chi2_df4_p995': CHI2_DF4_995,
        't_grid_size': KT,
        't_mu_vals': [round(float(x), 4) for x in T_MU_VALS],
        't_theta_vals': [round(float(x), 2) for x in T_TH_VALS],
        'xs_r3_m': XS_R3.tolist(),
        'prior_u_ood_r2': [round(float(x), 6) for x in u_ood_r2],
        'prior_u_ood_r3': [round(float(x), 6) for x in u_ood_r3],
        'protocol_sha256': proto_sha,
        'gates_equal_budget_1p': gates_1p,
        'gates_secondary_budget2': gates_b2,
        'results': results,
    }
    with OUT_JSON.open('x', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    CASES_JSON.write_text(json.dumps(exported_cases, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print(f"SEMIFINAL R3 DONE | seed={SEED} | N={N}x{len(groups)}={N*len(groups)} | T_grid={KT}")
    print(f"  prior U_ood_r3={[round(float(x), 3) for x in u_ood_r3]}")
    print(f"  1P (<=1 probe): {gates_1p['gates_passed']}/6 | B2 (=2 probes, secondary): {gates_b2['gates_passed']}/6")
    for lbl, gobj in [('1P', gates_1p), ('B2', gates_b2)]:
        print(f"  [{lbl} GATES]")
        for k, v in gobj.items():
            if k.startswith('SF'):
                print(f"    {k}: {'PASS' if v['passed'] else 'FAIL'} | {v}")
    print('\nSUMMARY (hit% / abs% / hc_err% / t_id% / t_or_ood%):')
    for g in groups:
        parts = [f"{g:16s}"]
        for m, tag in [
            ('old_bma', 'old'),
            ('hw06_anchor_verify', 'h6'),
            ('risk_weighted_1probe_r2', 'r2'),
            ('tilt_asym_1probe', '1p'),
            ('tilt_asym_cal_rev_b2', 'b2'),
            ('oracle_ref', 'orc'),
        ]:
            d = results[g]['methods'][m]
            parts.append(f"{tag}:{d['hit_rate']*100:5.1f}/{d['abstain_rate']*100:4.1f}/{d['hc_err_rate']*100:4.1f}/{d['t_id_rate']*100:4.1f}/{d['t_or_ood_rate']*100:4.1f}")
        print(' | '.join(parts))


if __name__ == '__main__':
    main()
