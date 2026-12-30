"""HW-06 physics & independent sensor path (read-only reuse of hw05.kinematics / hw04.world).

Key isolation guarantee:
  - Reference surface friction ``mu_ref`` ONLY enters regular/probe reading generation.
  - ``terminal_true`` does NOT accept ``mu_ref`` in its signature; terminal workpiece
    tasks use independent ``(task_m, task_mu)`` parameters.
  - ``free_anchor`` is a new continuous-impulse wall-free observation path using exact
    Coulomb deceleration D = J^2 / (2 m^2 mu g) and the same camera map y = a + s * x.
"""
import math
import numpy as np
from hw05 import kinematics as K
from hw05 import config as C
from hw04 import world as HW04_W

G = float(C.G)
M0 = float(C.M0)
MU0 = float(C.MU0)
E0 = float(C.E0)
L0 = float(C.L0)
J0 = float(C.J0)
SIGMA = float(C.SIGMA)
TERM_WALL = float(C.TERM_WALL)
TERM_TIME = float(C.TERM_TIME)
TOL = float(C.TOL)
IMPULSES = np.asarray(C.IMPULSES, dtype=float)

# Exact continuous anchor impulse giving nominal free stop distance D(mu0) = L0.
J_ANCHOR = float(M0 * math.sqrt(2.0 * MU0 * G * L0))


def free_slide_stop(m, mu, J):
    """Ideal wall-free stopping distance D = J^2 / (2 m^2 mu g)."""
    J_arr = np.asarray(J, dtype=float)
    m_arr = np.asarray(m, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    d = (J_arr * J_arr) / (2.0 * m_arr * m_arr * mu_arr * G)
    return float(d) if np.ndim(d) == 0 else d


def free_slide_reading(m, mu, a, s, J):
    """Noiseless camera reading of wall-free slide stop: y = a + s * D."""
    d = free_slide_stop(m, mu, J)
    y = a + s * d
    return float(y) if np.ndim(y) == 0 else y


def ref_impact_stop(m, mu_ref, e, wall, J):
    """Ideal stopping point for reference impact (no camera transform)."""
    x, hit = K.stop_x(m, mu_ref, e, J, wall)
    return x, hit


def ref_impact_reading(mu_ref, e, a, s, wall, J, m=M0):
    """Noiseless camera reading of reference impact under arbitrary mu_ref."""
    x, hit = K.stop_x(m, mu_ref, e, J, wall)
    x_v = np.asarray(x, dtype=float)
    y = a + s * x_v
    if np.ndim(y) == 0:
        return float(y), bool(np.ravel(hit)[0])
    return y, np.asarray(hit, dtype=bool)


def camera_for_scale(e1, e0=E0, L0v=L0):
    """Original camera scale drift anchored at L0: y = L0 + s*(x - L0)."""
    s = (float(e1) / float(e0)) ** 2
    a = float(L0v) * (1.0 - s)
    return float(a), float(s)


def ref_probe_mean(probe, mu_ref, e_true, a_true, s_true, m=M0, L0v=L0):
    """Independent noiseless reading mean for any probe in HW-06's 8-entry action library."""
    if probe == 'skip':
        return None
    if probe == 'calibrate':
        return float(a_true)
    if probe == 'free_anchor':
        return float(free_slide_reading(m, mu_ref, a_true, s_true, J_ANCHOR))
    spec = C.PROBES[probe]
    wall = L0v if spec['wall'] == 'L0' else float(spec['wall'])
    y, hit = ref_impact_reading(mu_ref, e_true, a_true, s_true, wall, float(spec['J']), m=m)
    if not hit:
        # Rare high-friction case on move_high/light: particle stops before wall (still valid stop point)
        return float(y)
    return float(y)


def probe_cost(probe, L0v=L0):
    if probe == 'skip':
        return 0.0
    if probe == 'calibrate':
        return float(C.CFG['design']['cost']['cal'])
    if probe == 'free_anchor':
        return 0.015
    spec = C.PROBES[probe]
    c = C.CFG['design']['cost']
    wall = L0v if spec['wall'] == 'L0' else float(spec['wall'])
    return float(c['collision'] * spec['J'] / J0 + c['move'] * abs(wall - L0v))


def terminal_true(e_true, impulses, goal_phys, task_m, task_mu):
    """Independent terminal task truth simulator (intentionally has NO mu_ref parameter)."""
    law = (0.0, 1.0, 'constant', float(e_true), float(e_true))
    x, hit, _, _ = HW04_W.motion(float(task_m), float(task_mu), law, impulses,
                                 TERM_WALL, TERM_TIME)
    ok = hit & (np.abs(x - float(goal_phys)) <= TOL)
    return x, hit, ok


def invert_mu_from_free(y_free, mu0=MU0, L0v=L0, sigma=SIGMA, clip=(0.26, 0.55)):
    """Invert wall-free anchor reading assuming normal camera (a=0, s=1), with uncertainty."""
    y = float(y_free)
    if y <= 0.10:
        return None, None
    mu_raw = mu0 * L0v / y
    mu_hat = float(np.clip(mu_raw, clip[0], clip[1]))
    # First-order propagation: |d(mu)/dy| = mu / y
    sigma_mu = float(mu_raw * sigma / y)
    return mu_hat, sigma_mu


def reg_mean_and_verify_std(mu_hat, sigma_mu, e0=E0, m=M0, L0v=L0, j=J0, sigma=SIGMA):
    """Predicted regular impact reading and propagated verification std under mu_hat."""
    d_hat = free_slide_stop(m, mu_hat, j)
    if d_hat > L0v:
        y_pred = float(L0v - e0 * e0 * (d_hat - L0v))
        dydmu = float(e0 * e0 * d_hat / mu_hat)
    else:
        y_pred = float(d_hat)
        dydmu = float(-d_hat / mu_hat)
    var = float(sigma * sigma + (dydmu * sigma_mu) ** 2)
    return y_pred, float(math.sqrt(var))


def score_probes_4d(mu0=MU0, e0=E0, L0v=L0, deltas=None, sigma=SIGMA, mu_test=0.35):
    """Compute transparent 4-criterion probe comparison table (no hidden truth)."""
    if deltas is None:
        deltas = np.linspace(0.05, 0.16, 12)
    e1s = e0 - np.asarray(deltas, dtype=float)
    names = ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate', 'free_anchor']
    rows = []
    for pr in names:
        old_means = [ref_probe_mean(pr, mu0, e0, 0.0, 1.0, L0v=L0v)]
        for e1 in e1s:
            old_means.append(ref_probe_mean(pr, mu0, float(e1), 0.0, 1.0, L0v=L0v))
            a, s = camera_for_scale(float(e1), e0=e0, L0v=L0v)
            old_means.append(ref_probe_mean(pr, mu0, e0, a, s, L0v=L0v))
        old_span = float(max(old_means) - min(old_means))
        m_nom = ref_probe_mean(pr, mu0, e0, 0.0, 1.0, L0v=L0v)
        m_fric = ref_probe_mean(pr, mu_test, e0, 0.0, 1.0, L0v=L0v)
        fric_sens_sigma = float(abs(m_fric - m_nom) / sigma)
        cost = probe_cost(pr, L0v=L0v)
        # Utility favors high friction sensitivity, near-zero ambiguity under old hypotheses, and low cost.
        utility = float(fric_sens_sigma / (1.0 + old_span / sigma) - 10.0 * cost)
        rows.append({
            'probe': pr,
            'old_span_m': old_span,
            'old_span_sigma': float(old_span / sigma),
            'obs_noise_sigma_m': float(sigma),
            'mu_nom_mean_m': float(m_nom),
            'mu_test_035_mean_m': float(m_fric),
            'friction_sensitivity_sigma': fric_sens_sigma,
            'cost': float(cost),
            'ood_design_utility': utility,
        })
    return rows
