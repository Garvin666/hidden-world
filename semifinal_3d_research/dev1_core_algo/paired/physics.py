"""Physics primitives for the Q2 dual-task experiment (task A walled, task B wall-less)."""
import math
import numpy as np

G = 9.81
MU_NOM = 0.25
L_CAM = 0.55
MASS_B = 1.0
TERM = 1.40
TOL_B = 0.05
WALL_A = 0.90
TOL_A = 0.085
SIGMA_SLIDE = 0.030
SIGMA_CALIB = 0.020
# common action axis (impulse N*s) for both tasks; includes task A/B reachable range
ACTION_IMPULSES = np.round(np.arange(0.20, 5.001, 0.05), 4)
SPEEDS = (0.8, 1.2, 1.6, 2.0, 2.4, 2.8)
CALIB_POS = (0.20, 0.55, 0.80)


def d_const(v, mu=MU_NOM):
    a = mu * G
    v = np.asarray(v, dtype=float)
    return v * v / (2.0 * a)


def d_linear(v, k, mu=MU_NOM):
    a = mu * G
    va = np.asarray(v, dtype=float)
    ka = np.asarray(k, dtype=float)
    kb = np.where(np.abs(ka) < 1e-12, 1.0, ka)
    x = kb * va / a
    small = x < 1e-4
    generic = np.where(small,
                       va * va / (2.0 * a) - kb * va ** 3 / (3.0 * a * a) + kb * kb * va ** 4 / (4.0 * a ** 3),
                       va / kb - a * np.log1p(np.where(small, 0.0, x)) / (kb * kb))
    out = np.where(np.abs(ka) < 1e-12, va * va / (2.0 * a), generic)
    if np.ndim(v) == 0 and np.ndim(k) == 0:
        return float(out)
    return out


def d_quad(v, q, mu=MU_NOM):
    a = mu * G
    v = np.asarray(v, dtype=float)
    if q <= 1e-12:
        return v * v / (2.0 * a)
    x = q * v * v / a
    small = x < 1e-5
    out = np.where(small, v * v / (2.0 * a) - q * v ** 4 / (4.0 * a * a),
                   np.log1p(np.where(small, 0.0, x)) / (2.0 * q))
    return out


def x_nowall(v0, mu, k, t=TERM):
    """Position at deadline t for no-wall task (constant friction if k=0 else linear drag).

    Numerically stable for small k (series for u=k*t<1e-3); clamps to the stop distance
    once the puck reaches zero velocity (friction does not reverse the motion).
    """
    v0 = np.asarray(v0, dtype=float)
    a = mu * G
    if k <= 0.0:
        return np.where(v0 <= a * t, v0 * v0 / (2.0 * a), v0 * t - 0.5 * a * t * t)
    u = k * t
    small = u < 1e-3
    us = np.where(small, 1.0, u)
    em = np.expm1(-us)  # e^{-u}-1
    f1_big = -em / us
    f1_small = 1.0 - u / 2.0 + u * u / 6.0 - u ** 3 / 24.0
    f1 = np.where(small, f1_small, f1_big)
    f2_big = 2.0 * (us + em) / (us * us)  # 2*(u - (1-e^{-u}))/u^2 -> 1 as u->0
    f2_small = 1.0 - u / 3.0 + u * u / 12.0 - u ** 3 / 60.0
    f2 = np.where(small, f2_small, f2_big)
    x = v0 * t * f1 - 0.5 * a * t * t * f2
    v_t = v0 * np.exp(-u) - a * t * f1
    stopped = v_t <= 0.0
    d_stop = d_linear(v0, k, mu)
    return np.where(stopped, d_stop, x)


def x_nowall_scalar(v0, mu, k, t=TERM):
    return float(x_nowall(np.array([v0]), mu, k, t)[0])


def x_walled(v0, mu, e, wall=WALL_A, t=TERM):
    """Position at deadline t for walled task under constant friction + restitution bounce."""
    v0 = np.asarray(v0, dtype=float)
    a = mu * G
    d = v0 * v0 / (2.0 * a)
    # no contact by deadline
    u = np.sqrt(np.maximum(0.0, 2.0 * a * (d - wall)))
    contact = np.where(d > wall, 2.0 * wall / np.maximum(v0 + u, 1e-12), np.inf)
    post_contact = contact <= t
    x_stop = d - np.maximum(0.0, v0 - a * t) ** 2 / (2.0 * a)
    r = e * u
    res = np.maximum(0.0, r - a * np.maximum(0.0, t - contact))
    x_bounce = wall - (r * r - res * res) / (2.0 * a)
    return np.where(post_contact, x_bounce, x_stop), post_contact


def task_a_hit(impulses, task_m, task_mu, e_fixed, goal, wall=WALL_A, t=TERM, tol=TOL_A):
    v0 = np.asarray(impulses, dtype=float) / float(task_m)
    x, contact = x_walled(v0, task_mu, e_fixed, wall=wall, t=t)
    return (contact & (np.abs(x - goal) <= tol)), x, contact


def task_b_hit(impulses, goal, mu, k, mass=MASS_B, t=TERM, tol=TOL_B):
    v0 = np.asarray(impulses, dtype=float) / float(mass)
    x = x_nowall(v0, mu, k, t)
    return (np.abs(x - goal) <= tol), x


def camera(x, s, b, c=0.0):
    dx = np.asarray(x, dtype=float) - L_CAM
    return L_CAM + s * dx + b + c * dx * dx


# ---- Q3 additions (backward compatible with Q2 names used by policies/generator) ----
def x_nowall_linear(v0, mu, k, t=TERM):
    return x_nowall(v0, mu, k, t)


def x_nowall_quad(v0, mu, q, t=TERM):
    v0 = np.asarray(v0, dtype=float)
    a = mu * G
    if q <= 1e-10:
        return np.where(v0 <= a * t, v0 * v0 / (2.0 * a), v0 * t - 0.5 * a * t * t)
    sq = math.sqrt(a * q)
    v0c = np.maximum(v0, 0.0)
    theta = np.arctan(v0c * math.sqrt(q / a))
    t_stop = theta / sq
    stopped = t >= t_stop
    th_t = np.maximum(theta - sq * t, 0.0)
    v_t = math.sqrt(a / q) * np.tan(th_t)
    denom = a + q * v_t * v_t
    x = np.log((a + q * v0c * v0c) / np.maximum(denom, 1e-12)) / (2.0 * q)
    d_stop = np.log1p(q * v0c * v0c / a) / (2.0 * q)
    return np.where(stopped, d_stop, x)


def x_nowall_piecewise(v0, mu1, mu2, v_sw=1.0, t=TERM):
    v0 = np.asarray(v0, dtype=float)
    a1, a2 = mu1 * G, mu2 * G
    t1 = np.where(v0 > v_sw, (v0 - v_sw) / a1, 0.0)
    d1 = np.where(v0 > v_sw, (v0 * v0 - v_sw * v_sw) / (2.0 * a1), 0.0)
    t2 = v_sw / a2
    x1 = v0 * t - 0.5 * a1 * t * t
    tau = np.maximum(t - t1, 0.0)
    x2 = d1 + v_sw * tau - 0.5 * a2 * tau * tau
    return np.where(t <= t1, x1, np.where(t <= t1 + t2, x2, d1 + v_sw * v_sw / (2.0 * a2)))
