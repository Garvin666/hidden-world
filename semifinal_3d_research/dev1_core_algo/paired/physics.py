"""Q6 physics primitives: team-unified 121-point action axis, walled/nowall tasks,
linear/quadratic/piecewise drag, and affine/nonlinear camera measurement models."""
import math
import numpy as np

G = 9.81
MU_NOM = 0.25
L_CAM = 0.55
MASS_B = 1.0
TERM = 1.40
TOL_B = 0.05
TOL_A = 0.085
WALL_A = 0.90
SIGMA_SLIDE = 0.030
SIGMA_CALIB = 0.020
# Team-unified action axis (N*s): 121 points linspace(0.6, 5.5, 121); identical to
# dev2_model.simulation.AXIS and dev3 benchmark_multifactor.py.
ACTION_IMPULSES = np.linspace(0.6, 5.5, 121)
ACTION_GRID = 'linspace(0.6, 5.5, 121)'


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
    generic = np.where(
        small,
        va * va / (2.0 * a) - kb * va ** 3 / (3.0 * a * a) + kb * kb * va ** 4 / (4.0 * a ** 3),
        va / kb - a * np.log1p(np.where(small, 0.0, x)) / (kb * kb),
    )
    out = np.where(np.abs(ka) < 1e-12, va * va / (2.0 * a), generic)
    if np.ndim(v) == 0 and np.ndim(k) == 0:
        return float(out)
    return out


def d_quad(v, q, mu=MU_NOM):
    a = mu * G
    v = np.asarray(v, dtype=float)
    qa = np.asarray(q, dtype=float)
    qq = np.where(qa < 1e-12, 1.0, qa)
    x = qq * v * v / a
    small = x < 1e-6
    generic = np.log1p(np.where(small, 0.0, x)) / (2.0 * qq)
    out = np.where(qa < 1e-12, v * v / (2.0 * a), generic)
    return out


def x_nowall_linear(v0, mu, k, t=TERM):
    v0 = np.asarray(v0, dtype=float)
    a = mu * G
    if k <= 0.0:
        return np.where(v0 <= a * t, v0 * v0 / (2.0 * a), v0 * t - 0.5 * a * t * t)
    u = k * t
    small = u < 1e-3
    us = np.where(small, 1.0, u)
    em = np.expm1(-us)
    f1 = np.where(small, 1.0 - u / 2.0 + u * u / 6.0 - u ** 3 / 24.0, -em / us)
    f2 = np.where(small, 1.0 - u / 3.0 + u * u / 12.0 - u ** 3 / 60.0, 2.0 * (us + em) / (us * us))
    x = v0 * t * f1 - 0.5 * a * t * t * f2
    v_t = v0 * np.exp(-u) - a * t * f1
    return np.where(v_t <= 0.0, d_linear(v0, k, mu), x)


def x_nowall_quad(v0, mu, q, t=TERM):
    """Quadratic drag: v' = -(a + q v^2) with stop clamp (closed form)."""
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
    """Two-stage friction: a1=mu1*G above v_sw, a2=mu2*G below v_sw."""
    v0 = np.asarray(v0, dtype=float)
    a1, a2 = mu1 * G, mu2 * G
    t1 = np.where(v0 > v_sw, (v0 - v_sw) / a1, 0.0)
    d1 = np.where(v0 > v_sw, (v0 * v0 - v_sw * v_sw) / (2.0 * a1), 0.0)
    t2 = v_sw / a2
    d2 = v_sw * v_sw / (2.0 * a2)
    x1 = v0 * t - 0.5 * a1 * t * t
    tau = np.maximum(t - t1, 0.0)
    x2 = d1 + v_sw * tau - 0.5 * a2 * tau * tau
    return np.where(t <= t1, x1, np.where(t <= t1 + t2, x2, d1 + d2))


def x_walled(v0, mu, e, wall=WALL_A, t=TERM):
    v0 = np.asarray(v0, dtype=float)
    a = mu * G
    d = v0 * v0 / (2.0 * a)
    u = np.sqrt(np.maximum(0.0, 2.0 * a * (d - wall)))
    contact = np.where(d > wall, 2.0 * wall / np.maximum(v0 + u, 1e-12), np.inf)
    post = contact <= t
    x_stop = d - np.maximum(0.0, v0 - a * t) ** 2 / (2.0 * a)
    r = e * u
    res = np.maximum(0.0, r - a * np.maximum(0.0, t - contact))
    x_bounce = wall - (r * r - res * res) / (2.0 * a)
    return np.where(post, x_bounce, x_stop), post


def task_a_hit(impulses, task_m, task_mu, e_fixed, goal, wall=WALL_A, t=TERM, tol=TOL_A):
    v0 = np.asarray(impulses, dtype=float) / float(task_m)
    x, contact = x_walled(v0, task_mu, e_fixed, wall=wall, t=t)
    return (contact & (np.abs(x - goal) <= tol)), x, contact


def task_b_hit(impulses, goal, mu, k=0.0, mass=MASS_B, t=TERM, tol=TOL_B,
               law='linear', q=0.0, mu2=None, v_sw=1.0):
    v0 = np.asarray(impulses, dtype=float) / float(mass)
    if law == 'linear':
        x = x_nowall_linear(v0, mu, k, t)
    elif law == 'quad':
        x = x_nowall_quad(v0, mu, q, t)
    elif law == 'piecewise':
        x = x_nowall_piecewise(v0, mu, mu if mu2 is None else mu2, v_sw=v_sw, t=t)
    else:
        raise ValueError(f'unknown law {law}')
    return (np.abs(x - goal) <= tol), x


def camera(x, s=1.0, b=0.0, c=0.0):
    """Camera measurement: affine (s,b) plus optional quadratic distortion c*(x-L)^2."""
    x = np.asarray(x, dtype=float)
    dx = x - L_CAM
    return L_CAM + s * dx + b + c * dx * dx
