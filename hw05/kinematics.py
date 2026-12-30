"""Policy-side kinematic formula for HW-05.

Independent of the truth simulator (no truth generator, no scoring). Extends the
HW-04 planner forward formula to an arbitrary constant restitution e by using
travel time and contact speed.
"""
import numpy as np

G = 9.81


def forward(m, mu, e, js, wall, deadline):
    """Return (x at deadline, hit flag) for impulse array js."""
    js = np.asarray(js, dtype=float)
    b = G * mu
    v = js / m
    u = np.sqrt(np.maximum(0.0, v * v - 2.0 * b * wall))
    when = np.where(u > 0, 2.0 * wall / np.maximum(v + u, 1e-300), np.inf)
    hit = (u > 0) & (when <= deadline)
    t_free = np.minimum(deadline, v / b)
    x_free = v * t_free - 0.5 * b * t_free * t_free
    r = u * e
    dt = np.clip(deadline - when, 0.0, r / b)
    x_hit = wall - r * dt + 0.5 * b * dt * dt
    return np.where(hit, x_hit, x_free), hit


def stop_x(m, mu, e, js, wall):
    """Terminal rest point L - e^2 (D - L) when the wall is reached, else D."""
    js = np.asarray(js, dtype=float)
    d = js * js / (2.0 * m * m * mu * G)
    hit = d > wall
    return np.where(hit, wall - e * e * (d - wall), d), hit
