"""HW-08 world: 1D kinematics, hypothesis grid and short-episode sampler.

Read-only reuse of conventions from hw06/physics.py, hw06/tasks.py and hw04/world.py.
This module does not import hw04/hw05/hw06 at import time (so importing is side-effect
free); tests cross-check the kinematics against hw04.world.motion and hw06.physics.

Write scope: only tasks/HW08_01/ (R) and 交付/HW08研究预览_01/ (P). Nothing here writes.
"""
import hashlib
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- fixed constants
G = 9.81
M0 = 1.0
MU0 = 0.25
E0 = 0.65
L0 = 0.55
J0 = 3.3
SIGMA = 0.045
TERM_WALL = 0.90
TERM_TIME = 1.40
TOL = 0.085

J_MIN, J_MAX, N_ACTIONS = 0.5, 5.5, 151
ACTIONS = np.linspace(J_MIN, J_MAX, N_ACTIONS)
X_PROBES = np.array([0.0, 0.1375, 0.275, 0.4125, 0.55])
N_X = len(X_PROBES)
PROBE_COST = 0.015

DELTA_LO, DELTA_HI = 0.05, 0.16
MU_LO, MU_HI = 0.30, 0.40
SHIFT_LO, SHIFT_HI = 0.10, 0.30
GRID_N = 25
N_SHIFT_PER_SIGN = 12

K_TOL = 2.5
Q_WINDOW = 0.40
Q_WINDOWS = (0.30, 0.40, 0.50)
W_LO, W_SPAN = 0.75, 1.5
T95_Z = 1.959963984540054
ALARM_Q = 0.95

# in-library tasks (workpiece)
VERIFY_GOALS = (0.25, 0.76)
VERIFY_SLIDER_M = (0.9, 1.2)
VERIFY_SLIDER_MU = (0.21, 0.30)

GROUPS = ('N', 'W', 'S', 'F', 'G', 'B', 'U')
LIB_GROUPS = ('N', 'W', 'S', 'F')
GROUP_NAMES = {
    'N': 'normal (stable library world)',
    'W': 'wall/baffle restitution change',
    'S': 'camera scale around L',
    'F': 'reference friction change',
    'G': 'transient sensor glitch in one of the first two regular readings',
    'B': 'camera translation (out-of-library stress)',
    'U': 'combined W+F (held-out mechanism)',
}

SEEDS = {'dev': 10801, 'calibrate': 10802, 'select': 10803,
         'eval': (10811, 10812, 10813)}
COUNTS = {'dev': 32, 'calibrate': 512, 'select': 128, 'eval': 128}
FIXTURE_SEED = 10800
STRONG_LIB_SEED = 10999
SHUFFLE_SEED_BASE = 990000
SHUFFLE_EVAL_BASE = 991000

# methods under test (order is reported order)
METHODS = (
    'skip',
    'fixed_0', 'fixed_1', 'fixed_2', 'fixed_3', 'fixed_4',
    'pure_d', 'pure_q',
    'fixed_w_0', 'fixed_w_0.25', 'fixed_w_0.5', 'fixed_w_0.75', 'fixed_w_1',
    'adaptive',
    'no_alarm_forced', 'all_pause',
    'd_history_alarm',
    'extended_bma',
    'strong_action',
    'shuffled_w',
)
CONST_W_CANDIDATES = (
    ('fixed_w_0', 0.0), ('fixed_w_0.25', 0.25), ('fixed_w_0.5', 0.5),
    ('fixed_w_0.75', 0.75), ('fixed_w_1', 1.0),
)
PRIMARY_CONTROLS = ('pure_d', 'best_const_w', 'strong_action', 'shuffled_w')


# ---------------------------------------------------------------- kinematics
def free_stop(m, mu, J):
    """Ideal wall-free stopping distance J^2 / (2 m^2 mu g)."""
    J = np.asarray(J, dtype=float)
    m = np.asarray(m, dtype=float)
    mu = np.asarray(mu, dtype=float)
    out = (J * J) / (2.0 * m * m * mu * G)
    return float(out) if out.ndim == 0 else out


def impact_stop(m, mu, e, J, wall=L0):
    """Rest point of a wall impact (wall-free stop if the wall is not reached)."""
    D = free_stop(m, mu, J)
    e = np.asarray(e, dtype=float)
    out = np.where(D > wall, wall - e * e * (D - wall), D)
    return float(out) if out.ndim == 0 else out


def probe_impulse(x):
    """Nominal impulse J = m0 sqrt(2 mu0 g x) for the free-slide probe at nominal stop x."""
    x = np.asarray(x, dtype=float)
    return M0 * np.sqrt(2.0 * MU0 * G * np.maximum(x, 0.0))


def camera_scale(delta):
    """Original camera scale drift anchored at L (hw06 camera_for_scale)."""
    e1 = E0 - float(delta)
    s = (e1 / E0) ** 2
    a = L0 * (1.0 - s)
    return float(a), float(s)


def regular_mean(e, mu, a, s, J=J0):
    """Noiseless regular (J=J0, wall=L0) sensor reading y = a + s * x_stop."""
    return np.asarray(a) + np.asarray(s) * impact_stop(M0, mu, e, J, L0)


def probe_mean(e, mu, a, s, x):
    """Noiseless camera reading of a wall-free probe at nominal stop x (x=0: static a)."""
    x = np.asarray(x, dtype=float)
    J = probe_impulse(x)
    D = free_stop(M0, mu, J)
    return np.asarray(a) + np.asarray(s) * D


def terminal_motion(m, mu, e, impulses, wall=TERM_WALL, t=TERM_TIME):
    """Terminal workpiece simulator (same formula as hw04.world.motion, constant law).

    Accepts scalar or batch m/mu/e with a 1-D impulse vector; returns (x, hit).
    """
    js = np.atleast_1d(np.asarray(impulses, dtype=float))
    m = np.asarray(m, dtype=float)
    mu = np.asarray(mu, dtype=float)
    e = np.asarray(e, dtype=float)
    v = js / m[..., None] if m.ndim else js / m
    g = G * mu[..., None] if mu.ndim else G * mu
    d = v * v / (2.0 * g)
    u = np.sqrt(np.maximum(0.0, 2.0 * g * (d - wall)))
    contact = np.where(d > wall, 2.0 * wall / (v + u), np.inf)
    hit = contact <= t
    x = d - np.maximum(0.0, v - g * t) ** 2 / (2.0 * g)
    if np.any(hit):
        ee = e[..., None] * np.ones_like(js) if e.ndim else e
        r = u * ee
        residual = np.maximum(0.0, r - g * (t - contact))
        x = np.where(hit, wall - (r * r - residual * residual) / (2.0 * g), x)
    hit = np.broadcast_to(hit, x.shape).copy()
    return x, hit


def terminal_point(task_m, task_mu, e_true, impulse, goal_phys):
    """Vectorised terminal scoring: one impulse per episode, returns (x, hit, ok)."""
    m = np.asarray(task_m, dtype=float)
    mu = np.asarray(task_mu, dtype=float)
    e = np.asarray(e_true, dtype=float)
    J = np.asarray(impulse, dtype=float)
    goal = np.asarray(goal_phys, dtype=float)
    v = J / m
    g = G * mu
    d = v * v / (2.0 * g)
    u = np.sqrt(np.maximum(0.0, 2.0 * g * (d - TERM_WALL)))
    contact = np.where(d > TERM_WALL, 2.0 * TERM_WALL / (v + u), np.inf)
    hit = contact <= TERM_TIME
    x = d - np.maximum(0.0, v - g * TERM_TIME) ** 2 / (2.0 * g)
    r = u * e
    residual = np.maximum(0.0, r - g * np.maximum(0.0, TERM_TIME - contact))
    x_hit = TERM_WALL - (r * r - residual * residual) / (2.0 * g)
    x = np.where(hit, x_hit, x)
    ok = hit & (np.abs(x - goal) <= TOL)
    return x, hit, ok


def terminal_true_ok(e_true, impulse, goal_phys, task_m, task_mu):
    """Independent scoring of one terminal action against hidden physical goal."""
    x, hit = terminal_motion(task_m, task_mu, e_true, np.array([float(impulse)]))
    ok = bool(np.ravel(hit)[0] and abs(float(np.ravel(x)[0]) - float(goal_phys)) <= TOL)
    return float(np.ravel(x)[0]), bool(np.ravel(hit)[0]), ok


# ---------------------------------------------------------------- sampling
def _rng(seed, idx, stream):
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(idx), int(stream))))


_LATENT_KEYS = ('delta', 'mu', 'sign', 'shift_mag', 'glitch_pos')


def sample_episode_arrays(seed, per_group, groups):
    """Vectorised sampler: all groups, per_group episodes each, deterministic streams.

    Stream 0 (latent): delta ~ U[0.05,0.16]; mu ~ U[0.30,0.40]; sign (+-1 fair);
      shift_mag ~ U[0.10,0.30]; glitch_pos ~ {0,1} (which of the first two regular
      readings carries the transient offset).
    Stream 1 (noise): 3 regular noises then 5 probe noises (x ascending), all N(0, SIGMA).
    Stream 3 (workpiece): task_m ~ U[0.9,1.2]; task_mu ~ U[0.21,0.30];
      goal_phys ~ U[0.25,0.76]. goal_cam = a_true + s_true * goal_phys.
    """
    rows = []
    idx = 0
    for g in groups:
        for _ in range(int(per_group)):
            r0 = _rng(seed, idx, 0)
            delta = float(r0.uniform(DELTA_LO, DELTA_HI))
            mu = float(r0.uniform(MU_LO, MU_HI))
            sign = 1.0 if r0.random() < 0.5 else -1.0
            mag = float(r0.uniform(SHIFT_LO, SHIFT_HI))
            gpos = int(r0.integers(0, 2))
            shift = sign * mag

            e = E0
            mu_ref = MU0
            a = 0.0
            s = 1.0
            glitch_off = [0.0, 0.0]
            if g == 'N':
                pass
            elif g == 'W':
                e = E0 - delta
            elif g == 'S':
                a, s = camera_scale(delta)
            elif g == 'F':
                mu_ref = mu
            elif g == 'G':
                w_off = float(impact_stop(M0, MU0, E0 - delta, J0, L0)
                              - impact_stop(M0, MU0, E0, J0, L0))
                glitch_off[gpos] = w_off
            elif g == 'B':
                a = shift
            elif g == 'U':
                e = E0 - delta
                mu_ref = mu
            else:
                raise ValueError('unknown group ' + str(g))

            r1r = _rng(seed, idx, 1)
            reg_noise = r1r.normal(0.0, SIGMA, 3)
            probe_noise = r1r.normal(0.0, SIGMA, N_X)

            r3r = _rng(seed, idx, 3)
            task_m = float(r3r.uniform(*VERIFY_SLIDER_M))
            task_mu = float(r3r.uniform(*VERIFY_SLIDER_MU))
            goal_phys = float(r3r.uniform(*VERIFY_GOALS))

            reg_m = float(regular_mean(e, mu_ref, a, s))
            y1 = reg_m + float(reg_noise[0]) + glitch_off[0]
            y2 = reg_m + float(reg_noise[1]) + glitch_off[1]
            pm = probe_mean(e, mu_ref, a, s, X_PROBES)
            probe_z = pm + probe_noise
            y3 = reg_m + float(reg_noise[2])
            goal_cam = a + s * goal_phys
            rows.append(dict(
                seed=seed, split_idx=idx, group=g,
                delta=delta, mu=mu, sign=sign, shift_mag=mag, glitch_pos=gpos,
                e_true=e, mu_ref=mu_ref, a_true=a, s_true=s,
                shift=shift,
                reg_mean=reg_m, probe_means=pm,
                y1=y1, y2=y2, probe_z=probe_z, y3=y3,
                reg_noise=reg_noise, probe_noise=probe_noise,
                goal_phys=goal_phys, goal_cam=goal_cam,
                task_m=task_m, task_mu=task_mu,
                glitch_off=np.array(glitch_off),
                terminal_e=e,
            ))
            idx += 1
    return stack_episodes(rows)


def stack_episodes(rows):
    keys_scalar = ('seed', 'split_idx', 'delta', 'mu', 'sign', 'shift_mag', 'glitch_pos',
                   'e_true', 'mu_ref', 'a_true', 's_true', 'shift', 'reg_mean',
                   'y1', 'y2', 'y3', 'goal_phys', 'goal_cam', 'task_m', 'task_mu', 'terminal_e')
    out = {}
    for k in keys_scalar:
        out[k] = np.array([r[k] for r in rows], dtype=float)
    out['group'] = np.array([r['group'] for r in rows], dtype='<U1')
    for k in ('probe_means', 'probe_z', 'probe_noise'):
        out[k] = np.array([r[k] for r in rows], dtype=float)
    for k in ('reg_noise', 'glitch_off'):
        out[k] = np.array([r[k] for r in rows], dtype=float)
    out['n'] = len(rows)
    return out


def sample_split(seed, per_group, groups=LIB_GROUPS):
    return sample_episode_arrays(seed, per_group, groups)


def split_digest(split):
    h = hashlib.sha256()
    for k in sorted(split.keys()):
        if k in ('n', 'group'):
            continue
        arr = np.ascontiguousarray(np.asarray(split[k], dtype=np.float64))
        h.update(k.encode('utf8'))
        h.update(arr.tobytes())
    h.update(('|'.join(split['group'].tolist())).encode('utf8'))
    return h.hexdigest()


# ---------------------------------------------------------------- hypothesis grid
def build_model(kind='library'):
    """Complete parameter grid with priors.

    library : N (1 point) + W 25 + S 25 + F 25 = 76 points; priors 1/4 per class.
    extended: library + B 24 shifts (12 magnitudes x 2 signs); priors 1/5 per class.
    """
    deltas = np.linspace(DELTA_LO, DELTA_HI, GRID_N)
    mus = np.linspace(MU_LO, MU_HI, GRID_N)
    e, mu, a, s, cls, prior = [], [], [], [], [], []
    names = ['N', 'W', 'S', 'F']
    if kind == 'library':
        pc = 0.25
    elif kind == 'extended':
        pc = 0.20
    else:
        raise ValueError(kind)
    e.append(E0); mu.append(MU0); a.append(0.0); s.append(1.0); cls.append(0); prior.append(pc)
    for d in deltas:
        e.append(E0 - d); mu.append(MU0); a.append(0.0); s.append(1.0); cls.append(1); prior.append(pc / GRID_N)
    for d in deltas:
        aa, ss = camera_scale(d)
        e.append(E0); mu.append(MU0); a.append(aa); s.append(ss); cls.append(2); prior.append(pc / GRID_N)
    for m in mus:
        e.append(E0); mu.append(m); a.append(0.0); s.append(1.0); cls.append(3); prior.append(pc / GRID_N)
    if kind == 'extended':
        mags = np.linspace(SHIFT_LO, SHIFT_HI, N_SHIFT_PER_SIGN)
        for sg in (-1.0, 1.0):
            for mg in mags:
                e.append(E0); mu.append(MU0); a.append(sg * mg); s.append(1.0)
                cls.append(4); prior.append(pc / (2 * N_SHIFT_PER_SIGN))
        names.append('B')
    e = np.array(e); mu = np.array(mu); a = np.array(a); s = np.array(s)
    cls = np.array(cls, dtype=int); prior = np.array(prior)
    prior = prior / prior.sum()
    f_reg = regular_mean(e, mu, a, s, J0)
    f_probe = a[:, None] + s[:, None] * (MU0 * X_PROBES[None, :] / mu[:, None])  # (H,5)
    cls_idx = [np.flatnonzero(cls == c) for c in range(len(names))]
    return dict(kind=kind, e=e, mu=mu, a=a, s=s, cls=cls, cls_idx=cls_idx,
                cls_names=names, prior=prior, log_prior=np.log(prior),
                f_reg=f_reg, f_probe=f_probe, n_h=len(e))


def model_digest(model):
    h = hashlib.sha256()
    for k in ('e', 'mu', 'a', 's', 'cls', 'prior', 'f_reg', 'f_probe'):
        h.update(np.ascontiguousarray(np.asarray(model[k], dtype=np.float64)).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- fixtures
def fixture_fb_pair():
    """HW-06 F/B exact pair: equal free reading, different regular reading."""
    J_anchor = float(probe_impulse(L0))
    mu_f = 0.35
    D_f = free_stop(M0, mu_f, J_anchor)
    y_free_f = D_f
    D0 = free_stop(M0, MU0, J_anchor)
    b = y_free_f - D0
    y_free_b = D0 + b
    reg_f = float(regular_mean(E0, mu_f, 0.0, 1.0))
    reg_b = float(regular_mean(E0, MU0, b, 1.0))
    return dict(J_anchor=J_anchor, mu_f=mu_f, shift_b=float(b),
                free_reading_F=float(y_free_f), free_reading_B=float(y_free_b),
                regular_reading_F=reg_f, regular_reading_B=reg_b,
                expected_free=0.3928571428571429,
                expected_reg_F=0.112355, expected_reg_B=-0.312795)


def fixture_four_causes(delta_e=0.08):
    """Same nominal regular reading r* under W, S, B, F with identical two-reading history."""
    D0 = free_stop(M0, MU0, J0)
    r0 = float(impact_stop(M0, MU0, E0, J0))
    r_star = float(impact_stop(M0, MU0, E0 - delta_e, J0))
    a_s, s_s = camera_scale(delta_e)
    shift_b = r_star - r0
    D_f = L0 + (L0 - r_star) / (E0 * E0)
    mu_f = MU0 * D0 / D_f
    return dict(delta_e=delta_e, D0=D0, r0=r0, r_star=r_star,
                W=dict(e=E0 - delta_e, mu=MU0, a=0.0, s=1.0),
                S=dict(e=E0, mu=MU0, a=a_s, s=s_s),
                B=dict(e=E0, mu=MU0, a=shift_b, s=1.0),
                F=dict(e=E0, mu=mu_f, a=0.0, s=1.0),
                params_in_range=bool(
                    DELTA_LO <= delta_e <= DELTA_HI and MU_LO <= mu_f <= MU_HI
                    and SHIFT_LO <= abs(shift_b) <= SHIFT_HI))
