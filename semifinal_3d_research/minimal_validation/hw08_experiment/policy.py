"""HW-08 policy layer: closed-set posterior, relative value D, absolute evidence Q,
sealing/revision decision and terminal planner.

Strictly blind: every function here accepts only anonymous public arrays
(y1, y2, probe_z, y3, goal_cam, task_m, task_mu) plus the hypothesis grid.
No hidden world field (group, world parameters, camera truth, sealed workpiece goal) is a parameter.
"""
import math
import numpy as np
import world as W

SIG = W.SIGMA
LOG2PI = math.log(2.0 * math.pi)


def softmax_rows(logp):
    m = np.max(logp, axis=1, keepdims=True)
    e = np.exp(logp - m)
    return e / np.sum(e, axis=1, keepdims=True)


def base_state(model, y1, y2):
    """Posterior after the two regular readings (H0). Returns d0, logp0(raw), p0, a0."""
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    fr = model['f_reg'][None, :]
    d0 = ((y1[:, None] - fr) ** 2 + (y2[:, None] - fr) ** 2) / (SIG * SIG)
    logp0 = model['log_prior'][None, :] - 0.5 * d0
    p0 = softmax_rows(logp0)
    a0 = np.sqrt(d0.min(axis=1) / 2.0)
    return d0, logp0, p0, a0


def class_posteriors(model, p):
    out = np.empty((p.shape[0], len(model['cls_names'])))
    for c, idx in enumerate(model['cls_idx']):
        out[:, c] = p[:, idx].sum(axis=1)
    return out


def w_of_a(a0):
    return np.clip((np.asarray(a0, dtype=float) - W.W_LO) / W.W_SPAN, 0.0, 1.0)


def relative_value(p, model, step_sigma=0.05, return_info=False):
    """D(x) = E_y[max_c p(c|H,x,y)] - max_c p(c|H) for the five probe positions."""
    E = p.shape[0]
    cp0 = class_posteriors(model, p)
    base = cp0.max(axis=1)
    D = np.zeros((E, W.N_X))
    info = {'step_sigma': float(step_sigma), 'max_norm_dev': 0.0, 'grid': []}
    for xi in range(W.N_X):
        m = model['f_probe'][:, xi]
        lo = float(m.min() - 6.0 * SIG)
        hi = float(m.max() + 6.0 * SIG)
        step = float(step_sigma * SIG)
        K = int(math.ceil((hi - lo) / step)) + 1
        z = np.linspace(lo, lo + step * (K - 1), K)
        Lk = np.exp(-0.5 * ((z[:, None] - m[None, :]) / SIG) ** 2)   # (K,H)
        mass = np.zeros((E, K))
        maxc = np.zeros((E, K))
        for c, idx in enumerate(model['cls_idx']):
            mc = p[:, idx] @ Lk[:, idx].T
            mass += mc
            np.maximum(maxc, mc, out=maxc)
        g = mass / (SIG * math.sqrt(2.0 * math.pi))
        D[:, xi] = np.clip((maxc / (SIG * math.sqrt(2.0 * math.pi))).sum(axis=1) * step - base, 0.0, 1.0)
        info['max_norm_dev'] = max(info['max_norm_dev'],
                                   float(np.abs(g.sum(axis=1) * step - 1.0).max()))
        info['grid'].append({'x': float(W.X_PROBES[xi]), 'lo': lo, 'hi': hi, 'K': K,
                             'step': step})
    if return_info:
        return D, info
    return D


def union_length(L, U, surv, window):
    """Length of the union of intervals [L,U] (rows) clipped to [-window, window]."""
    E = L.shape[0]
    l = np.clip(L, -window, window)
    u = np.clip(U, -window, window)
    valid = surv & (u > l)
    lv = np.where(valid, l, np.inf)
    uv = np.where(valid, u, -np.inf)
    order = np.argsort(lv, axis=1)
    ls = np.take_along_axis(lv, order, axis=1)
    us = np.take_along_axis(uv, order, axis=1)
    prev = np.maximum.accumulate(
        np.concatenate([np.full((E, 1), -np.inf), us[:, :-1]], axis=1), axis=1)
    start = np.maximum(ls, prev)
    contrib = np.maximum(0.0, us - start)
    return contrib.sum(axis=1)


def absolute_value(d_hist, model, n_obs, k=W.K_TOL, windows=W.Q_WINDOWS):
    """Q(x) = 1 - union coverage / (2*0.40) in residual coordinates y - x.

    intervals: for each h with d_h <= (n_obs+1) k^2, radius sigma*sqrt((n_obs+1)k^2 - d_h),
    centre f_h(x) - x.  severe = no h survives (union empty at every x).
    """
    E = d_hist.shape[0]
    budget = (n_obs + 1) * k * k
    surv = d_hist <= budget
    rad = np.where(surv, SIG * np.sqrt(np.maximum(budget - d_hist, 0.0)), np.nan)
    severe = ~surv.any(axis=1)
    Qwin = {w: np.zeros((E, W.N_X)) for w in windows}
    for xi in range(W.N_X):
        c = (model['f_probe'][:, xi] - W.X_PROBES[xi])[None, :]
        L = c - rad
        U = c + rad
        for w in windows:
            union = union_length(L, U, surv, w)
            Qwin[w][:, xi] = 1.0 - union / (2.0 * w)
    return {'Q': Qwin[W.Q_WINDOW], 'Qsens': Qwin, 'severe': severe,
            'surv_count': surv.sum(axis=1), 'budget': float(budget), 'k': float(k)}


def trajectory(model, ep, action):
    """Full short-episode trajectory for one chosen action per episode.

    action (E,) in {-1 (skip), 0..4}; uses pre-drawn probe noise and the one regular
    follow-up reading y3.  Returns posteriors, fit statistics a0/a1/a2, T, sealed
    predictive interval of the regular follow-up.
    """
    E = ep['n']
    action = np.asarray(action, dtype=int)
    d0, logp0, p0, a0 = base_state(model, ep['y1'], ep['y2'])
    has = action >= 0
    ai = np.where(has, action, 0)
    zsel = ep['probe_z'][np.arange(E), ai]
    fp = model['f_probe'][:, ai].T                      # (E,H)
    dz = np.zeros_like(d0)
    dz[has] = ((zsel[has, None] - fp[has]) / SIG) ** 2
    d1 = d0 + dz
    logp1 = logp0 - 0.5 * dz
    p1 = softmax_rows(logp1)
    n_obs1 = 2.0 + has.astype(float)
    a1 = np.sqrt(d1.min(axis=1) / n_obs1)
    f_reg = model['f_reg']
    m1 = p1 @ f_reg
    v1 = SIG * SIG + p1 @ (f_reg * f_reg) - m1 * m1
    sd1 = np.sqrt(np.maximum(v1, SIG * SIG))
    lo = m1 - W.T95_Z * sd1
    hi = m1 + W.T95_Z * sd1
    dz3 = ((ep['y3'][:, None] - f_reg[None, :]) / SIG) ** 2
    d2 = d1 + dz3
    p2 = softmax_rows(logp0 - 0.5 * d2)
    n_obs2 = n_obs1 + 1.0
    a2 = np.sqrt(d2.min(axis=1) / n_obs2)
    T = np.maximum(a0, a2)
    T = np.where(has, np.maximum(T, a1), T)
    miss = (ep['y3'] < lo) | (ep['y3'] > hi)
    return dict(d0=d0, logp0=logp0, p0=p0, a0=a0, has=has, action=action, zsel=zsel,
                d1=d1, logp1=logp1, p1=p1, a1=a1, a2=a2, n_obs1=n_obs1, n_obs2=n_obs2,
                seal_mean=m1, seal_sd=sd1, seal_lo=lo, seal_hi=hi,
                d2=d2, p2=p2, T=T, interval_miss=miss)


def decide(model, traj, threshold, a0_gate=None, mode='standard'):
    """Alarm gate, interval-miss local revision and final decision posterior."""
    E = traj['p2'].shape[0]
    if mode == 'all_pause':
        alarm = np.ones(E, dtype=bool)
    elif mode == 'no_alarm':
        alarm = np.zeros(E, dtype=bool)
    else:
        alarm = traj['T'] > float(threshold)
        if mode == 'd_history_alarm':
            alarm = alarm | (traj['a0'] > float(a0_gate))
    cp1 = class_posteriors(model, traj['p1'])
    mapc = cp1.argmax(axis=1)
    rev_want = traj['interval_miss'] & ~alarm
    keep = model['cls'][None, :] != mapc[:, None]
    pe = traj['p2'] * keep
    ssum = pe.sum(axis=1)
    rev_ok = rev_want & (ssum > 1e-12)
    rev_fail = rev_want & (ssum <= 1e-12)
    p_exec = np.where(rev_ok[:, None], pe / np.maximum(ssum, 1e-300)[:, None], traj['p2'])
    paused_pre = alarm | rev_fail | (mode == 'all_pause')
    return dict(alarm=alarm, mapc_seal=mapc, revision=rev_ok, revision_failed=rev_fail,
                p_exec=p_exec, paused_pre=paused_pre)


def plan_scores(ok, p_exec, chunk=384):
    """Choose the impulse maximizing posterior expected terminal hit.

    ok: (E,H,151) bool; p_exec: (E,H).  Returns best index, best probability, feasible.
    """
    E, H, J = ok.shape
    best = np.zeros(E, dtype=int)
    bscore = np.zeros(E)
    for s in range(0, E, chunk):
        e = min(E, s + chunk)
        sc = np.einsum('eh,ehj->ej', p_exec[s:e], ok[s:e].astype(np.float64))
        b = sc.argmax(axis=1)
        best[s:e] = b
        bscore[s:e] = sc[np.arange(e - s), b]
    return best, bscore, bscore > 0.0


def build_ok_table(model, ep, chunk=256):
    """Terminal hit indicator ok[e,h,j] for one model grid and episode workpieces."""
    e_vals = np.unique(model['e'])
    e_idx = np.searchsorted(e_vals, model['e'])
    E = ep['n']
    H = model['n_h']
    ok = np.empty((E, H, W.N_ACTIONS), dtype=bool)
    for s in range(0, E, chunk):
        e = min(E, s + chunk)
        X, hit = W.terminal_motion(ep['task_m'][s:e][:, None], ep['task_mu'][s:e][:, None],
                                   e_vals[None, :], W.ACTIONS)
        goal_h = (ep['goal_cam'][s:e][:, None] - model['a'][None, :]) / model['s'][None, :]
        X_h = X[:, e_idx, :]
        hit_h = hit[:, e_idx, :]
        ok[s:e] = hit_h & (np.abs(X_h - goal_h[:, :, None]) <= W.TOL)
    return ok


def all_zero_hit_score(ok, p_exec):
    return plan_scores(ok, p_exec)[1] <= 0.0
