"""HW-08 baselines and shared selection rules.

All methods share the same in-library (or extended) posterior, the same regular
follow-up reading y3, the same pre-drawn probe noise per action, the same alarm
calibration protocol and the same terminal planner.  What differs is the probe
selection rule (or the alarm gate), as declared in the HW-08 protocol.
"""
import math
import numpy as np
import world as W
import policy as P

FIXED_W_MAP = {name: val for name, val in W.CONST_W_CANDIDATES}


def _argmax_first(a):
    return np.argmax(a, axis=1)


def blend_select(D, Q, w, severe, use_severe=True):
    """U = (1-w) D + w Q - 0.015; skip if max U <= 0 (or severe mismatch)."""
    w = np.asarray(w, dtype=float)
    if w.ndim == 0:
        U = (1.0 - w) * D + w * Q - W.PROBE_COST
    else:
        U = (1.0 - w[:, None]) * D + w[:, None] * Q - W.PROBE_COST
    best = _argmax_first(U)
    E = D.shape[0]
    maxu = U[np.arange(E), best]
    act = np.where(maxu <= 0.0, -1, best)
    if use_severe:
        act = np.where(severe, -1, act)
    return act.astype(int)


def selection_useful_U(D, Q, a0, severe):
    """Demo-policy utility arrays and classification of the episode's motivation."""
    w = P.w_of_a(a0)
    U = (1.0 - w[:, None]) * D + w[:, None] * Q - W.PROBE_COST
    xD = _argmax_first(D)
    xQ = _argmax_first(Q)
    E = D.shape[0]
    ei = np.arange(E)
    maxu = U[ei, _argmax_first(U)]
    xstar = np.where(severe | (maxu <= 0.0), -1, _argmax_first(U))
    gap = np.abs(U[ei, xD] - U[ei, xQ])
    contested = (xD != xQ) & (gap > 1e-6)
    # motivation classes
    mot = np.empty(E, dtype=object)
    for e in range(E):
        if severe[e]:
            mot[e] = '原本已失配'
        elif xstar[e] < 0:
            mot[e] = '跳过'
        elif xD[e] == xQ[e]:
            mot[e] = '目标一致'
        elif gap[e] <= 1e-6:
            mot[e] = '无差异'
        elif xstar[e] == xD[e]:
            mot[e] = '辨识'
        elif xstar[e] == xQ[e]:
            mot[e] = '质疑'
        else:
            mot[e] = '折中'
    return dict(w=w, U=U, xD=xD, xQ=xQ, xstar=xstar, maxU=maxu,
                gap=gap, contested=contested, motivation=mot)


def select_actions(method, D, Q, a0, severe, w_shuffled=None):
    """Return chosen action per episode: -1 skip, 0..4 probe at X_PROBES[idx]."""
    E = D.shape[0]
    if method in ('skip', 'all_pause'):
        return np.full(E, -1, dtype=int)
    if method in ('fixed_0', 'fixed_1', 'fixed_2', 'fixed_3', 'fixed_4'):
        return np.full(E, int(method[-1]), dtype=int)
    if method == 'pure_d':
        return _argmax_first(D).astype(int)
    if method == 'pure_q':
        return np.where(severe, -1, _argmax_first(Q)).astype(int)
    if method in FIXED_W_MAP:
        w = FIXED_W_MAP[method]
        return blend_select(D, Q, w, severe, use_severe=(w > 0.0))
    if method in ('adaptive', 'no_alarm_forced', 'extended_bma'):
        w = P.w_of_a(a0)
        return blend_select(D, Q, w, severe, use_severe=True)
    if method == 'shuffled_w':
        return blend_select(D, Q, w_shuffled, severe, use_severe=True)
    if method == 'd_history_alarm':
        return _argmax_first(D).astype(int)
    raise ValueError('no selection rule for ' + method)


def shuffled_weights(a0, seed, salt_base):
    """Permutation of the demo w(a(H)) vector within one seed (distribution preserved)."""
    w = P.w_of_a(a0)
    rng = np.random.default_rng(int(salt_base) + int(seed))
    return w[rng.permutation(len(w))]


def order_stat_threshold(T, groups, lib_groups=W.LIB_GROUPS, q=W.ALARM_Q):
    """max over library groups of the ceil((n+1) q)-th sorted T (1-based); +inf if out of range."""
    per_group = {}
    thr = -np.inf
    for g in lib_groups:
        vals = np.sort(np.asarray(T)[groups == g])
        n = len(vals)
        rank = int(math.ceil((n + 1) * q))
        if rank > n:
            val = float('inf')
        else:
            val = float(vals[rank - 1])
        per_group[g] = {'n': n, 'rank_1based': rank, 'value': val}
        thr = max(thr, val)
    return float(thr), per_group


# ---------------------------------------------------------------- strong action baseline
def strong_library(n_wp=8, seed=W.STRONG_LIB_SEED):
    """Small pre-sampled workpiece library for the strong action baseline.

    Drawn once from independent seed 10999 (disjoint from every evaluation seed and
    from every episode's own workpiece); neither the episode's future workpiece nor its
    goal_cam is read by this baseline.
    """
    rng = np.random.default_rng(int(seed))
    return dict(task_m=rng.uniform(*W.VERIFY_SLIDER_M, n_wp),
                task_mu=rng.uniform(*W.VERIFY_SLIDER_MU, n_wp),
                goal_phys=rng.uniform(*W.VERIFY_GOALS, n_wp))


_STRONG_CACHE = {}


def strong_tables(model):
    key = model['kind']
    if key not in _STRONG_CACHE:
        lib = strong_library()
        e_vals = np.unique(model['e'])
        e_idx = np.searchsorted(e_vals, model['e'])
        X, hit = W.terminal_motion(lib['task_m'][:, None], lib['task_mu'][:, None],
                                   e_vals[None, :], W.ACTIONS)
        _STRONG_CACHE[key] = (lib, e_idx, X, hit)
    return _STRONG_CACHE[key]


def strong_select(ep, model, p0, seed, M=16, chunk=128):
    """Expected terminal-hit gain per probe using prior-predictive simulation.

    Approximation scale: M=16 prior-predictive draws (h' ~ p(H0), y, y3) per episode,
    each paired cyclically with the 8-workpiece fixed library; posterior planning over
    the same 76-point grid and 151 impulses.  No episode-specific workpiece is read.
    """
    lib, e_idx, Xlib, hitlib = strong_tables(model)
    n_wp = len(lib['task_m'])
    E = ep['n']
    H = model['n_h']
    hsel = np.empty((E, M), dtype=int)
    eps_y = np.empty((E, M, W.N_X))
    eps_r = np.empty((E, M))
    for e in range(E):
        rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(ep['split_idx'][e]), 7)))
        hsel[e] = rng.choice(H, size=M, p=p0[e])
        eps_y[e] = rng.normal(0.0, W.SIGMA, (M, W.N_X))
        eps_r[e] = rng.normal(0.0, W.SIGMA, M)
    wp_idx = np.arange(M) % n_wp
    gp_wp = lib['goal_phys'][wp_idx]
    E_hit = np.zeros((E, W.N_X))
    E_skip = np.zeros(E)
    f_probe = model['f_probe']
    f_reg = model['f_reg']
    log_prior = model['log_prior']
    for s in range(0, E, chunk):
        e = min(E, s + chunk)
        C = e - s
        hs = hsel[s:e]
        goal_cam = model['a'][hs] + model['s'][hs] * gp_wp[None, :]
        r3 = f_reg[hs] + eps_r[s:e]
        # posterior with r3 only (skip branch)
        lp_skip = log_prior[None, None, :] - 0.5 * ((r3[:, :, None] - f_reg[None, None, :]) / W.SIGMA) ** 2
        p_skip = P.softmax_rows(lp_skip.reshape(C * M, H)).reshape(C, M, H)
        m_hit_x = np.zeros((C, W.N_X))
        m_skip = np.zeros(C)
        for mm in range(M):
            wp = wp_idx[mm]
            target = (goal_cam[:, mm][:, None] - model['a'][None, :]) / model['s'][None, :]
            Xh = Xlib[wp][e_idx]                       # (H,151)
            okm = hitlib[wp][e_idx] & (np.abs(Xh[None, :, :] - target[:, :, None]) <= W.TOL)
            okf = okm.astype(np.float64)
            sc = np.einsum('ch,chj->cj', p_skip[:, mm, :], okf)
            m_skip += sc.max(axis=1) / M
        for xi in range(W.N_X):
            yx = f_probe[hs, xi] + eps_y[s:e, :, xi]            # (C,M)
            lp = (log_prior[None, None, :]
                  - 0.5 * ((yx[:, :, None] - f_probe[None, None, :, xi]) / W.SIGMA) ** 2
                  - 0.5 * ((r3[:, :, None] - f_reg[None, None, :]) / W.SIGMA) ** 2)
            p = P.softmax_rows(lp.reshape(C * M, H)).reshape(C, M, H)
            for mm in range(M):
                wp = wp_idx[mm]
                target = (goal_cam[:, mm][:, None] - model['a'][None, :]) / model['s'][None, :]
                Xh = Xlib[wp][e_idx]
                okm = hitlib[wp][e_idx] & (np.abs(Xh[None, :, :] - target[:, :, None]) <= W.TOL)
                okf = okm.astype(np.float64)
                sc = np.einsum('ch,chj->cj', p[:, mm, :], okf)
                m_hit_x[:, xi] += sc.max(axis=1) / M
        E_hit[s:e] = m_hit_x
        E_skip[s:e] = m_skip
    U = E_hit - E_skip[:, None] - W.PROBE_COST
    best = _argmax_first(U)
    maxu = U[np.arange(E), best]
    act = np.where(maxu <= 0.0, -1, best)
    return act.astype(int), {'U': U, 'E_hit': E_hit, 'E_skip': E_skip}
