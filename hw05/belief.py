"""HW-05 policy layer: hypothesis space, joint posterior, repair rules and decision losses.

No truth simulator and no scoring here. Inputs are public parameters, the first reading,
the chosen probe and its single scalar reading. Hypotheses are (cause in W/S/O, delta on
a fixed grid); the fitter integrates over delta by likelihood instead of inverting the
equal-observation construction.
"""
import numpy as np

from .config import (CFG, SIGMA, E0, L0, M0, MU0, J0, PROBES, PROBE_NAMES,
                     IMPULSES, TERM_WALL, TERM_TIME, TOL)
from . import kinematics as K

CAUSES = ('W', 'S', 'O')
RULES = ('keep', 'physics', 'camera', 'mix')
N_ACT = len(IMPULSES)


def delta_grid(kind='controlled'):
    n = CFG['controlled']['delta_grid'] if kind == 'controlled' else CFG['online']['delta_grid']
    return np.linspace(CFG['controlled']['delta'][0], CFG['controlled']['delta'][1], n)


def probe_cost(probe, L0v, scale=1.0):
    spec = PROBES[probe]
    c = CFG['design']['cost']
    if spec['type'] == 'none':
        return 0.0
    if spec['type'] == 'static':
        return scale * c['cal']
    wall = L0v if spec['wall'] == 'L0' else spec['wall']
    return scale * (c['collision'] * spec['J'] / J0 + c['move'] * abs(wall - L0v))


class StateSpace:
    """Discrete hypothesis space (cause, delta) for known m, mu, e0, L0."""

    def __init__(self, m, mu, e0, L0v, deltas):
        self.m, self.mu, self.e0, self.L0 = float(m), float(mu), float(e0), float(L0v)
        self.deltas = np.asarray(deltas, dtype=float)
        self.K = len(self.deltas)
        self.e1 = self.e0 - self.deltas
        self.s = (self.e1 / self.e0) ** 2
        self.a = self.L0 * (1.0 - self.s)
        self.prior = np.full((3, self.K), 1.0 / (3 * self.K))
        self.means = {p: self._probe_means(p) for p in PROBE_NAMES}
        # first reading: O carries the matched offset, so all three causes share the W mean
        x1 = self.means['retest'][0]
        self.first_means = np.stack([x1, self.means['retest'][1], x1])

    def _probe_means(self, probe):
        spec = PROBES[probe]
        if spec['type'] == 'none':
            return None
        out = np.zeros((3, self.K))
        if spec['type'] == 'static':
            out[1] = self.a
            return out
        wall = self.L0 if spec['wall'] == 'L0' else spec['wall']
        j = spec['J']
        x0, _ = K.stop_x(self.m, self.mu, self.e0, j, wall)
        x1, _ = K.stop_x(self.m, self.mu, self.e1, j, wall)
        out[0] = x1
        out[1] = self.L0 + self.s * (x0 - self.L0)
        out[2] = x0
        return out

    def likelihood(self, probe, z):
        means = self.means[probe]
        return np.exp(-0.5 * ((z - means) / SIGMA) ** 2)

    def posterior_first(self, y1):
        lik = np.exp(-0.5 * ((y1 - self.first_means) / SIGMA) ** 2)
        p = self.prior * lik
        return p / p.sum()

    def posterior_after(self, p, probe, z):
        if probe == 'skip' or z is None:
            return p
        q = p * self.likelihood(probe, z)
        s = q.sum()
        if not np.isfinite(s) or s <= 0:
            return p
        return q / s

    def posterior_online(self, p_state):
        Kk = self.K
        p = np.zeros((3, Kk))
        p[0] = p_state[1:1 + Kk]
        p[1] = p_state[1 + Kk:1 + 2 * Kk]
        p[2, 0] = p_state[0]
        return p


def marginals(p):
    ph = p.sum(axis=-1)
    pdh = p / np.maximum(ph[..., None], 1e-300)
    return ph, pdh


def rule_models(p, space):
    """Model dict per rule. p shape (..., 3, K). Each model: pW, eW, a, s (shapes ...)."""
    ph, pdh = marginals(p)
    pW = ph[..., 0]
    pS = ph[..., 1]
    e_hat = np.where(pW > 1e-12, (pdh[..., 0, :] * space.e1).sum(-1), space.e0)
    s_hat = np.where(pS > 1e-12, (pdh[..., 1, :] * space.s).sum(-1), 1.0)
    e_hat = np.clip(e_hat, 0.40, 0.80)
    a_hat = space.L0 * (1.0 - s_hat)
    zero = np.zeros_like(e_hat)
    one = np.ones_like(e_hat)
    e0 = np.full_like(e_hat, space.e0)
    models = {
        'keep': {'pW': zero, 'eW': e0, 'a': zero, 's': one},
        'physics': {'pW': one, 'eW': e_hat, 'a': zero, 's': one},
        'camera': {'pW': zero, 'eW': e0, 'a': a_hat, 's': s_hat},
        'mix': {'pW': pW, 'eW': e_hat, 'a': pS * a_hat, 's': pS * s_hat + (1.0 - pS) * one},
    }
    return models, ph


def error_write_prob(rule, ph):
    """Error-write probability for each cause under posterior cause probabilities ph (3,)."""
    if rule == 'physics':
        return ph[1] + ph[2]
    if rule == 'camera':
        return ph[0] + ph[2]
    return 0.0


class HitTables:
    """Terminal success sets on a restitution grid for fixed virtual tasks (policy-side)."""

    def __init__(self, tasks, e_grid):
        self.e_grid = np.asarray(e_grid, dtype=float)
        self.e_lo = float(self.e_grid[0])
        self.e_step = float(self.e_grid[1] - self.e_grid[0])
        self.n_e = len(self.e_grid)
        m = np.asarray(tasks['m'], float)[:, None, None]
        mu = np.asarray(tasks['mu'], float)[:, None, None]
        goal = np.asarray(tasks['goal'], float)[:, None, None]
        js = IMPULSES[None, None, :]
        x, hit = K.forward(m, mu, self.e_grid[None, :, None], js, TERM_WALL, TERM_TIME)
        self.hit = hit & (np.abs(x - goal) <= TOL)          # (T, E, J) bool
        self.x = x
        anyhit = self.hit.any(axis=2)                        # (T, E)
        first = np.argmax(self.hit, axis=2)
        last = self.hit.shape[2] - 1 - np.argmax(self.hit[:, :, ::-1], axis=2)
        # if no action hits, choose the hit action closest in position to the goal
        err = np.where(hit, np.abs(x - goal), np.inf)
        fallback = np.argmin(err, axis=2)
        self.jstar = np.where(anyhit, (first + last) // 2, fallback)   # (T, E)
        row = self.hit[0]                                    # (E, J) for single-task value
        lo = np.where(row.any(axis=1), np.argmax(row, axis=1), -1)
        hi = np.where(row.any(axis=1), self.hit.shape[2] - 1 - np.argmax(row[:, ::-1], axis=1), -2)
        self.intervals = np.stack([lo, hi], axis=1)

    def idx(self, e):
        e = np.asarray(e, dtype=float)
        return np.clip(np.rint((e - self.e_lo) / self.e_step).astype(int), 0, self.n_e - 1)

    def H(self, te_values):
        """(K+1, n_e): mean success rate of the jstar policy under true te."""
        te_idx = self.idx(te_values)
        T = self.hit.shape[0]
        out = np.zeros((len(te_idx), self.n_e))
        rows = np.arange(T)[:, None]
        for i, te in enumerate(te_idx):
            out[i] = self.hit[rows, te, self.jstar].mean(axis=0)
        return out


def max_hit_prob(w_te, intervals):
    """Max over actions of sum_te w_te * 1[action in interval_te]. w_te shape (..., E)."""
    lo, hi = intervals[:, 0], intervals[:, 1]
    valid = (lo >= 0) & (hi >= lo)
    cands = set()
    for i in np.flatnonzero(valid):
        for c in (lo[i], hi[i] + 1):
            if 0 <= c < N_ACT:
                cands.add(int(c))
    if not cands:
        return np.zeros(w_te.shape[:-1])
    C = np.array(sorted(cands))
    M = ((C[None, :] >= lo[:, None]) & (C[None, :] <= hi[:, None]) & valid[:, None]).astype(float)
    return (w_te @ M).max(axis=-1)


class LossTables:
    """Losses of repair rules under true (cause, delta) for a given hypothesis space."""

    def __init__(self, space, hit_tables):
        self.space = space
        self.ht = hit_tables
        d = CFG['design']
        self.ruler = np.linspace(CFG['evaluate']['verify']['ruler'][0],
                                 CFG['evaluate']['verify']['ruler'][1], d['ruler_points'])
        self.rx = float(self.ruler.mean())
        self.rx2 = float((self.ruler ** 2).mean())
        self.cam_scale = d['cam_loss_scale']
        self.stop_scale = d['stop_loss_scale']
        self.te_values = np.concatenate([space.e1, [space.e0]])
        self.H = hit_tables.H(self.te_values)                # (K+1, n_e)
        self.a_true = np.zeros((3, space.K))
        self.s_true = np.ones((3, space.K))
        self.a_true[1] = space.a
        self.s_true[1] = space.s
        sg = d['stop_grid']
        LL, JJ = np.meshgrid(np.asarray(sg['walls'], float), np.asarray(sg['impulses'], float), indexing='ij')
        LL = LL.ravel()
        JJ = JJ.ravel()
        xm, _ = K.stop_x(space.m, space.mu, hit_tables.e_grid[:, None], JJ[None, :], LL[None, :])
        xt, _ = K.stop_x(space.m, space.mu, self.te_values[:, None], JJ[None, :], LL[None, :])
        self.StopM = np.abs(xm[:, None, :] - xt[None, :, :]).mean(axis=2) / self.stop_scale  # (n_e, K+1)

    def model_losses(self, pW, eW, a, s):
        """Losses (Z,3,K) for explicit model parameters (arrays shape (Z,))."""
        pW = np.atleast_1d(np.asarray(pW, float))
        eW = np.atleast_1d(np.asarray(eW, float))
        a = np.atleast_1d(np.asarray(a, float))
        s = np.atleast_1d(np.asarray(s, float))
        Z = len(pW)
        K = self.space.K
        e0_idx = int(self.ht.idx(self.space.e0))
        eW_idx = self.ht.idx(eW)
        hit = (1.0 - pW)[:, None] * self.H[:, e0_idx][None, :] + pW[:, None] * self.H[:, eW_idx].T
        Lc = np.empty((Z, 3, K))
        Lc[:, 0, :] = 1.0 - hit[:, :K]
        Lc[:, 1, :] = 1.0 - hit[:, K:K + 1]
        Lc[:, 2, :] = 1.0 - hit[:, K:K + 1]
        da = a[:, None, None] - self.a_true[None]
        ds = s[:, None, None] - self.s_true[None]
        La = (da * da + 2.0 * da * ds * self.rx + ds * ds * self.rx2) / (self.cam_scale ** 2)
        stop = (1.0 - pW)[:, None] * self.StopM[e0_idx, :][None, :] + pW[:, None] * self.StopM[eW_idx, :]
        Ls = np.empty((Z, 3, K))
        Ls[:, 0, :] = stop[:, :K]
        Ls[:, 1, :] = stop[:, K:K + 1]
        Ls[:, 2, :] = stop[:, K:K + 1]
        return Lc, La, Ls

    def rule_losses(self, p):
        """Losses for the four repair rules given posterior p (Z,3,K)."""
        p = np.asarray(p, dtype=float)
        if p.ndim == 2:
            p = p[None]
        Z = p.shape[0]
        models, ph = rule_models(p, self.space)
        K = self.space.K
        Lc = np.empty((Z, 4, 3, K))
        La = np.empty((Z, 4, 3, K))
        Ls = np.empty((Z, 4, 3, K))
        for ri, r in enumerate(RULES):
            m = models[r]
            lc, la, ls = self.model_losses(np.broadcast_to(m['pW'], (Z,)),
                                           np.broadcast_to(m['eW'], (Z,)),
                                           np.broadcast_to(m['a'], (Z,)),
                                           np.broadcast_to(m['s'], (Z,)))
            Lc[:, ri] = lc
            La[:, ri] = la
            Ls[:, ri] = ls
        # indicator: rule hard-writes a wrong model component under cause h
        err = np.zeros((Z, 4, 3))
        err[:, 1, 1] = 1.0   # physics rewrite when cause is S
        err[:, 1, 2] = 1.0   # physics rewrite when cause is O
        err[:, 2, 0] = 1.0   # camera rewrite when cause is W
        err[:, 2, 2] = 1.0   # camera rewrite when cause is O
        return {'L_ctrl': Lc, 'L_cam': La, 'L_stop': Ls, 'errwrite': err, 'models': models, 'ph': ph}

    def expected(self, p, losses, rule_idx=None, lam=0.0, keys=('L_ctrl',)):
        """Expected penalized loss under posterior p (Z,3,K). Returns (Z,) or (Z,4)."""
        p = np.asarray(p, dtype=float)
        if p.ndim == 2:
            p = p[None]
        L = sum(losses[k] for k in keys)
        exp = np.einsum('zhk,zrhk->zr', p, L)
        if lam:
            exp = exp + lam * np.einsum('zh,zrh->zr', losses['ph'], losses['errwrite'])
        if rule_idx is None:
            return exp
        return exp[:, rule_idx]


def probe_scores(space, tables, p, lams, cost_scale=1.0, z_count=None):
    """Value functions of each candidate probe given posterior p (3,K).

    Returns dict probe -> {'cost','value_ctrl' (per lam),'value_multi','value_single','mi','sep'}.
    The expected value integrates over the probe reading on a fixed z grid.
    """
    Zc = int(z_count or CFG['design']['z_grid'])
    ht = tables.ht
    intervals = ht.intervals[ht.idx(tables.te_values)]
    out = {}
    for probe in PROBE_NAMES:
        cost = probe_cost(probe, space.L0, cost_scale)
        if probe == 'skip':
            out[probe] = {'cost': 0.0, 'skip': True, 'value_ctrl': np.zeros(len(lams)),
                          'value_multi': 0.0, 'value_single': 0.0, 'mi': 0.0, 'sep': 0.0}
            continue
        means = space.means[probe]
        m_flat = means.reshape(-1)
        w_state = p.reshape(-1)
        lo = m_flat.min() - 3.5 * SIGMA
        hi = m_flat.max() + 3.5 * SIGMA
        z = np.linspace(lo, hi, Zc)
        dens = (w_state[None, :] * np.exp(-0.5 * ((z[:, None] - m_flat[None, :]) / SIGMA) ** 2)).sum(1)
        dens /= np.sqrt(2.0 * np.pi) * SIGMA
        w = dens * (z[1] - z[0])
        w = w / w.sum()
        lik = np.exp(-0.5 * ((z[:, None, None] - means[None, :, :]) / SIGMA) ** 2)
        pk = p[None] * lik
        pk = pk / pk.sum(axis=(1, 2), keepdims=True)
        L0 = tables.rule_losses(p[None])
        Lk = tables.rule_losses(pk)
        ph0 = p.sum(1)
        phk = pk.sum(2)
        vc = []
        keys_all = ('L_ctrl', 'L_cam', 'L_stop')
        for lam in lams:
            r0 = tables.expected(p[None], L0, lam=lam, keys=keys_all).min(axis=1)[0]
            rk = tables.expected(pk, Lk, lam=lam, keys=keys_all).min(axis=1)
            vc.append(float(r0 - (w * rk).sum() - cost))
        r0m = tables.expected(p[None], L0, lam=0.0, keys=keys_all).min(axis=1)[0]
        rkm = tables.expected(pk, Lk, lam=0.0, keys=keys_all).min(axis=1)
        v_multi = float(r0m - (w * rkm).sum() - cost)
        w_te0 = np.concatenate([p[0], [p[1].sum() + p[2].sum()]])
        w_tek = np.concatenate([pk[:, 0, :],
                                (pk[:, 1, :].sum(1) + pk[:, 2, :].sum(1))[:, None]], axis=1)
        m0 = float(max_hit_prob(w_te0[None], intervals)[0])
        mk = max_hit_prob(w_tek, intervals)
        v_single = float((w * mk).sum() - m0 - cost)
        mi = float((w * (phk * np.log(np.maximum(phk, 1e-300) / np.maximum(ph0[None], 1e-300))).sum(1)).sum())
        p_dh_k = pk / np.maximum(phk[:, :, None], 1e-300)
        mean_h = np.einsum('zhk,hk->zh', p_dh_k, means)
        sep_z = (phk[:, 0] * phk[:, 1] * np.abs(mean_h[:, 0] - mean_h[:, 1])
                 + phk[:, 0] * phk[:, 2] * np.abs(mean_h[:, 0] - mean_h[:, 2])
                 + phk[:, 1] * phk[:, 2] * np.abs(mean_h[:, 1] - mean_h[:, 2])) / SIGMA
        sep = float((w * sep_z).sum())
        out[probe] = {'cost': cost, 'skip': False, 'value_ctrl': np.array(vc),
                      'value_multi': v_multi, 'value_single': v_single, 'mi': mi, 'sep': sep}
    return out


def virtual_tasks():
    """Fixed virtual task distribution used by every policy (never hold-out tasks)."""
    rng = np.random.default_rng(np.random.SeedSequence(CFG['seeds']['virtual']))
    n = CFG['counts']['virtual_tasks']
    return {'goal': rng.uniform(*CFG['evaluate']['verify']['goals'], n),
            'm': rng.uniform(*CFG['evaluate']['verify']['slider_m'], n),
            'mu': rng.uniform(*CFG['evaluate']['verify']['slider_mu'], n)}


def default_hit_tables():
    lo, hi, n = CFG['design']['e_grid']
    return HitTables(virtual_tasks(), np.linspace(lo, hi, int(n)))


class OnlineFilter:
    """HMM over stable (N), weak wall W_k and camera drift S_k for the online loop."""

    def __init__(self, space):
        self.space = space
        Kk = space.K
        self.K = Kk
        self.n = 1 + 2 * Kk
        j_arr = np.array([J0], dtype=float)
        x0, _ = K.stop_x(space.m, space.mu, space.e0, j_arr, space.L0)
        x1, _ = K.stop_x(space.m, space.mu, space.e1, j_arr, space.L0)
        self.x0 = float(np.ravel(x0)[0])
        x1 = np.ravel(x1)
        self.reg_mean = np.concatenate([[self.x0], x1, space.L0 + space.s * (self.x0 - space.L0)])
        self.h = CFG['online']['hazard']
        self.rev = CFG['online']['revert']
        self.p = np.zeros(self.n)
        self.p[0] = 1.0
        self.probe_mean = {}
        for pr in PROBE_NAMES:
            if PROBES[pr]['type'] == 'none':
                self.probe_mean[pr] = None
                continue
            v = np.zeros(self.n)
            v[0] = space.means[pr][2, 0]
            v[1:1 + Kk] = space.means[pr][0]
            v[1 + Kk:1 + 2 * Kk] = space.means[pr][1]
            self.probe_mean[pr] = v

    def reset(self):
        self.p = np.zeros(self.n)
        self.p[0] = 1.0

    def transition(self):
        K, h, rev = self.K, self.h, self.rev
        p = self.p
        new = np.zeros(self.n)
        changed = p[1:].sum()
        new[0] = p[0] * (1.0 - h) + rev * changed
        new[1:1 + K] = p[1:1 + K] * (1.0 - rev) + h / (2.0 * K) * p[0]
        new[1 + K:] = p[1 + K:] * (1.0 - rev) + h / (2.0 * K) * p[0]
        self.p = new

    def observe(self, mean_vec, z):
        lik = np.exp(-0.5 * ((z - mean_vec) / SIGMA) ** 2)
        q = self.p * lik
        s = q.sum()
        if s > 0 and np.isfinite(s):
            self.p = q / s

    def step_regular(self, y):
        self.transition()
        self.observe(self.reg_mean, y)
        return self.p

    def step_probe(self, probe, z):
        if probe != 'skip' and z is not None:
            self.observe(self.probe_mean[probe], z)
        return self.p
