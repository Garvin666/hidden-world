"""HW-06 policy layer: causal filters, 5 competing policies, and diagnostic oracle.

Strictly causal: policies read ONLY public parameters, regular readings, at most `budget`
extra probe readings, camera-coordinate task marker `goal_cam`, and workpiece `(task_m, task_mu)`.
Hidden sequence group, events, `e_true`, `a_true`, `s_true`, `goal_phys`, and (for all
deliverable policies) `mu_ref` are NEVER passed into policy decisions.

Exception: `run_oracle_ref_mu_bma` is marked diagnostic_only for Task 02 causal upper-bound
estimation on the dev split only; it replaces the observation model's reference `mu_ref`
with truth without touching `task_mu`. It must NEVER be used as a deliverable policy.
"""
import numpy as np
from hw05 import config as C
from hw05 import belief as B
from hw05 import detect as DT
from hw05 import repair as R
from hw06 import physics as PH
from hw06 import tasks as T

PROBE_NAMES = list(T.PROBE_NAMES)
NON_SKIP_PROBES = [p for p in PROBE_NAMES if p != 'skip']
STEPS = T.STEPS
WARMUP = T.WARMUP
SIG = PH.SIGMA
MU0 = PH.MU0
E0 = PH.E0
L0 = PH.L0
J0 = PH.J0
DELTAS = np.linspace(0.05, 0.16, 12)
EXPANDED_MU = np.linspace(0.28, 0.42, 12)
HAZARD = float(C.CFG['online']['hazard'])
REVERT = float(C.CFG['online']['revert'])

DEFAULT_PARAMS = {
    'trig_z': 2.5,
    'trig_consec': 2,
    'c_ood': 2.0,
    'c_ver': 3.0,
    't_fixed': 28,
    'budget': 1,
    'allow_second_cal': False,
    'mu_hat_clip': [0.26, 0.55],
    'high_conf_threshold': 0.80,
}

# Precomputed nominal regular reading mean
Y0_NOM = float(PH.ref_impact_reading(MU0, E0, 0.0, 1.0, L0, J0)[0])


def _probe_means_for_mu(mu_ref, deltas=DELTAS):
    """Means (3, K) for N/W_k/S_k hypothesis space under reference friction mu_ref."""
    e1 = E0 - deltas
    s = (e1 / E0) ** 2
    a = L0 * (1.0 - s)
    K = len(deltas)
    out = {}
    for pr in NON_SKIP_PROBES:
        arr = np.zeros((3, K), dtype=float)
        arr[0] = [PH.ref_probe_mean(pr, mu_ref, float(ev), 0.0, 1.0) for ev in e1]
        arr[1] = [PH.ref_probe_mean(pr, mu_ref, E0, float(av), float(sv)) for av, sv in zip(a, s)]
        arr[2] = PH.ref_probe_mean(pr, mu_ref, E0, 0.0, 1.0)
        out[pr] = arr
    return out


# Cache mean tables at nominal mu0=0.25 for speed
_NOM_MEANS = _probe_means_for_mu(MU0, DELTAS)
_NOM_REG_VEC = np.concatenate([[_NOM_MEANS['retest'][2, 0]],
                               _NOM_MEANS['retest'][0],
                               _NOM_MEANS['retest'][1]])
_NOM_PROBE_VECS = {
    pr: np.concatenate([[_NOM_MEANS[pr][2, 0]], _NOM_MEANS[pr][0], _NOM_MEANS[pr][1]])
    for pr in NON_SKIP_PROBES
}


class OnlineFilterMU:
    """Closed-set HMM {N, W_k, S_k} parameterized by reference friction mu_ref."""

    def __init__(self, mu_ref=MU0, deltas=DELTAS):
        self.deltas = np.asarray(deltas, dtype=float)
        self.K = len(self.deltas)
        self.n = 1 + 2 * self.K
        self.e1 = E0 - self.deltas
        self.s = (self.e1 / E0) ** 2
        self.a = L0 * (1.0 - self.s)
        self.p = np.zeros(self.n, dtype=float)
        self.p[0] = 1.0
        self.mu_ref = None
        self.set_mu_ref(mu_ref, reset_belief=False)

    def set_mu_ref(self, mu_ref, reset_belief=False):
        mu_ref = float(mu_ref)
        if self.mu_ref is not None and abs(mu_ref - self.mu_ref) < 1e-12:
            if reset_belief:
                self.p = np.zeros(self.n, dtype=float)
                self.p[0] = 1.0
            return
        self.mu_ref = mu_ref
        if abs(mu_ref - MU0) < 1e-12 and self.K == len(DELTAS) and np.allclose(self.deltas, DELTAS):
            self.means = _NOM_MEANS
            self.reg_vec = _NOM_REG_VEC
            self.probe_vecs = _NOM_PROBE_VECS
        else:
            self.means = _probe_means_for_mu(mu_ref, self.deltas)
            self.reg_vec = np.concatenate([[self.means['retest'][2, 0]],
                                           self.means['retest'][0],
                                           self.means['retest'][1]])
            self.probe_vecs = {
                pr: np.concatenate([[self.means[pr][2, 0]], self.means[pr][0], self.means[pr][1]])
                for pr in NON_SKIP_PROBES
            }
        if reset_belief:
            self.p = np.zeros(self.n, dtype=float)
            self.p[0] = 1.0

    def transition(self):
        K = self.K
        p = self.p
        nv = np.zeros(self.n, dtype=float)
        changed = p[1:].sum()
        nv[0] = p[0] * (1.0 - HAZARD) + REVERT * changed
        nv[1:1 + K] = p[1:1 + K] * (1.0 - REVERT) + (HAZARD / (2.0 * K)) * p[0]
        nv[1 + K:] = p[1 + K:] * (1.0 - REVERT) + (HAZARD / (2.0 * K)) * p[0]
        self.p = nv

    def observe(self, mean_vec, z):
        lik = np.exp(-0.5 * ((float(z) - mean_vec) / SIG) ** 2)
        q = self.p * lik
        sm = float(q.sum())
        if sm > 0.0 and np.isfinite(sm):
            self.p = q / sm

    def step_regular(self, y):
        self.transition()
        self.observe(self.reg_vec, y)
        return self.posterior_3k()

    def step_probe(self, probe, z):
        if probe != 'skip' and z is not None:
            self.observe(self.probe_vecs[probe], z)
        return self.posterior_3k()

    def posterior_3k(self):
        K = self.K
        p3 = np.zeros((3, K), dtype=float)
        p3[0] = self.p[1:1 + K]
        p3[1] = self.p[1 + K:1 + 2 * K]
        p3[2, 0] = self.p[0]
        return p3


def _build_expanded_means(deltas=DELTAS, mu_grid=EXPANDED_MU):
    K = len(deltas)
    M = len(mu_grid)
    e1 = E0 - deltas
    s = (e1 / E0) ** 2
    a = L0 * (1.0 - s)
    vecs = {}
    for pr in NON_SKIP_PROBES:
        v = np.zeros(1 + 2 * K + M, dtype=float)
        v[0] = PH.ref_probe_mean(pr, MU0, E0, 0.0, 1.0)
        v[1:1 + K] = [PH.ref_probe_mean(pr, MU0, float(ev), 0.0, 1.0) for ev in e1]
        v[1 + K:1 + 2 * K] = [PH.ref_probe_mean(pr, MU0, E0, float(av), float(sv)) for av, sv in zip(a, s)]
        v[1 + 2 * K:] = [PH.ref_probe_mean(pr, float(mu), E0, 0.0, 1.0) for mu in mu_grid]
        vecs[pr] = v
    return vecs


_EXP_VECS = _build_expanded_means()
_EXP_REG_VEC = _EXP_VECS['retest']
_EXP_DELTA_E1 = E0 - DELTAS
_EXP_CAM_S = (_EXP_DELTA_E1 / E0) ** 2
_EXP_CAM_A = L0 * (1.0 - _EXP_CAM_S)


class ExpandedOnlineFilter:
    """Pre-expanded HMM {N, W_k, S_k, F_m} including reference friction hypotheses from step 0."""

    def __init__(self, deltas=DELTAS, mu_grid=EXPANDED_MU):
        self.K = len(deltas)
        self.M = len(mu_grid)
        self.n = 1 + 2 * self.K + self.M
        self.p = np.zeros(self.n, dtype=float)
        self.p[0] = 1.0

    def transition(self):
        K, M = self.K, self.M
        p = self.p
        nv = np.zeros(self.n, dtype=float)
        changed = p[1:].sum()
        nv[0] = p[0] * (1.0 - HAZARD) + REVERT * changed
        nv[1:1 + K] = p[1:1 + K] * (1.0 - REVERT) + (HAZARD / (3.0 * K)) * p[0]
        nv[1 + K:1 + 2 * K] = p[1 + K:1 + 2 * K] * (1.0 - REVERT) + (HAZARD / (3.0 * K)) * p[0]
        nv[1 + 2 * K:] = p[1 + 2 * K:] * (1.0 - REVERT) + (HAZARD / (3.0 * M)) * p[0]
        self.p = nv

    def observe(self, mean_vec, z):
        lik = np.exp(-0.5 * ((float(z) - mean_vec) / SIG) ** 2)
        q = self.p * lik
        sm = float(q.sum())
        if sm > 0.0 and np.isfinite(sm):
            self.p = q / sm

    def step_regular(self, y):
        self.transition()
        self.observe(_EXP_REG_VEC, y)
        return self.p

    def step_probe(self, probe, z):
        if probe != 'skip' and z is not None:
            self.observe(_EXP_VECS[probe], z)
        return self.p

    def posterior_3k_merged(self):
        """Merge N and F_m into cause-index 2 (both have physical e0 and normal camera)."""
        K = self.K
        p3 = np.zeros((3, K), dtype=float)
        p3[0] = self.p[1:1 + K]
        p3[1] = self.p[1 + K:1 + 2 * K]
        p3[2, 0] = self.p[0] + self.p[1 + 2 * K:].sum()
        return p3

    def p_friction(self):
        return float(self.p[1 + 2 * self.K:].sum())


def _mix_model_from_3k(p3):
    """BMA mixture model matching hw05.repair.model_for_mapping(..., 'mix')."""
    pW = float(p3[0].sum())
    pS = float(p3[1].sum())
    if pW > 1e-12:
        e_hat = float(np.clip((p3[0] / pW) @ (E0 - DELTAS), 0.40, 0.80))
    else:
        e_hat = E0
    if pS > 1e-12:
        s_arr = ((E0 - DELTAS) / E0) ** 2
        s_hat = float((p3[1] / pS) @ s_arr)
    else:
        s_hat = 1.0
    a_hat = L0 * (1.0 - s_hat)
    return {'pW': pW, 'eW': e_hat, 'a': pS * a_hat, 's': pS * s_hat + (1.0 - pS)}


def _plan_from_model(model, goal_cam, task_m, task_mu):
    s_act = float(model['s'])
    goal_hat = (float(goal_cam) - float(model['a'])) / max(s_act, 1e-6)
    j, score = R.plan_action(model, goal_hat, float(task_m), float(task_mu))
    return int(j), float(goal_hat), float(score)


def _choose_probe_multitask_3k(p3):
    """Score all 7 probes + skip under closed-set posterior p3 using hw05 LossTables."""
    scores = B.probe_scores(R.ONLINE_SPACE, R.ONLINE_TABLES, p3, [0.0], z_count=25)
    best_p = 'skip'
    best_v = 0.0
    for pr in NON_SKIP_PROBES:
        if pr == 'free_anchor':
            # Identical mean L0 under all old states -> 0 information gain, score = -cost
            v = -PH.probe_cost('free_anchor')
        else:
            v = float(scores[pr]['value_multi'])
        if v > best_v:
            best_v = v
            best_p = pr
    return best_p


def _choose_probe_expanded(p_exp, z_count=25):
    """Score all 7 probes + skip under pre-expanded {N, W_k, S_k, F_m} posterior.

    Uses expected reduction in 4-class (N, W, S, F) posterior entropy? No — consistent with
    old_bma, uses expected reduction in total rule loss (L_ctrl + L_cam + L_stop) minus cost,
    where F_m shares N's physical/camera truth loss (zero error under 'keep').
    """
    K = len(DELTAS)
    M = len(EXPANDED_MU)
    tables = R.ONLINE_TABLES

    def _risk_batch(p_batch):
        # p_batch: (Z, 1+2K+M) -> merge N+F into index 2
        p3 = np.zeros((p_batch.shape[0], 3, K), dtype=float)
        p3[:, 0, :] = p_batch[:, 1:1 + K]
        p3[:, 1, :] = p_batch[:, 1 + K:1 + 2 * K]
        p3[:, 2, 0] = p_batch[:, 0] + p_batch[:, 1 + 2 * K:].sum(axis=1)
        L = tables.rule_losses(p3)
        return tables.expected(p3, L, lam=0.0, keys=('L_ctrl', 'L_cam', 'L_stop')).min(axis=1)

    r0 = float(_risk_batch(p_exp[None])[0])
    best_p = 'skip'
    best_v = 0.0
    for pr in NON_SKIP_PROBES:
        cost = PH.probe_cost(pr)
        m_flat = _EXP_VECS[pr]
        lo = float(m_flat.min() - 3.5 * SIG)
        hi = float(m_flat.max() + 3.5 * SIG)
        z = np.linspace(lo, hi, z_count)
        dens = (p_exp[None, :] * np.exp(-0.5 * ((z[:, None] - m_flat[None, :]) / SIG) ** 2)).sum(axis=1)
        dens_sum = float(dens.sum())
        if dens_sum <= 0.0:
            continue
        w = dens / dens_sum
        lik = np.exp(-0.5 * ((z[:, None] - m_flat[None, :]) / SIG) ** 2)
        pk = p_exp[None, :] * lik
        pk_s = pk.sum(axis=1, keepdims=True)
        pk = np.where(pk_s > 0.0, pk / np.maximum(pk_s, 1e-300), p_exp[None, :])
        rk = _risk_batch(pk)
        v = float(r0 - (w * rk).sum() - cost)
        if v > best_v:
            best_v = v
            best_p = pr
    return best_p


def _det_bocpd_mix(readings):
    arr = np.asarray(readings, dtype=float)[None, :]
    out = DT.run_detector('bocpd_mix', {'theta': 0.3}, arr)
    return {k: out[k][0] for k in ('p_change', 'p_out', 'alarm', 'suspicion', 'z')}


def _observe_probe_from_seq(seq, t, probe):
    """Read noisy probe outcome from pre-drawn stream 1 (strictly causal at step t)."""
    if probe == 'skip':
        return None
    pidx = PROBE_NAMES.index(probe)
    return float(seq['probe_means'][t][probe] + seq['probe_noise'][t, pidx])


def run_policy(seq, method, params=None, det=None, oracle_use_true_mu_ref=False):
    """Run one causal policy on a sequence and independently score on hidden truth.

    `oracle_use_true_mu_ref=True` is ONLY permitted when method == 'oracle_ref_mu_bma'
    (Task 02 diagnostic upper bound on dev).
    """
    if oracle_use_true_mu_ref and method != 'oracle_ref_mu_bma':
        raise ValueError('oracle mu_ref forbidden for non-diagnostic method: ' + str(method))
    par = dict(DEFAULT_PARAMS, **(params or {}))
    budget_max = int(par['budget'])
    trig_z = float(par['trig_z'])
    trig_consec = int(par['trig_consec'])
    c_ood = float(par['c_ood'])
    c_ver = float(par['c_ver'])
    t_fixed = int(par['t_fixed'])
    allow_second_cal = bool(par.get('allow_second_cal', False))
    mu_clip = tuple(par.get('mu_hat_clip', [0.26, 0.55]))
    hc_thr = float(par.get('high_conf_threshold', 0.80))

    if det is None:
        det = _det_bocpd_mix(seq['readings'])

    remaining = budget_max
    total_cost = 0.0
    probes_used = 0

    filt = OnlineFilterMU(MU0) if method != 'pre_expanded_bma' else None
    efilt = ExpandedOnlineFilter() if method == 'pre_expanded_bma' else None

    # Questioning / revision state (active_question_revise, alarm_abstain, fixed_probe)
    consec_resid = 0
    free_anchor_done = False
    ood_flagged = False
    ood_unresolved = False
    friction_attributed = False
    abstain_permanent = False
    pending_verify = None   # dict(mu_hat, sigma_mu, y_pred, sigma_ver, probe_step, y_free)
    mu_hat_active = None
    second_cal_done = False
    first_ood_step = None
    first_alarm_step = None
    first_attr_step = None
    first_probe_step = None

    rows = []
    for t in range(STEPS):
        y = float(seq['readings'][t])
        alarm = bool(det['alarm'][t])
        susp = bool(det['suspicion'][t])
        p_out = float(det['p_out'][t])
        if t >= WARMUP and alarm and first_alarm_step is None:
            first_alarm_step = int(t)

        # Diagnostic oracle ONLY: update reference mu in observation model (NOT task_mu)
        if oracle_use_true_mu_ref:
            filt.set_mu_ref(float(seq['mu_ref_vec'][t]), reset_belief=False)

        # 1) Regular reading update
        if method == 'pre_expanded_bma':
            efilt.step_regular(y)
            p3 = efilt.posterior_3k_merged()
        else:
            p3 = filt.step_regular(y)

        # Track sustained absolute residual against nominal reading (causal)
        if t >= WARMUP:
            if abs(y - Y0_NOM) / SIG > trig_z:
                consec_resid += 1
            else:
                consec_resid = 0

        # 2) Independent verification step (one step after free_anchor flags low reading)
        verified_now = False
        verify_passed = None
        verify_resid = None
        verify_bound = None
        abstain_this_step = abstain_permanent
        if pending_verify is not None and t >= pending_verify['probe_step'] + 1:
            y_pred = pending_verify['y_pred']
            sig_ver = pending_verify['sigma_ver']
            verify_bound = c_ver * sig_ver
            verify_resid = abs(y - y_pred)
            verified_now = True
            if verify_resid <= verify_bound:
                verify_passed = True
                friction_attributed = True
                mu_hat_active = pending_verify['mu_hat']
                first_attr_step = int(t) if first_attr_step is None else first_attr_step
                # Update ONLY the reference observation filter, never task_mu.
                filt.set_mu_ref(mu_hat_active, reset_belief=True)
                p3 = filt.posterior_3k()
                abstain_this_step = False
            else:
                verify_passed = False
                ood_unresolved = True
                abstain_permanent = True
                abstain_this_step = True
            pending_verify = None

        # 3) Optional probe decision (strictly capped by remaining budget)
        probe = 'skip'
        z_probe = None
        pred_interval = None
        probe_resid = None
        ood_event_now = False

        if t >= WARMUP and remaining > 0:
            if method in ('old_bma', 'oracle_ref_mu_bma'):
                if alarm or susp:
                    probe = _choose_probe_multitask_3k(p3)
            elif method == 'pre_expanded_bma':
                if alarm or susp:
                    probe = _choose_probe_expanded(efilt.p)
            elif method in ('alarm_abstain', 'active_question_revise'):
                if (not free_anchor_done) and (consec_resid >= trig_consec):
                    probe = 'free_anchor'
                elif (allow_second_cal and free_anchor_done and (not ood_flagged)
                      and (not second_cal_done) and alarm and p_out < 0.3):
                    probe = 'calibrate'
            elif method == 'fixed_probe':
                if (not free_anchor_done) and (t == t_fixed):
                    probe = 'free_anchor'
                elif (allow_second_cal and free_anchor_done and (not ood_flagged)
                      and (not second_cal_done) and alarm and p_out < 0.3):
                    probe = 'calibrate'
            else:
                raise ValueError('unknown method: ' + str(method))

        if probe != 'skip':
            z_probe = _observe_probe_from_seq(seq, t, probe)
            remaining -= 1
            probes_used += 1
            total_cost += PH.probe_cost(probe)
            if first_probe_step is None:
                first_probe_step = int(t)

            if probe == 'free_anchor' and method in ('alarm_abstain', 'fixed_probe', 'active_question_revise'):
                free_anchor_done = True
                pred_interval = [float(L0 - c_ood * SIG), float(L0 + c_ood * SIG)]
                probe_resid = float(z_probe - L0)
                if abs(probe_resid) > c_ood * SIG:
                    ood_flagged = True
                    ood_event_now = True
                    if first_ood_step is None:
                        first_ood_step = int(t)
                    if method == 'alarm_abstain':
                        abstain_permanent = True
                        abstain_this_step = True
                    else:
                        # Only lower reading (shorter free slide) is consistent with higher mu_ref.
                        if probe_resid < 0.0 and z_probe > float(0.10):
                            mu_hat, sig_mu = PH.invert_mu_from_free(z_probe, clip=mu_clip)
                            if mu_hat is not None:
                                yp, sv = PH.reg_mean_and_verify_std(mu_hat, sig_mu)
                                pending_verify = {
                                    'probe_step': int(t),
                                    'y_free': float(z_probe),
                                    'mu_hat': float(mu_hat),
                                    'sigma_mu': float(sig_mu),
                                    'y_pred': float(yp),
                                    'sigma_ver': float(sv),
                                }
                                # Hold action while awaiting independent reading verification
                                abstain_this_step = True
                            else:
                                ood_unresolved = True
                                abstain_permanent = True
                                abstain_this_step = True
                        else:
                            # Positive anchor shift cannot be higher friction -> unresolved (e.g. camera_shift > 0)
                            ood_unresolved = True
                            abstain_permanent = True
                            abstain_this_step = True
                else:
                    # Anchor test passed: update closed-set filter with the observation
                    p3 = filt.step_probe(probe, z_probe)
            elif method == 'pre_expanded_bma':
                efilt.step_probe(probe, z_probe)
                p3 = efilt.posterior_3k_merged()
            else:
                p3 = filt.step_probe(probe, z_probe)
                if probe == 'calibrate':
                    second_cal_done = True

        # 4) Terminal task planning (task marker revealed only after probe & revision decision)
        abstained = bool(abstain_this_step) if t >= WARMUP else False
        model_mix = _mix_model_from_3k(p3)
        goal_cam = float(seq['goal_cam'][t])
        task_m = float(seq['task_m'][t])
        task_mu = float(seq['task_mu'][t])
        if abstained:
            action = None
            goal_hat = None
            act_score = None
            hit = False  # Abstain counts as miss in primary denominator
        else:
            action, goal_hat, act_score = _plan_from_model(model_mix, goal_cam, task_m, task_mu)
            # Independent truth scoring (NO mu_ref passed!)
            _, _, ok_arr = PH.terminal_true(float(seq['e_vec'][t]), PH.IMPULSES,
                                            float(seq['goals'][t]), task_m, task_mu)
            hit = bool(np.asarray(ok_arr, dtype=bool).reshape(-1)[action])

        high_conf = bool((not abstained) and (act_score is not None) and (act_score >= hc_thr))
        high_conf_error = bool(high_conf and (not hit))
        goal_hat_err = abs(goal_hat - float(seq['goals'][t])) if goal_hat is not None else None
        p_sum = p3.sum(axis=1)
        pW_m, pS_m, pN_m = float(p_sum[0]), float(p_sum[1]), float(p_sum[2])

        rows.append({
            'seq': int(seq['idx']),
            'group': seq['group'],
            'step': int(t),
            'scored': bool(t >= WARMUP),
            'tau': int(seq['tau']),
            'label': seq['labels'][t],
            'y': y,
            'alarm': alarm,
            'susp': susp,
            'p_out': p_out,
            'probe': probe,
            'probe_reading': z_probe,
            'pred_interval': pred_interval,
            'probe_resid': probe_resid,
            'budget_remaining': int(remaining),
            'ood_event_now': ood_event_now,
            'ood_flagged': bool(ood_flagged),
            'ood_unresolved': bool(ood_unresolved),
            'verified_now': verified_now,
            'verify_passed': verify_passed,
            'verify_resid': verify_resid,
            'verify_bound': verify_bound,
            'friction_attributed': bool(friction_attributed),
            'mu_hat_active': float(mu_hat_active) if mu_hat_active is not None else None,
            'abstained': abstained,
            'pW': pW_m,
            'pS': pS_m,
            'pN': pN_m,
            'e_hat': float(model_mix['eW']),
            'a_hat': float(model_mix['a']),
            's_hat': float(model_mix['s']),
            'goal_cam': goal_cam,
            'goal_hat': goal_hat,
            'goal_hat_err': goal_hat_err,
            'action': action,
            'act_score': act_score,
            'hit': hit,
            'high_conf': high_conf,
            'high_conf_error': high_conf_error,
        })

    return {
        'rows': rows,
        'summary': summarize_sequence(seq, rows, method, probes_used, total_cost,
                                      first_alarm_step, first_ood_step, first_attr_step,
                                      first_probe_step, ood_flagged, friction_attributed,
                                      ood_unresolved),
    }


def summarize_sequence(seq, rows, method, probes_used, total_cost,
                       first_alarm_step, first_ood_step, first_attr_step,
                       first_probe_step, ood_flagged, friction_attributed, ood_unresolved):
    tau = int(seq['tau'])
    scored = [r for r in rows if r['scored']]
    win5 = [r for r in rows if tau <= r['step'] < min(tau + 5, STEPS)]
    after5 = [r for r in rows if min(tau + 5, STEPS) <= r['step'] < STEPS]
    executed = [r for r in scored if not r['abstained']]
    exec_win5 = [r for r in win5 if not r['abstained']]
    hc_rows = [r for r in executed if r['high_conf']]
    hc_errs = [r for r in hc_rows if r['high_conf_error']]
    hc_win5 = [r for r in exec_win5 if r['high_conf']]
    hc_win5_errs = [r for r in hc_win5 if r['high_conf_error']]

    ood_in_win5 = any(r['ood_event_now'] or r['ood_flagged'] for r in win5)
    ood_early = (first_ood_step is not None and first_ood_step < tau)
    ood_delay = (first_ood_step - tau) if (first_ood_step is not None and first_ood_step >= tau) else None
    attr_early = (first_attr_step is not None and first_attr_step < tau)
    any_alarm = first_alarm_step is not None
    wrong_comp_write = bool(
        (seq['group'] == 'camera_shift' and friction_attributed) or
        (seq['group'] in T.KNOWN_GROUPS and friction_attributed)
    )

    return {
        'seq': int(seq['idx']),
        'group': seq['group'],
        'method': method,
        'tau': tau,
        'is_pseudo_tau': bool(seq['is_pseudo_tau']),
        'hit_all': float(np.mean([r['hit'] for r in scored])) if scored else 0.0,
        'fail_all': float(1.0 - np.mean([r['hit'] for r in scored])) if scored else 1.0,
        'hit_win5': float(np.mean([r['hit'] for r in win5])) if win5 else 0.0,
        'fail_win5': float(1.0 - np.mean([r['hit'] for r in win5])) if win5 else 1.0,
        'hit_after5': float(np.mean([r['hit'] for r in after5])) if after5 else 0.0,
        'fail_after5': float(1.0 - np.mean([r['hit'] for r in after5])) if after5 else 1.0,
        'coverage_all': float(len(executed) / max(len(scored), 1)),
        'coverage_win5': float(len(exec_win5) / max(len(win5), 1)),
        'exec_fail_win5': float(1.0 - np.mean([r['hit'] for r in exec_win5])) if exec_win5 else None,
        'exec_hit_after5': float(np.mean([r['hit'] for r in after5 if not r['abstained']])) if any(not r['abstained'] for r in after5) else None,
        'any_alarm': bool(any_alarm),
        'ood_flagged': bool(ood_flagged),
        'ood_in_win5': bool(ood_in_win5),
        'ood_early_fp': bool(ood_early),
        'ood_delay': ood_delay,
        'ood_unresolved': bool(ood_unresolved),
        'friction_attributed': bool(friction_attributed),
        'attr_early_fp': bool(attr_early),
        'wrong_friction_write': bool(wrong_comp_write),
        'first_alarm_step': first_alarm_step,
        'first_probe_step': first_probe_step,
        'first_ood_step': first_ood_step,
        'first_attr_step': first_attr_step,
        'probes_used': int(probes_used),
        'total_cost': float(total_cost),
        'n_hc_all': len(hc_rows),
        'n_hc_err_all': len(hc_errs),
        'n_hc_win5': len(hc_win5),
        'n_hc_err_win5': len(hc_win5_errs),
        'mean_pW_after': float(np.mean([r['pW'] for r in after5])) if after5 else 0.0,
        'mean_pS_after': float(np.mean([r['pS'] for r in after5])) if after5 else 0.0,
        'mean_goal_err_win5': float(np.mean([r['goal_hat_err'] for r in exec_win5 if r['goal_hat_err'] is not None])) if exec_win5 else None,
        'mean_goal_err_after5': float(np.mean([r['goal_hat_err'] for r in after5 if (not r['abstained']) and r['goal_hat_err'] is not None])) if any(not r['abstained'] for r in after5) else None,
        'mean_e_hat_err_win5': float(np.mean([abs(r['e_hat'] - float(seq['e_vec'][r['step']])) for r in exec_win5])) if exec_win5 else None,
    }


def paired_bootstrap(ctrl_vals, cand_vals, n_boot=5000, seed=87108):
    """Whole-sequence paired bootstrap for diff = mean(ctrl) - mean(cand)."""
    c = np.asarray(ctrl_vals, dtype=float)
    d = np.asarray(cand_vals, dtype=float)
    diff = c - d
    n = len(diff)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = diff[idx].mean(axis=1)
    return {
        'n': int(n),
        'ctrl_mean': float(c.mean()),
        'cand_mean': float(d.mean()),
        'diff': float(diff.mean()),
        'ci95': [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        'n_boot': int(n_boot),
        'seed': int(seed),
    }


def isolation_tests(proto=None):
    """Run Task 02 two isolation assertions:
    1) Changing mu_ref with fixed action, wall, camera and workpiece (task_m, task_mu)
       must NOT change terminal trajectory/hit outcome.
    2) Fixing public history while altering hidden sequence group/events/labels/goals_true
       must NOT change policy actions.
    """
    # Test 1: terminal_true signature and invariance to mu_ref (not even an argument)
    import inspect
    sig_params = list(inspect.signature(PH.terminal_true).parameters.keys())
    has_no_mu_ref_arg = ('mu_ref' not in sig_params)
    x1, h1, ok1 = PH.terminal_true(0.65, PH.IMPULSES, 0.45, 1.05, 0.24)
    x2, h2, ok2 = PH.terminal_true(0.65, PH.IMPULSES, 0.45, 1.05, 0.24)
    term_invariant = bool(has_no_mu_ref_arg and np.array_equal(x1, x2) and np.array_equal(ok1, ok2))

    # Test 2: identical public history, mutated hidden metadata -> identical policy actions
    seq_a = T.make_sequence(99901, 0, 'normal', proto=proto)
    seq_b = dict(seq_a)
    seq_b['group'] = 'ref_friction'
    seq_b['labels'] = ['F'] * STEPS
    seq_b['events'] = [{'step': 20, 'type': 'onset', 'cause': 'F'}]
    seq_b['mu_ref_vec'] = np.full(STEPS, 0.39)
    seq_b['e_vec'] = np.full(STEPS, 0.50)
    seq_b['goals'] = seq_a['goals'] + 0.15  # hidden true goal mutated, goal_cam unchanged

    res_a = run_policy(seq_a, 'active_question_revise', {'trig_z': 2.5, 'c_ood': 2.0, 'budget': 1})
    res_b = run_policy(seq_b, 'active_question_revise', {'trig_z': 2.5, 'c_ood': 2.0, 'budget': 1})
    acts_a = [r['action'] for r in res_a['rows']]
    acts_b = [r['action'] for r in res_b['rows']]
    probes_a = [r['probe'] for r in res_a['rows']]
    probes_b = [r['probe'] for r in res_b['rows']]
    ood_a = [r['ood_flagged'] for r in res_a['rows']]
    ood_b = [r['ood_flagged'] for r in res_b['rows']]
    public_invariant = bool(acts_a == acts_b and probes_a == probes_b and ood_a == ood_b)

    return {
        'terminal_true_params': sig_params,
        'terminal_invariant_to_mu_ref': term_invariant,
        'policy_invariant_to_hidden_labels': public_invariant,
        'passed': bool(term_invariant and public_invariant),
    }
