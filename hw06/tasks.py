"""HW-06 task generator: 6 isolated sequence groups + legacy stress reference.

Groups (80 steps, warmup 12, change onset tau in [20, 44]):
  normal        : constant N, mu_ref = 0.25 (pseudo tau assigned)
  wall_change   : N -> W at tau (e1 = e0 - delta)
  camera_scale  : N -> S at tau (original L0-anchored scale drift)
  glitch        : constant N + 3 isolated single-frame offsets (pseudo tau assigned)
  ref_friction  : mu_ref switches 0.25 -> U[0.30, 0.40] at tau; e=e0, cam=(0,1); task_mu independent
  camera_shift  : counterexample pure translation a = +-U[0.10, 0.30], s=1 at tau

Independent RNG streams per sequence:
  0 = latent schedule / environment parameters
  1 = regular reading noise + probe reading noise
  2 = policy RNG (unused by deterministic policies, kept isolated)
  3 = hold-out workpiece tasks (goals, task_m, task_mu)
"""
import hashlib
import numpy as np
from hw06 import common as CM
from hw06 import physics as PH

PROTOCOL_REL = 'hw06/protocol.json'
PROBE_NAMES = ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate', 'free_anchor', 'skip']
GROUPS = ('normal', 'wall_change', 'camera_scale', 'glitch', 'ref_friction', 'camera_shift')
KNOWN_GROUPS = ('normal', 'wall_change', 'camera_scale', 'glitch')
STEPS = 80
WARMUP = 12


def load_protocol():
    return CM.read_json(CM.check_path(PROTOCOL_REL))


def _rng(seed, idx, stream):
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(idx), int(stream))))


def _glitch_steps(rng, lo=15, hi=74, n=3, gap=8):
    for _ in range(10000):
        steps = sorted(int(v) for v in rng.choice(np.arange(lo, hi + 1), size=n, replace=False))
        if all(steps[i + 1] - steps[i] >= gap for i in range(n - 1)):
            return steps
    raise RuntimeError('glitch schedule failed')


def make_sequence(seed, idx, group, proto=None):
    if proto is None:
        proto = load_protocol()
    rng = _rng(seed, idx, 0)
    mu0 = PH.MU0
    e0 = PH.E0
    L0 = PH.L0
    tau_lo = int(proto['change_window']['tau_min'])
    tau_hi = int(proto['change_window']['tau_max'])
    tau = int(rng.integers(tau_lo, tau_hi + 1))

    d_lo, d_hi = proto['ranges']['delta_e']
    delta = float(rng.uniform(d_lo, d_hi))
    e1 = e0 - delta

    mu_new = float(rng.uniform(*proto['ranges']['ref_friction_mu']))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    shift_bias = float(sign * rng.uniform(*proto['ranges']['camera_shift_bias']))

    # Per-step hidden truth vectors
    e_vec = np.full(STEPS, e0, dtype=float)
    mu_ref_vec = np.full(STEPS, mu0, dtype=float)
    a_vec = np.zeros(STEPS, dtype=float)
    s_vec = np.ones(STEPS, dtype=float)
    glitch = np.zeros(STEPS, dtype=bool)
    labels = ['N'] * STEPS
    events = []
    is_pseudo = False

    if group == 'normal':
        is_pseudo = True
        events.append({'step': tau, 'type': 'pseudo_tau'})
    elif group == 'wall_change':
        e_vec[tau:] = e1
        for t in range(tau, STEPS):
            labels[t] = 'W'
        events.append({'step': tau, 'type': 'onset', 'cause': 'W'})
    elif group == 'camera_scale':
        a_s, s_s = PH.camera_for_scale(e1, e0=e0, L0v=L0)
        a_vec[tau:] = a_s
        s_vec[tau:] = s_s
        for t in range(tau, STEPS):
            labels[t] = 'S'
        events.append({'step': tau, 'type': 'onset', 'cause': 'S'})
    elif group == 'glitch':
        is_pseudo = True
        events.append({'step': tau, 'type': 'pseudo_tau'})
        for tg in _glitch_steps(rng):
            glitch[tg] = True
            events.append({'step': tg, 'type': 'glitch'})
    elif group == 'ref_friction':
        mu_ref_vec[tau:] = mu_new
        for t in range(tau, STEPS):
            labels[t] = 'F'
        events.append({'step': tau, 'type': 'onset', 'cause': 'F'})
    elif group == 'camera_shift':
        a_vec[tau:] = shift_bias
        for t in range(tau, STEPS):
            labels[t] = 'B'
        events.append({'step': tau, 'type': 'onset', 'cause': 'B'})
    else:
        raise ValueError('unknown group: ' + str(group))

    # Stream 1: reading & probe noise
    rng_read = _rng(seed, idx, 1)
    reg_noise = rng_read.normal(0.0, PH.SIGMA, STEPS)
    probe_noise = rng_read.normal(0.0, PH.SIGMA, size=(STEPS, len(PROBE_NAMES)))

    # Matched glitch offset equals W-minus-N reading at standard wall/impulse
    x_n, _ = PH.ref_impact_reading(mu0, e0, 0.0, 1.0, L0, PH.J0)
    x_w, _ = PH.ref_impact_reading(mu0, e1, 0.0, 1.0, L0, PH.J0)
    matched_offset = float(x_w - x_n)

    reg_means = np.zeros(STEPS, dtype=float)
    offsets = np.zeros(STEPS, dtype=float)
    probe_means = []
    for t in range(STEPS):
        ym, _ = PH.ref_impact_reading(mu_ref_vec[t], e_vec[t], a_vec[t], s_vec[t], L0, PH.J0)
        reg_means[t] = ym
        if glitch[t]:
            offsets[t] = matched_offset
        pm = {}
        for pr in PROBE_NAMES:
            pm[pr] = PH.ref_probe_mean(pr, mu_ref_vec[t], e_vec[t], a_vec[t], s_vec[t], L0v=L0)
        probe_means.append(pm)
    readings = reg_means + reg_noise + offsets

    # Stream 3: independent hold-out workpiece tasks
    rng_task = _rng(seed, idx, 3)
    goals = rng_task.uniform(*proto['ranges']['verify_goals'], STEPS)
    task_m = rng_task.uniform(*proto['ranges']['verify_slider_m'], STEPS)
    task_mu = rng_task.uniform(*proto['ranges']['verify_slider_mu'], STEPS)
    goal_cam = a_vec + s_vec * goals

    return {
        'idx': int(idx),
        'seed': int(seed),
        'group': group,
        'tau': int(tau),
        'is_pseudo_tau': bool(is_pseudo),
        'delta': float(delta),
        'e1': float(e1),
        'mu_new': float(mu_new),
        'shift_bias': float(shift_bias),
        'e_vec': e_vec,
        'mu_ref_vec': mu_ref_vec,
        'a_vec': a_vec,
        's_vec': s_vec,
        'glitch': glitch,
        'labels': labels,
        'events': events,
        'reg_means': reg_means,
        'reg_noise': reg_noise,
        'offsets': offsets,
        'readings': readings,
        'probe_noise': probe_noise,
        'probe_means': probe_means,
        'matched_offset': matched_offset,
        'goals': goals,
        'goal_cam': goal_cam,
        'task_m': task_m,
        'task_mu': task_mu,
    }


def make_split(seed, per_group, groups=GROUPS, proto=None):
    if proto is None:
        proto = load_protocol()
    seqs = []
    idx = 0
    for g in groups:
        for _ in range(int(per_group)):
            seqs.append(make_sequence(seed, idx, g, proto=proto))
            idx += 1
    return seqs


def make_legacy_unknown_friction_seq(seed, idx, mu_range=(0.30, 0.40)):
    """Reproduce hw05r-style constant-from-step-0 reference friction stress for audit comparison."""
    from hw05r import tasks as T05R
    return T05R.make_sequence(seed, idx, 'physics_recover', stress='unknown_friction')


def signature(seq):
    h = hashlib.sha256()
    h.update(np.asarray(seq['readings'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['goal_cam'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['goals'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['task_m'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['task_mu'], dtype=np.float64).tobytes())
    return h.hexdigest()


def dedup_report(splits):
    seen = {}
    dups = []
    total = 0
    for name, seqs in splits.items():
        for s in seqs:
            total += 1
            sig = signature(s)
            if sig in seen:
                dups.append({'a': seen[sig], 'b': '%s:%d' % (name, s['idx'])})
            else:
                seen[sig] = '%s:%d' % (name, s['idx'])
    return {'n_sequences_total': total, 'n_unique_signatures': len(seen),
            'duplicates': dups, 'ok': len(dups) == 0}
