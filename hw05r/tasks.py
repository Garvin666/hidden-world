"""HW-05R / 03-04 task generator: camera-coordinate markers, multiple changes, recovery.

80 steps, warm-up 12. Four groups: stable, glitch, physics_recover, camera_recover.
Change episodes: two per sequence at steps 20-26 and 46-52, lasting 10-15 steps, then
recovering to the initial (possibly non-default) state. Events are hidden from policy.

Task marker is given in camera coordinates: y_goal = a_true(state) + s_true(state) * goal_phys.
The policy must estimate the physical goal from its current camera model; the independent
scorer checks the physical goal under the true state.
"""
import numpy as np
from hw05 import config as C
from hw05 import stream as S
from hw05 import world as W

CFG = C.CFG
STEPS = S.STEPS
WARMUP = S.WARMUP
SIG = W.SIGMA
PROBE_NAMES = list(C.PROBE_NAMES)
GROUPS = ('stable', 'glitch', 'physics_recover', 'camera_recover')
STRESS_MECH = ('unknown_friction', 'smooth_wall', 'camera_bias', 'natural_glitch')
TAU1 = (20, 26)
TAU2 = (46, 52)
DUR = (10, 15)


class WorldR(S.TruthWorld):
    """World with two weak-wall levels W / W2 and two camera-drift levels S / S1."""

    def __init__(self, m, mu, e0, e1, e1b, L0, kind='constant', cam_bias=0.0, smooth=None):
        super().__init__(m, mu, e0, e1, L0, kind=kind, cam_bias=cam_bias, smooth=smooth)
        self.e1b = float(e1b)

    def e_for(self, state):
        if state == 'W':
            return self.e1
        if state == 'W2':
            return self.e1b
        return self.e0

    def law_for(self, state):
        c, w, hi0, hi1, lo = self.smooth
        hi = hi1 if state in ('W', 'W2') else hi0
        return (c, w, 'linear', hi, lo)

    def cam_for(self, state):
        if state in ('S', 'S1'):
            if self.kind == 'camera_bias':
                return float(self.cam_bias), 1.0
            e_drift = self.e1b if state == 'S' else self.e1
            s = (e_drift / self.e0) ** 2
            return float(self.L0 * (1.0 - s)), float(s)
        return 0.0, 1.0


def make_sequence(seed, idx, group, stress=None):
    sidx = 0 if stress is None else (STRESS_MECH.index(stress) + 1)
    rng = S._rng(seed, idx, 0, sidx)
    m, mu, e0, L0 = W.M0, W.MU0, W.E0, W.L0
    d = CFG['controlled']['delta']
    delta1 = float(rng.uniform(d[0], d[1]))
    delta2 = float(rng.uniform(d[0], d[1]))
    if group in ('physics_recover', 'camera_recover'):
        for _ in range(100):
            if abs(delta1 - delta2) >= 0.04:
                break
            delta2 = float(rng.uniform(d[0], d[1]))
    e1 = e0 - delta1
    e1b = e0 - delta2
    kind = 'constant'
    cam_bias = 0.0
    smooth = None
    if stress == 'unknown_friction':
        mu = float(rng.uniform(0.30, 0.40))
    elif stress == 'smooth_wall':
        kind = 'smooth'
        c, w = CFG['stress']['smooth_wall']['c'], CFG['stress']['smooth_wall']['w']
        hi0, hi1 = CFG['stress']['smooth_wall']['hi']
        smooth = (c, w, hi0, hi1, CFG['stress']['smooth_wall']['lo'])
    elif stress == 'camera_bias':
        kind = 'camera_bias'
        sign = 1.0 if rng.random() < 0.5 else -1.0
        cam_bias = float(sign * rng.uniform(*CFG['stress']['camera_bias']['bias']))
    world = WorldR(m, mu, e0, e1, e1b, L0, kind=kind, cam_bias=cam_bias, smooth=smooth)

    if group == 'stable':
        baseline = ['N', 'W', 'S'][int(rng.choice(3, p=[0.4, 0.3, 0.3]))]
    elif group in ('glitch', 'physics_recover'):
        baseline = 'N' if rng.random() < 0.5 else 'W'
    elif group == 'camera_recover':
        baseline = 'N' if rng.random() < 0.5 else 'S'
    else:
        raise ValueError(group)
    states = [baseline] * STEPS
    glitch = [False] * STEPS
    events = []
    if group == 'glitch':
        for t in S._glitch_steps(rng):
            glitch[t] = True
            events.append({'step': int(t), 'type': 'glitch'})
    elif group in ('physics_recover', 'camera_recover'):
        if group == 'physics_recover':
            ep = 'W' if baseline == 'N' else 'W2'
        else:
            ep = 'S' if baseline == 'N' else 'S1'
        tau1 = int(rng.integers(TAU1[0], TAU1[1] + 1))
        dur1 = int(rng.integers(DUR[0], DUR[1] + 1))
        tau2 = int(rng.integers(TAU2[0], TAU2[1] + 1))
        dur2 = int(rng.integers(DUR[0], DUR[1] + 1))
        states[tau1:tau1 + dur1] = [ep] * dur1
        states[tau2:tau2 + dur2] = [ep] * dur2
        events.append({'step': tau1, 'type': 'onset'})
        events.append({'step': tau1 + dur1, 'type': 'recovery'})
        events.append({'step': tau2, 'type': 'onset'})
        events.append({'step': tau2 + dur2, 'type': 'recovery'})
    rng_read = S._rng(seed, idx, 1, sidx)
    noise = rng_read.normal(0.0, SIG, STEPS)
    means = np.array([world.mean_reading(st, L0, W.J0) for st in states])
    matched_offset = float(world.mean_reading('W', L0, W.J0) - world.mean_reading('N', L0, W.J0))
    offsets = np.zeros(STEPS)
    for t in range(STEPS):
        if glitch[t]:
            if stress == 'natural_glitch':
                lo, hi = CFG['stress']['natural_glitch']['offset']
                sign = 1.0 if rng_read.random() < 0.5 else -1.0
                offsets[t] = sign * float(rng_read.uniform(lo, hi))
            else:
                offsets[t] = matched_offset
    readings = means + noise + offsets
    probe_noise = rng_read.normal(0.0, SIG, size=(STEPS, len(PROBE_NAMES)))
    probe_means = {}
    for st in sorted(set(states)):
        probe_means[st] = {}
        for p in PROBE_NAMES:
            v = world.mean_probe(st, p)
            probe_means[st][p] = None if v is None else float(v)
    rng_task = S._rng(seed, idx, 3, sidx)
    goals = rng_task.uniform(*CFG['evaluate']['verify']['goals'], STEPS)
    task_m = rng_task.uniform(*CFG['evaluate']['verify']['slider_m'], STEPS)
    task_mu = rng_task.uniform(*CFG['evaluate']['verify']['slider_mu'], STEPS)
    ruler_x = rng_task.uniform(*CFG['evaluate']['verify']['ruler'], STEPS)
    ruler_eps = rng_task.normal(0.0, SIG, STEPS)
    stop_wall = rng_task.uniform(*CFG['evaluate']['verify']['stop_wall'], STEPS)
    stop_J = rng_task.uniform(*CFG['evaluate']['verify']['stop_impulse'], STEPS)
    goal_cam = np.zeros(STEPS)
    for t in range(STEPS):
        a, s = world.cam_for(states[t])
        goal_cam[t] = a + s * goals[t]
    return {
        'idx': int(idx), 'seed': int(seed), 'group': group, 'stress': stress or 'main',
        'baseline': baseline, 'delta': delta1, 'delta2': delta2, 'e1': e1, 'e1b': e1b,
        'mu': mu, 'm': m, 'e0': e0, 'L0': L0, 'kind': kind, 'cam_bias': cam_bias,
        'smooth': smooth, 'states': states, 'glitch': glitch, 'events': events,
        'means': means, 'noise': noise, 'offsets': offsets, 'readings': readings,
        'probe_noise': probe_noise, 'probe_means': probe_means,
        'matched_offset': matched_offset, 'goals': goals, 'goal_cam': goal_cam,
        'task_m': task_m, 'task_mu': task_mu, 'ruler_x': ruler_x, 'ruler_eps': ruler_eps,
        'stop_wall': stop_wall, 'stop_J': stop_J, 'world': world,
    }


def make_split(seed, n, stress=None, groups=GROUPS):
    per = n // len(groups)
    seqs = []
    for gi, g in enumerate(groups):
        for k in range(per):
            seqs.append(make_sequence(seed, gi * per + k, g, stress=stress))
    return seqs


def signature(seq):
    import hashlib
    h = hashlib.sha256()
    h.update(np.asarray(seq['readings'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['goal_cam'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['goals'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['task_m'], dtype=np.float64).tobytes())
    h.update(np.asarray(seq['task_mu'], dtype=np.float64).tobytes())
    return h.hexdigest()


def dedup_report(splits):
    """splits: dict name -> list of seqs. Reports duplicate signatures within and across."""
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
